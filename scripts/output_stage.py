"""
output_stage.py — learnable output stage of SSL-RainNet-G.

The network's rain M is merged with the supplied gauges and, in hours where IMERG clearly
over-estimates against them, the far field is compressed. Seven scalar parameters (blur widths,
merge length, near-zone radius and softness, compression strength and floor) are trained with the
rest of the model; k itself comes from the fixed rule of hourly_scale.hour_scale.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hourly_scale import HourlyScaleConfig, hour_scale

# name: (lo, hi, start); value = lo + (hi - lo) x sigmoid(raw)
STAGE_PARAMS: Dict[str, Tuple[float, float, float]] = {
    "sigma_c":  (2.0, 40.0, 20.0),
    "sigma_bg": (2.0, 30.0, 12.0),
    "length":   (2.0, 30.0, 8.0),
    "r_near":   (0.0, 15.0, 5.5),
    "tau_near": (0.5, 5.0, 1.5),
    "alpha":    (0.0, 1.0, 0.9),
    "k_min":    (0.1, 1.0, 0.3),
}
K_RULE = HourlyScaleConfig(K_MIN=0.0, K_MAX=1.0)        # k_raw unclipped below 1; the stage applies k_min
_BLUR_MAX_KM = max(STAGE_PARAMS["sigma_c"][1], STAGE_PARAMS["sigma_bg"][1])


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


class OutputStage(nn.Module):
    def __init__(self, gpm_log_mean: float, gpm_log_std: float):
        super().__init__()
        self.gpm_mean, self.gpm_std = float(gpm_log_mean), float(gpm_log_std)
        self.params = dict(STAGE_PARAMS)
        self.raw = nn.ParameterDict({
            name: nn.Parameter(torch.tensor(_logit((start - lo) / (hi - lo)), dtype=torch.float32))
            for name, (lo, hi, start) in self.params.items()})

    def values(self) -> Dict[str, torch.Tensor]:
        return {name: lo + (hi - lo) * torch.sigmoid(self.raw[name])
                for name, (lo, hi, _) in self.params.items()}

    @staticmethod
    def _blur(x: torch.Tensor, sigma_km: torch.Tensor, px_km: Tuple[float, float]) -> torch.Tensor:
        """Separable Gaussian blur, sigma in km (rows/columns scaled separately), reflect padding."""
        out = x
        for axis, step in ((2, px_km[0]), (3, px_km[1])):
            radius = min(int(math.ceil(3.0 * _BLUR_MAX_KM / step)), x.shape[axis] - 1)
            t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype) * step
            kern = torch.exp(-0.5 * (t / sigma_km) ** 2)
            kern = kern / kern.sum()
            if axis == 2:
                out = F.conv2d(F.pad(out, (0, 0, radius, radius), mode="reflect"), kern.view(1, 1, -1, 1))
            else:
                out = F.conv2d(F.pad(out, (radius, radius, 0, 0), mode="reflect"), kern.view(1, 1, 1, -1))
        return out

    def forward(self, m_logmm, conf, x_gpm, gauge_latlon, gauge_mm, gauge_mask, rbf) -> Dict:
        with torch.autocast(device_type=m_logmm.device.type, enabled=False):
            v = self.values()
            m = torch.expm1(m_logmm.float().clamp(min=0.0))
            c = conf.float().clamp(0.0, 1.0)
            imerg = torch.expm1((x_gpm[:, 0:1].float() * self.gpm_std + self.gpm_mean).clamp(min=0.0))
            B = m.shape[0]
            lat_km, lon_km = rbf.lat2d_km.float(), rbf.lon2d_km.float()
            px = (abs(float(lat_km[1, 0] - lat_km[0, 0])), abs(float(lon_km[0, 1] - lon_km[0, 0])))
            gy = (gauge_latlon[..., 0].float() - rbf._lat_mid) * rbf.LAT_KM               # (B, N)
            gx = (gauge_latlon[..., 1].float() - rbf._lon_mid) * rbf._lon_km
            d2 = ((lat_km[None, None] - gy[..., None, None]) ** 2
                  + (lon_km[None, None] - gx[..., None, None]) ** 2)                      # (B, N, H, W)
            mask = gauge_mask.bool()
            maskf = mask.float()
            g = gauge_mm.float().clamp(min=0.0)
            if d2.shape[1] > 0:
                nearest = d2.flatten(2).argmin(dim=2)                                     # (B, N)
                i_at = imerg.flatten(1).gather(1, nearest)
            else:
                nearest = torch.zeros(B, 0, dtype=torch.long, device=m.device)
                i_at = torch.zeros(B, 0, device=m.device)
            # k per sample: fixed rule, no gradient through k_raw
            k_raw = torch.ones(B, device=m.device)
            over = torch.zeros(B, dtype=torch.bool, device=m.device)
            g_np, i_np, m_np = g.detach().cpu().numpy(), i_at.detach().cpu().numpy(), mask.cpu().numpy()
            for b in range(B):
                k, label = hour_scale(g_np[b, m_np[b]], i_np[b, m_np[b]], K_RULE)
                if label == "over":
                    k_raw[b], over[b] = k, True
            k_eff = torch.where(over, torch.maximum(v["k_min"], k_raw.clamp(min=1e-6) ** v["alpha"]),
                                torch.ones_like(k_raw))
            c_s = self._blur(c, v["sigma_c"], px).clamp(0.0, 1.0)
            bg = self._blur(m, v["sigma_bg"], px) * (1.0 + (1.0 - c_s) * (k_eff.view(B, 1, 1, 1) - 1.0))
            if d2.shape[1] > 0:
                res = (g - bg.flatten(1).gather(1, nearest)) * maskf                      # (B, N)
                w = torch.exp(-d2 / (2.0 * v["length"] ** 2)) * maskf[..., None, None]
                wsum = w.sum(dim=1, keepdim=True)
                merged = torch.relu(bg + (1.0 - torch.exp(-wsum))
                                    * (w * res[..., None, None]).sum(dim=1, keepdim=True) / (wsum + 1e-6))
                # 1e8 km^2 (1e4 km), not inf: with no supplied gauge (gauge dropout) an infinite
                # distance makes the sigmoid's gradient 0 x inf = NaN
                d_min = torch.where(mask[..., None, None], d2, torch.full_like(d2, 1e8))
                d_min = d_min.amin(dim=1, keepdim=True).sqrt()
                w_near = torch.sigmoid((v["r_near"] - d_min) / v["tau_near"])
            else:
                merged, w_near = torch.relu(bg), torch.zeros_like(bg)
            f = w_near * m + (1.0 - w_near) * merged
        return {"rain": torch.log1p(f.clamp(min=0.0)), "k": k_eff.detach(),
                "values": {name: t.detach() for name, t in v.items()}}
