"""
model_g.py — SSL-RainNet-G: gauge-conditioned rainfall model on the SSL-RainNet backbone.

Modules (randomly initialised):
  GaugeMLPEncoder    — shared 3-layer MLP: [lat_n, lon_n, value] → scalar
  GaugeRBFProjection — learnable-σ RBF: N gauge scalars → (2, H, W) value + confidence map
  FusionRefine       — 2× ResBlock fusion of d1 + GPM + gauge_map + DEM
  SSLRainNetG        — full model: backbone (ConvLSTM + Res-U-Net), three experts
                       (IDW of the supplied gauges, calibrated IMERG, Himawari fusion),
                       a per-pixel source gate, and the output stage (output_stage.py)

Entry point:
  build_model(mcfg, grid_coords_path) → model
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Backbone import (ssl_rainnet_lib.py, in this folder)
# ---------------------------------------------------------------------------
_SCRIPTS_DIR   = Path(__file__).resolve().parent
_ROOT          = _SCRIPTS_DIR.parent
_BACKBONE_DIR  = (_ROOT.parent / "RainfallInterpolation" / "colab").resolve()

if str(_BACKBONE_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKBONE_DIR))

# ssl_rainnet_lib defines classes + module-level globals; no I/O on import.
from ssl_rainnet_lib import (   # type: ignore[import]
    SSLRainNet,
    DEMAttentionGate,
    ResBlock,
    Config as BackboneConfig,
)
from output_stage import OutputStage


# ---------------------------------------------------------------------------
# Model config
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    """Hyperparameters for the gauge-conditioned extension modules."""
    # Gauge MLP
    GAUGE_MLP_HIDDEN:    int   = 64
    GAUGE_MLP_LAYERS:    int   = 3       # 3 Linear layers (see GaugeMLPEncoder)

    # RBF projection
    RBF_SIGMA_KM:        float = 20.0   # init σ ≈ 20 km (≈ 10 cells)
    RBF_SIGMA_LEARNABLE: bool  = True   # nn.Parameter if True; fixed buffer if False

    # Backbone dims
    CONVLSTM_HIDDEN: int = 96
    RESUNET_BASE:    int = 96

    # --- Expert calibration init ---------------------------------------------
    # The three mixture experts are TRUE log1p(mm) quantities at init.
    # x_gpm / gauge_map[:,0] are z-scored, so the identity calibration is
    # e = std·z + mean. train_g._make_mcfg sets these from the run's
    # authoritative norm stats; the defaults are only placeholders.
    GPM_LOG_MEAN:  float = 0.0838
    GPM_LOG_STD:   float = 0.3450
    GAUGE_LOG_STD: float = 0.3056   # fold-0 value; per-fold override in train_g
    GAUGE_LOG_MEAN: float = 0.0833  # fold-0 value; per-fold override in train_g

    # --- Analytical IDW gauge expert ---------------------------------------------
    # e_gauge = log1p(IDW(supplied gauge mm)) — parameter-free interpolation
    # identical in form to the IDW evaluation baseline, so the model's floor
    # at the gauges is the IDW baseline. The learned MLP/RBF path still feeds
    # the attention gates and the fusion block.
    IDW_POWER:       float = 2.0    # match baseline_idw (1/d²)
    IDW_D2_FLOOR_KM2: float = 0.25  # ≥(0.5 km)² so the gauge's own cell is finite

    # --- Expert and gate switches (the ablation turns one off at a time) --------
    USE_HIMAWARI_EXPERT: bool = True  # False: zero e_sat, renorm mix
    USE_GPM_EXPERT:      bool = True  # False: zero e_gpm, renorm mix
    USE_SOURCE_GATE:     bool = True  # False: equal-weight mix [1/3,1/3,1/3]

    # --- Expert floor ----------------------------------------------------------------
    # Lowest log1p(mm) value each expert may take before the mm-space blend.
    # 0.0 keeps every expert >= 0 mm, so no expert can subtract rain from the
    # others. train_g stores it in ckpt["model_config"].
    EXPERT_LOG_FLOOR: float = 0.0

    # Learnable output stage (output_stage.py): merges the network's map with the
    # supplied gauges and compresses the far field in clear IMERG over-estimates.
    OUTPUT_STAGE: bool = True


# ---------------------------------------------------------------------------
# Gauge MLP encoder
# ---------------------------------------------------------------------------
class GaugeMLPEncoder(nn.Module):
    """Shared 3-layer MLP applied independently to every gauge in a batch.

    Input per gauge: [lat_n, lon_n, value]   (all normalised by the caller)
    Output per gauge: scalar embedding

    Parameters
    ----------
    hidden : int
        Hidden dimension D (default 64).
    """

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, N, 3)  — [lat_n, lon_n, value] per gauge

        Returns
        -------
        (B, N)  — scalar embedding per gauge

        Residual skip: output = MLP(x) + x[..., 2]
        At initialisation MLP ≈ 0, so gauge_scalars ≈ gauge_val (z-scored).
        This ensures gauge_map[:,0] carries a meaningful spatial signal from
        step 0 rather than being near-zero until the MLP converges.
        """
        return self.net(x).squeeze(-1) + x[..., 2]  # (B, N)  residual from gauge_val


# ---------------------------------------------------------------------------
# Gauge RBF projection
# ---------------------------------------------------------------------------
class GaugeRBFProjection(nn.Module):
    """Spread N gauge scalar embeddings to a 2-channel (H, W) spatial map
    using a Gaussian RBF kernel with learnable length-scale σ.

    Output channels
    ---------------
    [0] weighted_value  = Σ_g w_g v_g / (Σ_g w_g + ε)
    [1] confidence      = max_g(w_g)

    where  w_g = exp(−d²/σ²) · input_mask_g

    Distances are computed in km using a flat-earth approximation centred on
    the grid midpoint to avoid float32 precision loss from large absolute coords.

    Parameters
    ----------
    grid_lat    : (H,) latitude array in degrees (descending, row 0 = north)
    grid_lon    : (W,) longitude array in degrees
    sigma_km    : initial σ in km (default 20 km ≈ 10 cells)
    learnable   : if True, σ is an nn.Parameter; otherwise a fixed buffer
    """

    LAT_KM: float = 111.0  # 1° latitude ≈ 111 km everywhere

    def __init__(
        self,
        grid_lat: np.ndarray,
        grid_lon: np.ndarray,
        sigma_km: float = 20.0,
        learnable: bool = True,
    ):
        super().__init__()

        self._lat_mid = float(grid_lat.mean())
        self._lon_mid = float(grid_lon.mean())
        self._lon_km  = self.LAT_KM * math.cos(math.radians(self._lat_mid))

        # Grid buffers in km, centred at grid midpoint  (avoids large-value float32 issues)
        lat_km  = torch.tensor((grid_lat - self._lat_mid) * self.LAT_KM, dtype=torch.float32)
        lon_km  = torch.tensor((grid_lon - self._lon_mid) * self._lon_km, dtype=torch.float32)
        lat2d   = lat_km.unsqueeze(1).expand(len(grid_lat), len(grid_lon)).contiguous()
        lon2d   = lon_km.unsqueeze(0).expand(len(grid_lat), len(grid_lon)).contiguous()
        self.register_buffer("lat2d_km", lat2d)
        self.register_buffer("lon2d_km", lon2d)

        # σ parameterised via softplus so it stays positive:
        #   σ = softplus(σ_raw) + 1e-3
        # softplus_inv(σ) ≈ σ for large σ, so init σ_raw ≈ log(exp(σ)−1) ≈ σ
        sigma_raw_init = math.log(math.exp(sigma_km) - 1.0)
        if learnable:
            self._sigma_raw = nn.Parameter(
                torch.tensor(sigma_raw_init, dtype=torch.float32)
            )
        else:
            self.register_buffer(
                "_sigma_raw", torch.tensor(sigma_raw_init, dtype=torch.float32)
            )
        self.learnable = learnable

    @property
    def sigma_km(self) -> torch.Tensor:
        """Current σ in km (always positive)."""
        return F.softplus(self._sigma_raw) + 1e-3

    def forward(
        self,
        gauge_latlon:      torch.Tensor,
        gauge_scalars:     torch.Tensor,
        gauge_input_mask:  torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        gauge_latlon      : (B, N, 2)  lat/lon in degrees
        gauge_scalars     : (B, N)     scalar MLP embedding per gauge
        gauge_input_mask  : (B, N)  bool — True = gauge is an input (not held-out)

        Returns
        -------
        (B, 2, H, W)  — [weighted_value, confidence]
        """
        B, N, _ = gauge_latlon.shape
        H, W    = self.lat2d_km.shape   # type: ignore[attr-defined]

        # Gauge positions in centred km coords  (B, N)
        gauge_lat_km = (gauge_latlon[:, :, 0] - self._lat_mid) * self.LAT_KM
        gauge_lon_km = (gauge_latlon[:, :, 1] - self._lon_mid) * self._lon_km

        # Squared distances  (B, N, H, W)
        dlat  = self.lat2d_km[None, None] - gauge_lat_km[:, :, None, None]  # type: ignore
        dlon  = self.lon2d_km[None, None] - gauge_lon_km[:, :, None, None]  # type: ignore
        dist2 = dlat * dlat + dlon * dlon

        # RBF weights, zeroed for non-input gauges
        sigma = self.sigma_km
        w     = torch.exp(-dist2 / (sigma * sigma))           # (B, N, H, W)
        mask_f = gauge_input_mask.float()[:, :, None, None]   # (B, N, 1, 1)
        w      = w * mask_f

        # Weighted value  (B, H, W)
        v            = gauge_scalars[:, :, None, None]         # (B, N, 1, 1)
        weighted_val = (w * v).sum(dim=1) / (w.sum(dim=1) + 1e-8)

        # Confidence = max_g(w_g)  (B, H, W)
        confidence, _ = w.max(dim=1)

        return torch.stack([weighted_val, confidence], dim=1)  # (B, 2, H, W)

    def idw_mm_field(
        self,
        gauge_latlon:     torch.Tensor,
        gauge_mm:         torch.Tensor,
        gauge_input_mask: torch.Tensor,
        power:            float = 2.0,
        d2_floor_km2:     float = 0.25,
    ) -> torch.Tensor:
        """Analytical IDW interpolation of supplied gauge values.

        Parameter-free Inverse-Distance-Weighting in PHYSICAL mm space,
        matching train_g.baseline_idw (1/d^power on km distances). Used as
        the gauge expert so the model's floor at gauge locations equals the
        IDW baseline by construction — interpolation is not re-learned (and
        cannot be memorised per-station).

        Parameters
        ----------
        gauge_latlon      : (B, N, 2) lat/lon degrees
        gauge_mm          : (B, N)    gauge values in mm (NOT z-scored)
        gauge_input_mask  : (B, N) bool — True = supplied gauge
        power             : IDW exponent on distance (2 → weights 1/d²)
        d2_floor_km2      : floor on squared distance so a gauge's own cell
                            gets a large-but-finite weight (field ≈ gauge value)

        Returns
        -------
        (B, 1, H, W) interpolated mm field; all-zero when no gauges supplied
        (gauge-dropout samples — the gate's conf input is also 0 there).
        """
        gauge_lat_km = (gauge_latlon[:, :, 0] - self._lat_mid) * self.LAT_KM
        gauge_lon_km = (gauge_latlon[:, :, 1] - self._lon_mid) * self._lon_km

        dlat  = self.lat2d_km[None, None] - gauge_lat_km[:, :, None, None]  # type: ignore
        dlon  = self.lon2d_km[None, None] - gauge_lon_km[:, :, None, None]  # type: ignore
        dist2 = (dlat * dlat + dlon * dlon).clamp_min(d2_floor_km2)         # (B, N, H, W)

        w = dist2.pow(-power / 2.0) * gauge_input_mask.float()[:, :, None, None]
        field = (w * gauge_mm[:, :, None, None]).sum(dim=1) / (w.sum(dim=1) + 1e-8)
        return field.unsqueeze(1).clamp_min(0.0)            # (B, 1, H, W)


# ---------------------------------------------------------------------------
# Fusion refinement block
# ---------------------------------------------------------------------------
class FusionRefine(nn.Module):
    """Fuse decoder output d1 with GPM, gauge map, and DEM via 2× ResBlock.

    Concatenation:  d1(96) ‖ x_gpm(1) ‖ gauge_map(2) ‖ x_dem(4)  →  103 channels
    Output:         (B, base, H, W)
    """

    def __init__(self, base: int = 96):
        super().__init__()
        in_ch = base + 1 + 2 + 4   # 103
        self.r1 = ResBlock(in_ch, base)
        self.r2 = ResBlock(base,  base)

    def forward(
        self,
        d1:        torch.Tensor,
        x_gpm:     torch.Tensor,
        gauge_map: torch.Tensor,
        x_dem:     torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([d1, x_gpm, gauge_map, x_dem], dim=1)  # (B, 103, H, W)
        return self.r2(self.r1(x))


# ---------------------------------------------------------------------------
# GPM expert calibration  (rate-dependent IMERG bias correction)
# ---------------------------------------------------------------------------
class _GPMCalibration(nn.Module):
    """Per-pixel z-scored-GPM → log1p(mm) calibration: linear + nonlinear.

    out = lin(x) + nl(x), where `lin` is a 1×1 conv initialised to
    `init_scale·x + init_bias` and `nl` is a tiny 1×1 MLP with a
    ZERO-initialised output layer (so the module starts as the pure linear
    map). With init_scale = gpm_log_std and init_bias = gpm_log_mean the
    module is an EXACT identity at init: e_gpm = log1p(gpm_mm). Any other
    scale distorts peaks exponentially after expm1. The nonlinear branch lets training correct IMERG's
    rate-dependent bias — over-detection of light rain vs underestimation of
    convective peaks — which a single global scale cannot do without
    squashing extremes.
    """

    def __init__(self, init_scale: float = 0.345, init_bias: float = 0.0838,
                 hidden: int = 8):
        super().__init__()
        self.lin = nn.Conv2d(1, 1, 1)
        nn.init.constant_(self.lin.weight, init_scale)
        nn.init.constant_(self.lin.bias, init_bias)
        self.nl = nn.Sequential(
            nn.Conv2d(1, hidden, 1),
            nn.SiLU(),
            nn.Conv2d(hidden, 1, 1),
        )
        nn.init.zeros_(self.nl[2].weight)   # correction starts at exactly 0
        nn.init.zeros_(self.nl[2].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x) + self.nl(x)


# ---------------------------------------------------------------------------
# Expert blend
# ---------------------------------------------------------------------------
def blend_experts(
    e_gauge:   torch.Tensor,
    e_gpm:     torch.Tensor,
    e_sat:     torch.Tensor,
    mix:       torch.Tensor,
    log_floor: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Blend the three log1p(mm) experts in mm space.

    Each expert is clamped to [log_floor, 6] in log1p space (expm1(6) = 402 mm,
    above the 300 mm/hr QC cap) and converted to mm; the output is the
    mix-weighted sum in mm, returned in log1p(mm). With log_floor >= 0 no
    expert can be negative, so the final clamp never takes effect.

    Returns (rain_logmm (B,1,H,W), experts_mm (B,3,H,W) = [gauge, gpm, sat]).
    """
    mm_gauge = torch.expm1(e_gauge.clamp(min=log_floor, max=6.0))
    mm_gpm   = torch.expm1(e_gpm.clamp(min=log_floor, max=6.0))
    mm_sat   = torch.expm1(e_sat.clamp(min=log_floor, max=6.0))
    rain_mm  = (
        mix[:, 0:1] * mm_gauge
        + mix[:, 1:2] * mm_gpm
        + mix[:, 2:3] * mm_sat
    )
    rain = torch.log1p(rain_mm.clamp_min(0.0))
    return rain, torch.cat([mm_gauge, mm_gpm, mm_sat], dim=1)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------
class SSLRainNetG(SSLRainNet):
    """Gauge-conditioned SSL-RainNet-G.

    Extends SSLRainNet with a gauge point-encoder (MLP → RBF → 2-channel
    spatial map), gauge attention gates at all three skip connections, a GPM +
    gauge + DEM fusion refinement block, and a 2 km rainfall output head.

    Backbone layers (from ssl_rainnet_lib.SSLRainNet)
    --------------------------------------------------
    temporal, in_proj, enc1/2/3, bottleneck, up1/2/3, att1/2/3, dec1/2/3,
    head_him, head_imerg

    Gauge-conditioned layers
    ------------------------
    gauge_mlp, gauge_rbf, att1g/att2g/att3g, fusion, head_g, gauge_residual_proj,
    gpm_residual_proj, source_gate, output_stage

    Forward inputs (tensors from RainNetGDataset batch)
    ----------------------------------------------------
    x_him            : (B, 6, 6, H, W)   6 raw 10-min Himawari frames × 6 bands
    x_dem            : (B, 4, H, W)       DEM z-scored
    x_gpm            : (B, 1, H, W)       GPM log1p+z
    gauge_latlon     : (B, N, 2)           lat/lon in degrees
    gauge_val        : (B, N)              log1p-normalised gauge readings
    gauge_input_mask : (B, N)  bool        True = gauge is an input (supplied)

    Forward outputs
    ---------------
    'rain'          : (B, 1, H, W)   MAIN 2 km rainfall output (the output stage's F)
    'rain_m'        : (B, 1, H, W)   the gate's blend M, before the output stage
    'imerg'         : (B, 1, H, W)   aux IMERG head of the backbone (not in the loss)
    'him'           : (B, 6, H, W)   aux Himawari head of the backbone (not in the loss)
    'gauge_map'     : (B, 2, H, W)   RBF-interpolated field (value + confidence)
    'gauge_scalars' : (B, N)          raw MLP embeddings per gauge
    'sigma_km'      : scalar          current learnable σ for logging
    'experts_mm'    : (B, 3, H, W)   experts in mm after the floor [gauge, gpm, sat]
    """

    def __init__(
        self,
        bb_config:  BackboneConfig,
        mcfg:       ModelConfig,
        grid_lat:   np.ndarray,
        grid_lon:   np.ndarray,
    ):
        super().__init__(bb_config)          # builds the backbone layers
        b        = bb_config.RESUNET_BASE    # 96
        GAUGE_CH = 2                         # RBF output channels

        # ---- Gauge branch ----------------------------------------------------
        self.gauge_mlp = GaugeMLPEncoder(hidden=mcfg.GAUGE_MLP_HIDDEN)
        self.gauge_rbf = GaugeRBFProjection(
            grid_lat, grid_lon,
            sigma_km  = mcfg.RBF_SIGMA_KM,
            learnable = mcfg.RBF_SIGMA_LEARNABLE,
        )

        # ---- Gauge attention gates at each skip ---------------------------
        # Reuse the DEMAttentionGate pattern; applied in series after the DEM
        # gate so channel counts are unchanged and DEM gating is preserved.
        # Skip channel counts: e1→b*2=192, e2→b*4=384, e3→b*8=768
        self.att1g = DEMAttentionGate(b * 2, dem_ch=GAUGE_CH)
        self.att2g = DEMAttentionGate(b * 4, dem_ch=GAUGE_CH)
        self.att3g = DEMAttentionGate(b * 8, dem_ch=GAUGE_CH)

        # Init gate biases to +3.0 → sigmoid(3) ≈ 0.95 ≈ identity at step 0, so the
        # gauge gates do not disrupt the decoder signal at the start of training.
        for gm in [self.att1g, self.att2g, self.att3g]:
            nn.init.constant_(gm.gate.bias, 3.0)

        # ---- Fusion decoder + output head ----------------------------------
        self.fusion = FusionRefine(base=b)
        self.head_g = nn.Conv2d(b, 1, 1)

        # ---- Analytical IDW gauge expert ---------------------------------------
        # e_gauge = gauge_residual_proj(log1p(IDW_mm(supplied gauges)))
        # The interpolation itself is PARAMETER-FREE (GaugeRBFProjection.
        # idw_mm_field, 1/d² weights identical to the IDW evaluation baseline)
        # — the model's gauge expert equals the IDW baseline by construction
        # and cannot memorise individual stations.
        # gauge_residual_proj is a 1×1 calibration on log1p(mm), initialised
        # to the exact identity; the learned MLP/RBF path still conditions
        # attention gates, FusionRefine, and the source gate via gauge_map.
        self.gauge_residual_proj = nn.Conv2d(1, 1, 1)
        nn.init.ones_(self.gauge_residual_proj.weight)
        nn.init.zeros_(self.gauge_residual_proj.bias)
        # Gauge z → mm denorm constants for the IDW input (per-fold override
        # via train_g._make_mcfg, like the GPM calibration below)
        self._gauge_log_mean = float(mcfg.GAUGE_LOG_MEAN)
        self._gauge_log_std  = float(mcfg.GAUGE_LOG_STD)
        self._idw_power      = float(mcfg.IDW_POWER)
        self._idw_d2_floor   = float(mcfg.IDW_D2_FLOOR_KM2)

        # ---- Calibrated GPM expert — symmetric to the gauge bypass above.
        # gpm_residual_proj learns the z → log1p(mm) calibration plus a
        # RATE-DEPENDENT IMERG bias correction. A purely linear 1×1 map must
        # shrink globally to fix IMERG's light-rain over-detection, which
        # also squashes the rare convective peaks (severe wettest-hour
        # underestimation). The zero-initialised nonlinear branch lets the
        # calibration suppress drizzle while preserving extremes; at init it
        # is the exact z → log1p(mm) identity (scale = gpm_log_std,
        # bias = gpm_log_mean from the run's norm stats — see ModelConfig).
        # Without a direct output pathway for GPM the gauge branch dominates
        # and the model collapses into a pure gauge interpolator.
        self.gpm_residual_proj = _GPMCalibration(
            init_scale=mcfg.GPM_LOG_STD, init_bias=mcfg.GPM_LOG_MEAN, hidden=8,
        )

        # ---- Source-mixture gate: proportional fusion of the three sources.
        # rain = w_gauge·E_gauge + w_gpm·E_gpm + w_sat·E_sat with per-pixel
        # weights [w_gauge, w_gpm, w_sat] = softmax(source_gate(fused‖conf‖gpm)),
        # so every cell's prediction is an explicit, interpretable convex
        # combination of (1) gauge kriging, (2) calibrated GPM, and
        # (3) the Himawari/backbone fusion expert. The weight maps are
        # returned as 'mix_weights' for visualisation.
        # Init: logit_gauge = +2·conf, logit_gpm = 2 − 2·conf + 0.3·z_gpm,
        # logit_sat = 0 → near gauges ≈ [.76,.12,.12] in dry/light rain,
        # far from gauges ≈ [.12,.76,.12].
        # The +0.3·z_gpm INTENSITY PRIOR makes the GPM logit climb with IMERG's
        # own rain rate (z-scored log: drizzle z≈1–2 → +0.3–0.6, a 19 mm/hr
        # convective core z≈11 → +3.3, w_gpm≈.8 even at conf=1). IMERG's
        # reliability is rate-dependent — poor for drizzle but the only source
        # that sees convective cells away from the gauges. Training refines all
        # entries.
        self.source_gate = nn.Conv2d(b + 2, 3, 1)   # input: fused(96) ‖ conf(1) ‖ x_gpm(1)
        nn.init.zeros_(self.source_gate.weight)
        nn.init.zeros_(self.source_gate.bias)
        with torch.no_grad():
            self.source_gate.weight[0, b, 0, 0] = 2.0      # gauge logit ← conf
            self.source_gate.weight[1, b, 0, 0] = -2.0     # gpm logit   ← −conf
            self.source_gate.bias[1] = 2.0                 # gpm logit   = 2 − 2·conf
            self.source_gate.weight[1, b + 1, 0, 0] = 0.3  # gpm logit  += 0.3·z_gpm

        # Expert and gate switches — stored as plain Python bools (no gradient)
        self._use_source_gate      = bool(mcfg.USE_SOURCE_GATE)
        self._use_himawari_expert  = bool(mcfg.USE_HIMAWARI_EXPERT)
        self._use_gpm_expert       = bool(mcfg.USE_GPM_EXPERT)
        # Expert floor — a plain attribute, not a buffer, so checkpoints keep the
        # same state-dict keys; train_g records it in ckpt["model_config"].
        self._expert_log_floor     = float(mcfg.EXPERT_LOG_FLOOR)

        # Lat/lon normalisation constants (MLP input: lat_n, lon_n ∈ [0,1])
        self.register_buffer("_lat_min", torch.tensor(float(grid_lat.min())))
        self.register_buffer("_lat_max", torch.tensor(float(grid_lat.max())))
        self.register_buffer("_lon_min", torch.tensor(float(grid_lon.min())))
        self.register_buffer("_lon_max", torch.tensor(float(grid_lon.max())))

        # Output stage — off only in the ablation without it (state dict then has no output_stage.*)
        self.output_stage = (OutputStage(mcfg.GPM_LOG_MEAN, mcfg.GPM_LOG_STD)
                             if mcfg.OUTPUT_STAGE else None)

    # ------------------------------------------------------------------
    # Forward pieces: gauge branch, encoder, decoder
    # ------------------------------------------------------------------
    def _gauge_branch(self, gauge_latlon, gauge_val, gauge_input_mask):
        lat_n = (gauge_latlon[..., 0] - self._lat_min) / (     # type: ignore
            self._lat_max - self._lat_min + 1e-8               # type: ignore
        )  # (B, N)
        lon_n = (gauge_latlon[..., 1] - self._lon_min) / (     # type: ignore
            self._lon_max - self._lon_min + 1e-8               # type: ignore
        )  # (B, N)
        mlp_in        = torch.stack([lat_n, lon_n, gauge_val], dim=-1)  # (B, N, 3)
        gauge_scalars = self.gauge_mlp(mlp_in)                          # (B, N)
        gauge_map = self.gauge_rbf(gauge_latlon, gauge_scalars, gauge_input_mask)
        return gauge_scalars, gauge_map                                 # (B, 2, H, W)

    def _encode(self, x_him, x_dem):
        feat = self.temporal(x_him)          # ConvLSTM → (B, 96, H, W)
        x    = self.in_proj(feat)
        e1 = self.enc1(x);  p1 = self.pool(e1)   # e1: (B,192,H,W)
        e2 = self.enc2(p1); p2 = self.pool(e2)   # e2: (B,384,H/2,W/2)
        e3 = self.enc3(p2); p3 = self.pool(e3)   # e3: (B,768,H/4,W/4)
        dem_bn = F.interpolate(x_dem, size=p3.shape[-2:],
                               mode="bilinear", align_corners=False)
        bn = self.bottleneck(torch.cat([p3, dem_bn], dim=1))
        return e1, e2, e3, bn

    def _decode(self, e1, e2, e3, bn, x_dem, x_gpm, gauge_map):
        # AvgPool2d floor-divides odd spatial dims (e.g. 25→12), so the
        # corresponding ConvTranspose2d produces 24 instead of 25.
        # F.interpolate aligns the upsampled tensor to the skip before cat.
        d3 = self.up3(bn)
        if d3.shape[-2:] != e3.shape[-2:]:
            d3 = F.interpolate(d3, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        s3 = self.att3(e3, x_dem)
        gm3 = F.interpolate(gauge_map, size=s3.shape[-2:], mode="bilinear", align_corners=False)
        s3 = self.att3g(s3, gm3)
        d3 = self.dec3(torch.cat([d3, s3], dim=1))

        d2 = self.up2(d3)
        if d2.shape[-2:] != e2.shape[-2:]:
            d2 = F.interpolate(d2, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        s2 = self.att2(e2, x_dem)
        gm2 = F.interpolate(gauge_map, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        s2 = self.att2g(s2, gm2)
        d2 = self.dec2(torch.cat([d2, s2], dim=1))

        d1 = self.up1(d2)
        if d1.shape[-2:] != e1.shape[-2:]:
            d1 = F.interpolate(d1, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        s1 = self.att1(e1, x_dem)
        s1 = self.att1g(s1, gauge_map)      # full resolution — no interpolation needed
        d1 = self.dec1(torch.cat([d1, s1], dim=1))

        fused = self.fusion(d1, x_gpm, gauge_map, x_dem)   # (B, 96, H, W)
        return d1, fused

    def forward(
        self,
        x_him:            torch.Tensor,
        x_dem:            torch.Tensor,
        x_gpm:            torch.Tensor,
        gauge_latlon:     torch.Tensor,
        gauge_val:        torch.Tensor,
        gauge_input_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:

        gauge_scalars, gauge_map = self._gauge_branch(gauge_latlon, gauge_val, gauge_input_mask)
        e1, e2, e3, bn = self._encode(x_him, x_dem)
        d1, fused = self._decode(e1, e2, e3, bn, x_dem, x_gpm, gauge_map)

        conf = gauge_map[:, 1:2]

        # ---- Gauge expert = analytical IDW of supplied gauges ---------------
        # Denorm z-scored gauge_val → mm, IDW-interpolate (parameter-free,
        # 1/d² — same form as the IDW evaluation baseline), back to log1p(mm).
        # Hidden/holdout gauges are zeroed in gauge_val by the caller AND
        # masked out of the IDW weights, so no leakage. Far from the network
        # the IDW field tends to the (distance-weighted) network mean — the
        # GATE handles edge dampening via its conf input.
        gauge_logmm = gauge_val * self._gauge_log_std + self._gauge_log_mean
        gauge_mm    = torch.expm1(gauge_logmm.clamp(min=0.0, max=6.0))
        idw_mm      = self.gauge_rbf.idw_mm_field(
            gauge_latlon, gauge_mm, gauge_input_mask,
            power=self._idw_power, d2_floor_km2=self._idw_d2_floor,
        )

        # Three calibrated experts in log1p(mm), blended proportionally
        e_gauge = self.gauge_residual_proj(torch.log1p(idw_mm))  # IDW (identity init)
        e_gpm   = self.gpm_residual_proj(x_gpm)            # calibrated GPM
        e_sat   = self.head_g(fused)                       # Himawari/backbone fusion

        if self._use_source_gate:
            gate_in = torch.cat([fused, conf, x_gpm], dim=1)  # (B, 98, H, W)
            mix = torch.softmax(self.source_gate(gate_in), dim=1)  # (B, 3, H, W)
        else:
            B_, _, H_, W_ = fused.shape
            mix = fused.new_full((B_, 3, H_, W_), 1.0 / 3.0)

        if not self._use_himawari_expert:
            e_sat = torch.zeros_like(e_sat)
        if not self._use_gpm_expert:
            e_gpm = torch.zeros_like(e_gpm)
        if not (self._use_himawari_expert and self._use_gpm_expert):
            gate_mask = fused.new_tensor([
                1.0,
                1.0 if self._use_gpm_expert      else 0.0,
                1.0 if self._use_himawari_expert  else 0.0,
            ]).view(1, 3, 1, 1)
            mix = mix * gate_mask
            mix = mix / mix.sum(dim=1, keepdim=True).clamp(min=1e-8)

        # Blend the experts IN MM SPACE. A convex blend of
        # log1p values is a geometric mean in mm — it destroys convective
        # peaks: 0.77/0.23 log-blend of a 19 mm core with drizzle ≈ 6 mm, so
        # matching GPM storms would need w_gpm → 1 (softmax saturation the
        # optimizer never reaches). The arithmetic mm blend keeps the output
        # a proportional combination of the three sources while letting a
        # 0.77-weighted 19 mm core stay ≈ 15 mm. Expert logs are clamped to
        # [EXPERT_LOG_FLOOR, 6]; a floor of 0 keeps every expert >= 0 mm.
        rain, experts_mm = blend_experts(
            e_gauge, e_gpm, e_sat, mix, log_floor=self._expert_log_floor,
        )

        out = {
            "rain":          rain,                     # (B, 1, H, W)  MAIN output
            "imerg":         self.head_imerg(d1),      # (B, 1, H, W)  aux backbone head
            "him":           self.head_him(d1),        # (B, 6, H, W)  aux backbone head
            "gauge_map":     gauge_map,                # (B, 2, H, W)
            "gauge_scalars": gauge_scalars,            # (B, N)  MLP embeddings
            "mix_weights":   mix,                      # (B, 3, H, W)  [w_gauge, w_gpm, w_sat]
            "experts_mm":    experts_mm,               # (B, 3, H, W)  [gauge, gpm, sat] mm
            "sigma_km":      self.gauge_rbf.sigma_km, # scalar for logging
        }
        if self.output_stage is not None:
            st = self.output_stage(rain, conf, x_gpm, gauge_latlon, gauge_mm, gauge_input_mask,
                                   self.gauge_rbf)
            out.update({"rain_m": rain, "rain": st["rain"], "stage_k": st["k"],
                        "stage_values": st["values"]})
        return out


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------
def build_model(mcfg: ModelConfig, grid_coords_path: str) -> SSLRainNetG:
    """Build SSLRainNetG (random initialisation, eval mode).

    Parameters
    ----------
    mcfg             : ModelConfig
    grid_coords_path : path to data/processed/grid_coords.npz
    """
    grid     = np.load(grid_coords_path)
    grid_lat = grid["lat"].astype(np.float32)  # (100,)
    grid_lon = grid["lon"].astype(np.float32)  # (112,)

    # Default BackboneConfig with the dimensions made explicit
    bb_config = BackboneConfig()
    bb_config.CONVLSTM_HIDDEN  = mcfg.CONVLSTM_HIDDEN
    bb_config.RESUNET_BASE     = mcfg.RESUNET_BASE
    bb_config.CHANNELS_HIM     = 6
    bb_config.CHANNELS_DEM     = 4
    bb_config.USE_CONVLSTM     = True
    bb_config.USE_DEM          = True
    bb_config.USE_DEM_ATTENTION = True

    model = SSLRainNetG(bb_config, mcfg, grid_lat, grid_lon)
    model.eval()
    return model
