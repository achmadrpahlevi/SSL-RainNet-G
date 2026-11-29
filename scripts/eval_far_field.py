"""
eval_far_field.py — far-field checks of a trained SSL-RainNet-G checkpoint.

Runs one checkpoint in validation mode (all eligible gauges supplied) on the
validation days (Jan and Jul, days 1-10) and on 2025-04-02 19 UTC, and reports how
rain away from the gauges compares with rain near them, with IMERG, and with the
gauge-calibrated far-field table (far_field.py).

Usage:
  python scripts/eval_far_field.py --ckpt PATH --out DIR [--drive-root "G:/My Drive/SSL-RainNet-G"]
                                   [--fold 0] [--max-hours N] [--device cpu]
Writes DIR/far_field_eval.json and DIR/far_field_map_2025040219.png.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_DRIVE_CODE = Path(os.environ.get("SSL_RAINNET_CODE", "G:/My Drive/SSL-RainNet-G/Code"))
if _DRIVE_CODE.is_dir() and str(_DRIVE_CODE) not in sys.path:
    sys.path.append(str(_DRIVE_CODE))      # ssl_rainnet_lib, needed by model_g

import torch  # noqa: E402

from dataset_g import RainNetGDataset, build_dataloader  # noqa: E402
from far_field import WET_MM, far_field_targets, load_lut  # noqa: E402
from losses_g import make_mgr_masks  # noqa: E402
from train_g import (  # noqa: E402
    GColabConfig, _make_gcfg, build_model_from_ckpt, check_data_config, check_lut_scale,
    far_lut_path, load_months, load_shared_data, resolve_paths,
)

VAL_MONTHS = (1, 7)
MAP_MONTH, MAP_TIME = 4, np.datetime64("2025-04-02T19", "h")
THRESHOLDS = {                     # (low, high), high None = unbounded
    "margins_core":     (0.6, None),
    "wet_far_near":     (0.6, None),
    "bin13_far_near":   (0.6, None),
    "table_mean_ratio": (0.7, 1.3),
    "table_wet_ratio":  (0.7, 1.3),
    "min_expert_mm":    (0.0, None),
}


def _km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(h))


def region_masks(gauge_latlons, lat2d: np.ndarray, lon2d: np.ndarray) -> Dict[str, np.ndarray]:
    """near: <= 10 km of a gauge; far: > 30 km from every gauge; margins: rows >= 80 or
    columns >= 96; core: rows 30-74, columns 30-84."""
    dist = np.min([_km(lat2d, lon2d, la, lo) for la, lo in np.asarray(gauge_latlons, float)], axis=0)
    margins = np.zeros(lat2d.shape, bool)
    margins[80:, :] = True
    margins[:, 96:] = True
    core = np.zeros(lat2d.shape, bool)
    core[30:75, 30:85] = True
    return {"near": dist <= 10.0, "far": dist > 30.0, "margins": margins, "core": core}


def _div(a: float, b: float) -> float:
    return a / b if b > 0 else float("nan")


def _passes(value: float, bounds) -> bool:
    lo, hi = bounds
    return math.isfinite(value) and value >= lo and (hi is None or value <= hi)


class FarFieldAccumulator:
    """Pooled sums over hours for the far-field checks; update() takes one hour's 2-D fields."""

    def __init__(self, masks: Dict[str, np.ndarray]):
        self.masks = masks
        self.s: Dict[str, float] = defaultdict(float)
        self.min_expert = math.inf
        self.hours = 0

    def update(self, rain_mm, imerg_mm, table_mean, table_wet, expert_min: float) -> None:
        s = self.s
        for name, sel in self.masks.items():
            s[f"{name}_n"] += int(sel.sum())
            s[f"{name}_rain"] += float(rain_mm[sel].sum())
            s[f"{name}_imerg"] += float(imerg_mm[sel].sum())
            s[f"{name}_wet"] += int((rain_mm[sel] >= WET_MM).sum())
            in_bin = sel & (imerg_mm >= 1.0) & (imerg_mm < 3.0)
            s[f"{name}_bin13_n"] += int(in_bin.sum())
            s[f"{name}_bin13_rain"] += float(rain_mm[in_bin].sum())
        far = self.masks["far"]
        s["far_table_mean"] += float(table_mean[far].sum())
        s["far_table_wet"] += float(table_wet[far].sum())
        self.min_expert = min(self.min_expert, float(expert_min))
        self.hours += 1

    def metrics(self) -> dict:
        s = self.s

        def mean(region: str, what: str = "rain") -> float:
            return _div(s[f"{region}_{what}"], s[f"{region}_n"])

        values = {
            "margins_core":     _div(mean("margins"), mean("core")),
            "wet_far_near":     _div(mean("far", "wet"), mean("near", "wet")),
            "bin13_far_near":   _div(_div(s["far_bin13_rain"], s["far_bin13_n"]),
                                     _div(s["near_bin13_rain"], s["near_bin13_n"])),
            "table_mean_ratio": _div(s["far_rain"], s["far_table_mean"]),
            "table_wet_ratio":  _div(s["far_wet"], s["far_table_wet"]),
            "min_expert_mm":    self.min_expert,
        }
        reference = {
            "far_mean_mm":         mean("far"),
            "near_mean_mm":        mean("near"),
            "far_wet_share":       mean("far", "wet"),
            "table_far_mean_mm":   _div(s["far_table_mean"], s["far_n"]),
            "table_far_wet_share": _div(s["far_table_wet"], s["far_n"]),
            "imerg_margins_core":  _div(mean("margins", "imerg"), mean("core", "imerg")),
            "hours":               self.hours,
        }
        passed = {k: _passes(values[k], THRESHOLDS[k]) for k in THRESHOLDS}
        return {"values": values, "reference": reference, "pass": passed,
                "all_pass": all(passed.values())}


def _to(batch: dict, device) -> dict:
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}


@torch.no_grad()
def _run(model, batch: dict, cfg) -> dict:
    im, _ = make_mgr_masks(batch["gauge_avail"], batch["gauge_holdout"], mode="val",
                           supply_frac=cfg.SUPPLY_FRAC)
    return model(batch["x_him"], batch["x_dem"], batch["x_gpm"], batch["gauge_latlon"],
                 batch["gauge_val"] * im.float(), im)


def _imerg_mm(batch: dict, stats: dict) -> torch.Tensor:
    gpm_logmm = batch["x_gpm"].float() * float(stats["gpm_std"][0]) + float(stats["gpm_mean"][0])
    return torch.expm1(gpm_logmm).clamp_min(0.0)


def evaluate_far_field(model, month_data, gauge_idx, dem, stats, fold, fold_assignment, cfg,
                       lut, device, max_hours: Optional[int] = None,
                       map_png: Optional[Path] = None) -> dict:
    """Far-field metrics for one model on the validation days; optionally the April map."""
    check_lut_scale(lut, cfg)      # table bins must be in the run's IMERG units
    with np.load(cfg.GRID_COORDS_PATH) as z:
        lat2d, lon2d = z["lat2d"].astype(float), z["lon2d"].astype(float)
    masks = region_masks(gauge_idx["latlons"], lat2d, lon2d)
    acc = FarFieldAccumulator(masks)
    gcfg = _make_gcfg(cfg)
    val_md = {m: month_data[m] for m in VAL_MONTHS if m in month_data}
    if not val_md:
        raise ValueError(f"month_data has none of the validation months {VAL_MONTHS}")
    ds = RainNetGDataset(val_md, gauge_idx, dem, stats, fold, fold_assignment, gcfg, mode="val")
    model = model.to(device).eval()
    for batch in build_dataloader(ds, gcfg, shuffle=False):
        batch = _to(batch, device)
        out = _run(model, batch, cfg)
        rain = torch.expm1(out["rain"].float().clamp(min=0.0)).cpu().numpy()
        imerg = _imerg_mm(batch, stats).cpu().numpy()
        m_star, p_star = far_field_targets(lut, batch["x_gpm"], batch["x_him"],
                                           batch["mask_him"], stats)
        m_star, p_star = m_star.cpu().numpy(), p_star.cpu().numpy()
        expert_min = out["experts_mm"].flatten(1).amin(dim=1).cpu().numpy()
        for b in range(rain.shape[0]):
            acc.update(rain[b, 0], imerg[b, 0], m_star[b, 0], p_star[b, 0], expert_min[b])
            if max_hours is not None and acc.hours >= max_hours:
                break
        if max_hours is not None and acc.hours >= max_hours:
            break
    result = acc.metrics()
    result["expert_log_floor"] = float(model._expert_log_floor)
    if map_png is not None and MAP_MONTH in month_data:
        result["map_png"] = str(save_map(model, month_data, gauge_idx, dem, stats, fold,
                                         fold_assignment, cfg, device, Path(map_png)))
    return result


def save_map(model, month_data, gauge_idx, dem, stats, fold, fold_assignment, cfg, device,
             png: Path) -> Path:
    """IMERG and the model at 2025-04-02 19 UTC on one colour scale."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gcfg = _make_gcfg(cfg)
    ds = RainNetGDataset({MAP_MONTH: month_data[MAP_MONTH]}, gauge_idx, dem, stats, fold,
                         fold_assignment, gcfg, mode="val")
    times = [month_data[MAP_MONTH]["time_gpm"][gi].astype("datetime64[h]") for _, gi, _, _, _ in ds.samples]
    if MAP_TIME not in times:
        raise ValueError(f"{MAP_TIME} is not a valid validation sample")
    item = ds[times.index(MAP_TIME)]
    batch = _to({k: (v.unsqueeze(0) if torch.is_tensor(v) else v) for k, v in item.items()}, device)
    out = _run(model.to(device).eval(), batch, cfg)
    rain = torch.expm1(out["rain"].float().clamp(min=0.0))[0, 0].cpu().numpy()
    imerg = _imerg_mm(batch, stats)[0, 0].cpu().numpy()
    vmax = max(float(imerg.max()), float(rain.max()), 1.0)
    pos = gauge_idx["positions"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, field, title in zip(axes, (imerg, rain),
                                ("IMERG", f"model (expert floor {model._expert_log_floor:g})")):
        image = ax.imshow(field, cmap="Blues", vmin=0.0, vmax=vmax)
        ax.scatter(pos[:, 1], pos[:, 0], s=6, c="red", marker="^")
        ax.set_title(f"{title}, 2025-04-02 19 UTC")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(image, ax=axes.tolist(), fraction=0.025, label="mm/h")
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=90, bbox_inches="tight")
    plt.close(fig)
    return png


def print_summary(res: dict) -> None:
    for key, value in res["values"].items():
        print(f"  {key:<18} {value:8.3f}  {'PASS' if res['pass'][key] else 'FAIL'}")
    r = res["reference"]
    print(f"  far mean {r['far_mean_mm']:.3f} mm/h (table {r['table_far_mean_mm']:.3f}), "
          f"near mean {r['near_mean_mm']:.3f}, hours {r['hours']}")
    print(f"  all far-field checks: {'PASS' if res['all_pass'] else 'FAIL'}")


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Far-field checks of a trained checkpoint.")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--drive-root", default="G:/My Drive/SSL-RainNet-G")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--max-hours", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    # IMERG units of the checkpoint (hourly IMERG = mean of the two half-hourly rates)
    ap.add_argument("--gpm-scale", type=float, default=0.5)
    ap.add_argument("--norm-stats", default=None, help="default: checkpoints/norm_stats.json")
    ap.add_argument("--lut", default=None, help="default: checkpoints/far_field_lut_fold{fold}.json")
    return ap.parse_args(argv)


def cli_config(a: argparse.Namespace) -> GColabConfig:
    cfg = GColabConfig()
    cfg.DRIVE_ROOT = a.drive_root
    resolve_paths(cfg)
    cfg.NUM_WORKERS = 0     # local runs: no DataLoader workers (Windows spawn would copy month_data)
    cfg.GPM_SCALE = a.gpm_scale
    if a.norm_stats:
        cfg.NORM_STATS_PATH = a.norm_stats
    if a.lut:
        cfg.FAR_LUT_PATH = a.lut
    return cfg


def check_inputs(cfg: GColabConfig, stats: dict, ckpt_path, fold: int):
    """Checkpoint and table must match the session's IMERG units; checked before the
    minutes of data loading. Returns the table."""
    check_data_config(torch.load(ckpt_path, map_location="cpu", weights_only=False), cfg, stats)
    lut = load_lut(far_lut_path(cfg, fold))
    check_lut_scale(lut, cfg)
    return lut


def main(argv=None) -> int:
    a = parse_args(argv)
    cfg = cli_config(a)
    device = torch.device(a.device)
    gauge_idx, stats, dem, fold_assignment = load_shared_data(cfg)
    lut = check_inputs(cfg, stats, a.ckpt, a.fold)
    month_data = load_months(VAL_MONTHS + (MAP_MONTH,), cfg)
    model = build_model_from_ckpt(cfg, stats, a.fold, a.ckpt, device)
    out = Path(a.out)
    res = evaluate_far_field(model, month_data, gauge_idx, dem, stats, a.fold, fold_assignment,
                             cfg, lut, device, max_hours=a.max_hours,
                             map_png=out / "far_field_map_2025040219.png")
    res["ckpt"] = str(a.ckpt)
    out.mkdir(parents=True, exist_ok=True)
    (out / "far_field_eval.json").write_text(json.dumps(res, indent=2))
    print_summary(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
