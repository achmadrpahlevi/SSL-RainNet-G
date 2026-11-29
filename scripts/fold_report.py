"""
fold_report.py — example-hour maps of IMERG, M and F, and the per-fold summary of Result/model.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

CASES = {
    "2025-04-02T19": "0 First example (over-estimate, light rain)",
    "2025-10-27T13": "1 Over-estimate, real rain",
    "2025-01-20T22": "2 Over-estimate, moderate",
    "2025-10-13T06": "3 Drizzle, gauges dry",
    "2025-04-16T09": "4 IMERG false alarm",
    "2025-07-11T04": "5 IMERG agrees (heavy)",
    "2025-10-23T10": "6 IMERG misses the rain",
    "2025-04-16T17": "7 Scattered shower",
    "2025-04-18T08": "8 Dry over gauges, storm elsewhere",
}


def save_stage_maps(model, month_data, gauge_idx, dem, stats, fold, fold_assignment, cfg, device, out_dir) -> list:
    """IMERG, M (network) and F (stage) for each hour in CASES that the data holds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    import eval_far_field as eff
    from dataset_g import RainNetGDataset
    from losses_g import make_mgr_masks
    from train_g import _make_gcfg

    paths, pos_all = [], gauge_idx["positions"]
    model = model.to(device).eval()
    for hour, title in CASES.items():
        month, t = int(hour[5:7]), np.datetime64(hour, "h")
        if month not in month_data:
            continue
        item = None
        for mode in ("val", "test"):
            ds = RainNetGDataset({month: month_data[month]}, gauge_idx, dem, stats, fold, fold_assignment,
                                 _make_gcfg(cfg), mode=mode)
            times = [month_data[month]["time_gpm"][gi].astype("datetime64[h]") for _, gi, _, _, _ in ds.samples]
            if t in times:
                item = ds[times.index(t)]
                break
        if item is None:
            continue
        b = eff._to({k: (v.unsqueeze(0) if torch.is_tensor(v) else v) for k, v in item.items()}, device)
        im, _ = make_mgr_masks(b["gauge_avail"], b["gauge_holdout"], mode="val", supply_frac=cfg.SUPPLY_FRAC)
        with torch.no_grad():
            out = model(b["x_him"], b["x_dem"], b["x_gpm"], b["gauge_latlon"], b["gauge_val"] * im.float(), im)
        imerg = eff._imerg_mm(b, stats)[0, 0].cpu().numpy()
        m = torch.expm1(out.get("rain_m", out["rain"]).float().clamp(min=0))[0, 0].cpu().numpy()
        f = torch.expm1(out["rain"].float().clamp(min=0))[0, 0].cpu().numpy()
        k = float(out["stage_k"][0]) if "stage_k" in out else 1.0
        vmax = max(float(imerg.max()), float(m.max()), 1.0)
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
        for ax, (field, name) in zip(axes, ((imerg, "IMERG"), (m, "M (network)"), (f, "F (SSL-RainNet-G output)"))):
            image = ax.imshow(field, cmap="Blues", vmin=0.0, vmax=vmax)
            ax.scatter(pos_all[:, 1], pos_all[:, 0], s=5, c="red", marker="^")
            ax.set_title(f"{name}\nmean {field.mean():.2f}, max {field.max():.1f}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02, label="mm/h")
        fig.suptitle(f"{title} -- {hour.replace('T', ' ')} UTC, k = {k:.2f}", fontsize=11)
        png = Path(out_dir) / f"stage_map_{hour.replace('-', '').replace('T', '')}.png"
        png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png, dpi=85, bbox_inches="tight")
        plt.close(fig)
        paths.append(png)
    return paths


def _test_cols(tm: dict) -> dict:
    m = tm["8F_bilinear"]["model"]
    far = [b["r2_model"] for b in tm["8C_distance_bins"] if b["bin_km"] == "15-inf"]
    csi = {c["thr_mm"]: c["model"]["csi"] for c in tm["8G_heavy_rain"]["categorical"]}
    return {"r2": m["r2"], "rmse": m["rmse_mm"], "r2_far": far[0] if far else float("nan"),
            "csi5": csi.get(5.0, float("nan")), "csi10": csi.get(10.0, float("nan"))}


def _far_cols(ff: dict) -> dict:
    return {"far_mean": ff["values"]["table_mean_ratio"], "far_wet": ff["values"]["table_wet_ratio"],
            "far_pass": int(sum(bool(v) for v in ff["pass"].values()))}


def fold_rows(result_dir, folds=range(5)) -> List[dict]:
    """One row per fold of Result/model with whatever results exist (test gauges, far field)."""
    run, rows = Path(result_dir) / "model", []
    for k in folds:
        row = {"fold": k}
        tm, ff = run / f"fold{k}_test_metrics.json", run / f"fold{k}_far_field_eval.json"
        if tm.exists():
            row.update(_test_cols(json.loads(tm.read_text())))
        if ff.exists():
            row.update(_far_cols(json.loads(ff.read_text())))
        if len(row) > 1:
            rows.append(row)
    return rows


def fold_means(rows: List[dict]) -> Dict[str, Tuple[float, int]]:
    """Mean of each column over the folds that have a finite value, with the fold count."""
    out = {}
    for key in sorted({k for r in rows for k in r if k != "fold"}):
        vals = [r[key] for r in rows if key in r and math.isfinite(r[key])]
        if vals:
            out[key] = (sum(vals) / len(vals), len(vals))
    return out
