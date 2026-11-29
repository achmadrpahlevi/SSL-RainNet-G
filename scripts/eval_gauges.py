"""
eval_gauges.py — fold evaluation at held-out gauges (8F bilinear, 8C distance
bins, 8G heavy rain), on the test days or, for the ablation, the validation days.
The model is built by train_g.build_model_from_ckpt, which applies the
checkpoint's own expert floor and output stage.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from dataset_g import GConfig, RainNetGDataset, build_dataloader
from losses_g import LossConfig, make_mgr_masks, sample_at_gauges
from train_g import baseline_idw, build_model_from_ckpt

DIST_EDGES = [0, 5, 10, 15, float("inf")]


def _r2(p, t):
    ss_tot = float(np.sum((t - t.mean())**2))
    return 1.0 - float(np.sum((t - p)**2)) / ss_tot if ss_tot > 0 else float("nan")


def _rmse(p, t):
    return float(np.sqrt(np.mean((p - t)**2)))


def _cc(p, t):
    return float(np.corrcoef(p, t)[0, 1]) if len(p) > 1 else float("nan")


def _row(p, t):
    return {"r2": _r2(p, t), "rmse_mm": _rmse(p, t), "cc": _cc(p, t),
            "mae_mm": float(np.mean(np.abs(p - t))), "bias_mm": float(np.mean(p - t)),
            "n": int(len(t))}


def _cat_scores(p, tr, thr):
    tp = float(((p >= thr) & (tr >= thr)).sum())
    fp = float(((p >= thr) & (tr <  thr)).sum())
    fn = float(((p <  thr) & (tr >= thr)).sum())
    return {
        "csi": tp/(tp+fp+fn) if (tp+fp+fn) > 0 else float("nan"),
        "pod": tp/(tp+fn)    if (tp+fn)    > 0 else float("nan"),
        "far": fp/(tp+fp)    if (tp+fp)    > 0 else float("nan"),
        "n_true": int((tr >= thr).sum()),
    }


def _sample_bilinear(field_mm, latlon, lat_max, lat_min, lon_min, lon_max):
    B, _, H, W = field_mm.shape
    lat, lon = latlon[..., 0], latlon[..., 1]
    fr = (lat_max - lat) / (lat_max - lat_min) * (H - 1)
    fc = (lon - lon_min) / (lon_max - lon_min) * (W - 1)
    grid = torch.stack([2*fc/(W-1) - 1.0, 2*fr/(H-1) - 1.0], dim=-1).unsqueeze(2)
    return F.grid_sample(field_mm, grid, mode="bilinear", align_corners=True,
                         padding_mode="border")[:, 0, :, 0]


def collect_test_fold(model, fold, cfg, stats, month_data, gauge_idx, dem,
                      fold_assignment, device, max_hours=None,
                      mode: str = "test") -> Dict[str, np.ndarray]:
    """Held-out-gauge predictions. `max_hours` stops after that many hours (smoke runs). `mode`
    "val" reads the validation days (days 1-10 of the holdout months) instead of the test days
    (ablation protocol)."""
    if mode not in ("test", "val"):
        raise ValueError(f"mode must be 'test' or 'val', not {mode!r}")
    fold_mean = float(stats["gauge_log_mean_by_fold"][fold])
    fold_std  = float(stats["gauge_log_std_by_fold"][fold])
    gpm_mean  = float(stats["gpm_mean"][0])
    gpm_std   = float(stats["gpm_std"][0])

    with torch.no_grad():
        model.gauge_residual_proj.weight.fill_(1.0)
        model.gauge_residual_proj.bias.fill_(0.0)
    model = model.to(device).eval()
    lat_max = float(model._lat_max); lat_min = float(model._lat_min)
    lon_min = float(model._lon_min); lon_max = float(model._lon_max)

    _holdout_months = sorted(set(range(1, 13)) - set(cfg.TRAIN_MONTHS))
    lcfg = LossConfig(supply_frac=cfg.SUPPLY_FRAC)
    gcfg_eval = GConfig(
        DATASET_DIR=cfg.DATASET_DIR, PROCESSED_DIR=cfg.PROCESSED_DIR,
        YEAR=cfg.YEAR, BATCH=cfg.BATCH, NUM_WORKERS=cfg.NUM_WORKERS,
        TRAIN_MONTHS=tuple(sorted(cfg.TRAIN_MONTHS)),
        HOLDOUT_MONTHS=tuple(_holdout_months))
    md = {m: month_data[m] for m in _holdout_months if m in month_data}
    assert md, "No holdout months in month_data. Load the holdout months first."
    ds = RainNetGDataset(md, gauge_idx, dem, stats, fold,
                         fold_assignment, gcfg_eval, mode=mode)
    loader = build_dataloader(ds, gcfg_eval, shuffle=False)
    gen = torch.Generator().manual_seed(0)

    acc = {k: [] for k in ["tgt", "pred_bil", "pred_nn", "gpm_bil", "idw", "dist_km"]}
    n_hours = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}
            im, _ = make_mgr_masks(batch["gauge_avail"], batch["gauge_holdout"],
                                   mode="val", supply_frac=lcfg.supply_frac, generator=gen)
            out = model(batch["x_him"], batch["x_dem"], batch["x_gpm"],
                        batch["gauge_latlon"], batch["gauge_val"] * im.float(), im)

            field_mm  = torch.expm1(out["rain"].clamp(min=0.0))
            pred_nn   = torch.expm1(sample_at_gauges(out["rain"],
                                                      batch["gauge_pos"]).clamp(min=0.0))
            pred_bil  = _sample_bilinear(field_mm, batch["gauge_latlon"],
                                         lat_max, lat_min, lon_min, lon_max).clamp(min=0.0)
            gpm_log   = batch["x_gpm"][:, 0:1] * gpm_std + gpm_mean
            gpm_mm_f  = torch.expm1(gpm_log.clamp(min=0.0))
            gpm_bil   = _sample_bilinear(gpm_mm_f, batch["gauge_latlon"],
                                         lat_max, lat_min, lon_min, lon_max).clamp(min=0.0)
            tgt_logmm = batch["gauge_val"] * fold_std + fold_mean
            tgt_mm    = torch.expm1(tgt_logmm.clamp(min=0.0))

            ll      = batch["gauge_latlon"].cpu().numpy()
            gv_mm   = np.expm1(np.clip(tgt_logmm.cpu().numpy(), 0, None))
            avail_n = batch["gauge_avail"].cpu().numpy()
            hold_n  = batch["gauge_holdout"].cpu().numpy()
            inp_n   = im.cpu().numpy()
            pb_n    = pred_bil.cpu().numpy()
            pn_n    = pred_nn.cpu().numpy()
            gb_n    = gpm_bil.cpu().numpy()
            tg_n    = tgt_mm.cpu().numpy()

            B = ll.shape[0]
            for b in range(B):
                sup = inp_n[b] & avail_n[b]
                hld = hold_n[b] & avail_n[b]
                if sup.sum() == 0 or hld.sum() == 0:
                    continue
                idw_b = baseline_idw(ll[b][sup], gv_mm[b][sup], ll[b][hld])
                lat_s, lon_s = ll[b][sup][:, 0], ll[b][sup][:, 1]
                lat_q, lon_q = ll[b][hld][:, 0], ll[b][hld][:, 1]
                dlat = lat_q[:, None] - lat_s[None, :]
                dlon = (lon_q[:, None] - lon_s[None, :]) * np.cos(np.radians(lat_q[:, None]))
                dmin = (np.sqrt(dlat**2 + dlon**2) * 111.0).min(axis=1)
                acc["tgt"].append(tg_n[b][hld])
                acc["pred_bil"].append(pb_n[b][hld])
                acc["pred_nn"].append(pn_n[b][hld])
                acc["gpm_bil"].append(gb_n[b][hld])
                acc["idw"].append(idw_b)
                acc["dist_km"].append(dmin)
                n_hours += 1
                if max_hours is not None and n_hours >= max_hours:
                    break
            if max_hours is not None and n_hours >= max_hours:
                break

    return {k: np.concatenate(v) if v else np.array([]) for k, v in acc.items()}


def fold_test_metrics(D: Dict[str, np.ndarray], fold: int) -> dict:
    t, pb, pn, gb, idw, dist = (D["tgt"], D["pred_bil"], D["pred_nn"],
                                D["gpm_bil"], D["idw"], D["dist_km"])
    print(f"  n_test_obs={len(t)}")

    # 8.F bilinear
    s8f = {
        "model":   _row(pb, t),
        "nearest": _row(pn, t),
        "idw":     _row(idw, t),
        "gpm":     _row(gb, t),
        "beats_idw_r2": bool(_r2(pb, t) >= _r2(idw, t)),
    }
    print(f"  8.F bilinear: model R2={s8f['model']['r2']:+.4f}"
          f"  IDW R2={s8f['idw']['r2']:+.4f}  GPM R2={s8f['gpm']['r2']:+.4f}")

    # 8.C distance bins
    s8c = []
    for lo, hi in zip(DIST_EDGES[:-1], DIST_EDGES[1:]):
        m = (dist >= lo) & (dist < hi)
        if m.sum() < 20:
            continue
        lbl = f"{lo:.0f}-{'inf' if hi==float('inf') else int(hi)}"
        row = {"bin_km": lbl, "n": int(m.sum()),
               "r2_model": _r2(pb[m], t[m]),    "r2_idw":    _r2(idw[m], t[m]),
               "rmse_model": _rmse(pb[m], t[m]), "rmse_idw": _rmse(idw[m], t[m])}
        s8c.append(row)
        print(f"  8.C {lbl:>7} km  n={row['n']:>5}"
              f"  R2_model={row['r2_model']:+.3f}  R2_IDW={row['r2_idw']:+.3f}")

    # 8.G heavy rain
    s8g_cat = [{"thr_mm": thr,
                "model": _cat_scores(pb, t, thr),
                "idw":   _cat_scores(idw, t, thr)}
               for thr in [1.0, 5.0, 10.0]]
    s8g_cond = []
    for thr in [5.0, 10.0]:
        hv = t >= thr
        if hv.sum() < 10:
            continue
        s8g_cond.append({"thr_mm": thr, "n": int(hv.sum()),
                         "true_mean":  float(t[hv].mean()),
                         "model_mean": float(pb[hv].mean()),
                         "idw_mean":   float(idw[hv].mean()),
                         "rmse_model": float(np.sqrt(((pb[hv]-t[hv])**2).mean())),
                         "rmse_idw":   float(np.sqrt(((idw[hv]-t[hv])**2).mean()))})
    s8g_tail = {nm: {"p95": float(np.percentile(arr, 95)),
                     "p99": float(np.percentile(arr, 99)),
                     "max": float(arr.max())}
                for nm, arr in [("truth", t), ("model", pb), ("idw", idw)]}

    return {
        "fold": fold, "n_test_obs": int(len(t)),
        "8F_bilinear": s8f,
        "8C_distance_bins": s8c,
        "8G_heavy_rain": {"categorical": s8g_cat,
                          "conditional_on_truth": s8g_cond,
                          "tail": s8g_tail},
    }


def evaluate_test_fold(ckpt_path, out_path, fold, cfg, stats, month_data, gauge_idx, dem,
                       fold_assignment, device, mode: str = "test") -> dict:
    """Build the model from its checkpoint (own floor), evaluate, write the JSON. The expert and
    gate switches (USE_*) are not stored in the checkpoint: `cfg` must carry the run's own."""
    model = build_model_from_ckpt(cfg, stats, fold, ckpt_path, device)
    D = collect_test_fold(model, fold, cfg, stats, month_data, gauge_idx, dem,
                          fold_assignment, device, mode=mode)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    metrics = {"mode": mode, **fold_test_metrics(D, fold)}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(metrics, indent=2))
    print(f"  [fold {fold}] saved -> {out_path}")
    return metrics
