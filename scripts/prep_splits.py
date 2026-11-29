"""
prep_splits.py — month split, spatial K-folds, sample weights and provisional statistics
Compute normalisation stats, spatial K-fold, month split, and sample weights.

Outputs (data/processed/):
  norm_stats_local.json  — provisional stats from January (val month only locally)
  station_folds.json     — K=5 spatial station folds (stations shuffled with seed 42, dealt round-robin)
  loso_config.json       — LOSO fallback documentation
  split_config.json      — locked month split
  split_matrix.csv       — fold × month-split reconciliation table
  sample_index.parquet   — January hourly sample index
  sample_weights.npy     — per-sample wet/heavy sampling weights
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
OUT  = ROOT / "data" / "processed"
DS   = ROOT / "Dataset"

sys.path.insert(0, str(ROOT / "scripts"))
from dataset_g import GConfig, build_gauge_index, load_month_eager

cfg = GConfig(
    DATASET_DIR=str(DS),
    PROCESSED_DIR=str(OUT),
)

# ---------------------------------------------------------------------------
# 1. Month split
# ---------------------------------------------------------------------------
print("[1/7] Month split ...")
split_config = {
    "year":                 cfg.YEAR,
    "train_months":         list(cfg.TRAIN_MONTHS),
    "holdout_months":       list(cfg.HOLDOUT_MONTHS),
    "val_within_holdout":   f"days 1-{cfg.VAL_HOLDOUT_DAYS_END}",
    "test_within_holdout":  f"days {cfg.VAL_HOLDOUT_DAYS_END + 1}-end",
    "val_holdout_days_end": cfg.VAL_HOLDOUT_DAYS_END,
}
(OUT / "split_config.json").write_text(json.dumps(split_config, indent=2))
print(f"  saved: {OUT / 'split_config.json'}")

# ---------------------------------------------------------------------------
# 2. Load January (only month available locally — it is a val month)
# ---------------------------------------------------------------------------
print("[2/7] Loading January satellite data ...")
month_data = {1: load_month_eager(1, cfg)}
md_jan = month_data[1]

# ---------------------------------------------------------------------------
# 3. Gauge index (full year — all gauge data)
# ---------------------------------------------------------------------------
print("[3/7] Building gauge index ...")
gauge_idx = build_gauge_index(
    str(OUT / "gauges_long.parquet"),
    str(OUT / "gauge_cell_map.csv"),
    cfg,
)
station_ids = gauge_idx["station_ids"]   # (76,) int64
n_stations  = len(station_ids)
print(f"  {n_stations} active stations")

# ---------------------------------------------------------------------------
# 4. Spatial K-fold
# ---------------------------------------------------------------------------
print("[4/7] Computing distributed K-fold ...")
# Shuffle station indices with fixed seed, then assign round-robin to folds.
# This scatters holdout stations across the Auckland domain so each fold has
# evaluation targets throughout the region (required for MGR: nearby input
# gauges must surround each holdout station, not leave a geographic gap).
latlons = gauge_idx["latlons"]  # (76, 2) float32
rng     = np.random.default_rng(cfg.SEED)
perm    = rng.permutation(n_stations)      # shuffled indices into station_ids
labels  = np.empty(n_stations, dtype=int)
for rank, idx in enumerate(perm):
    labels[idx] = rank % cfg.K_FOLDS       # round-robin → equal-sized folds

fold_assignment = {int(sid): int(lbl) for sid, lbl in zip(station_ids, labels)}
fold_sizes      = [int((labels == k).sum()) for k in range(cfg.K_FOLDS)]
print(f"  fold sizes: {fold_sizes}")

# Assertions: disjoint partition covering all stations
assert set(fold_assignment) == set(int(s) for s in station_ids)
for k in range(cfg.K_FOLDS):
    assert fold_sizes[k] > 0, f"fold {k} is empty"

station_folds = {
    "K":              cfg.K_FOLDS,
    "method":         "random-distributed",
    "seed":           cfg.SEED,
    "n_stations":     n_stations,
    "fold_sizes":     fold_sizes,
    "fold_assignment": {str(k): int(v) for k, v in fold_assignment.items()},
}
(OUT / "station_folds.json").write_text(json.dumps(station_folds, indent=2))
print(f"  saved: {OUT / 'station_folds.json'}")

# LOSO fallback documentation
loso_config = {
    "method": "leave-one-station-out",
    "status": "fallback-not-active",
    "n_stations": n_stations,
    "note": (
        f"Active protocol uses K={cfg.K_FOLDS} random-distributed spatial folds (~15 stations/fold). "
        "LOSO would produce 76 models and 76 evaluation sets. "
        "Activate if any K-fold partition produces zero valid eval pairs."
    ),
}
(OUT / "loso_config.json").write_text(json.dumps(loso_config, indent=2))
print(f"  saved: {OUT / 'loso_config.json'}")

# ---------------------------------------------------------------------------
# 5. Reconcile folds × month split
# ---------------------------------------------------------------------------
print("[5/7] Reconciling folds × month split ...")
split_labels = {
    "train": (cfg.TRAIN_MONTHS,   "all days"),
    "val":   (cfg.HOLDOUT_MONTHS, f"days 1-{cfg.VAL_HOLDOUT_DAYS_END}"),
    "test":  (cfg.HOLDOUT_MONTHS, f"days {cfg.VAL_HOLDOUT_DAYS_END + 1}-end"),
}
rows = []
for fold_k in range(cfg.K_FOLDS):
    n_holdout = fold_sizes[fold_k]
    n_input   = n_stations - n_holdout
    for split_name, (months, day_range) in split_labels.items():
        rows.append({
            "fold":               fold_k,
            "split":              split_name,
            "n_months":           len(months),
            "day_range":          day_range,
            "n_holdout_stations": n_holdout,
            "n_input_stations":   n_input,
        })
split_matrix = pd.DataFrame(rows)
split_matrix.to_csv(OUT / "split_matrix.csv", index=False)
print(f"  saved: {OUT / 'split_matrix.csv'}")

# Assertions: no empty cells, disjoint, union = all stations
for fold_k in range(cfg.K_FOLDS):
    for split_name in split_labels:
        r = split_matrix[
            (split_matrix.fold == fold_k) & (split_matrix.split == split_name)
        ].iloc[0]
        assert r["n_holdout_stations"] > 0, f"fold {fold_k} {split_name}: 0 holdout"
        assert r["n_input_stations"]   > 0, f"fold {fold_k} {split_name}: 0 input"

all_holdout: set = set()
for fold_k in range(cfg.K_FOLDS):
    this_fold = {sid for sid, f in fold_assignment.items() if f == fold_k}
    assert len(all_holdout & this_fold) == 0, f"fold {fold_k} overlaps"
    all_holdout |= this_fold
assert all_holdout == set(int(s) for s in station_ids)
print("  assertions passed: folds non-empty, disjoint, union = all 76 stations")

# ---------------------------------------------------------------------------
# 6. Sample index for January
# ---------------------------------------------------------------------------
print("[6/7] Building January sample index ...")
T_HIM  = cfg.T_HIM
thim   = md_jan["time_him"].astype("datetime64[m]")
tgpm   = md_jan["time_gpm"].astype("datetime64[m]")
mask_g = md_jan["mask_gpm_hourly"]
mask_h = md_jan["mask_him"].astype(bool)

gauge_hours  = gauge_idx["gauge_hours"]
hour_to_row  = {h: i for i, h in enumerate(gauge_hours)}

index_rows = []
for gi_idx in range(len(tgpm)):
    if not mask_g[gi_idx]:
        continue
    t0   = tgpm[gi_idx]
    want = np.array([t0 + np.timedelta64(10 * k, "m") for k in range(T_HIM)])
    idxs = np.searchsorted(thim, want, side="left")
    idxs = np.clip(idxs, 0, len(thim) - 1)
    dt_m = np.abs((thim[idxs] - want).astype("timedelta64[m]").astype(int))
    him_valid = (dt_m <= 5) & mask_h[idxs]
    if him_valid.sum() == 0:
        continue
    t_hour = t0.astype("datetime64[h]")
    if t_hour not in hour_to_row:
        continue
    gpm_max = float(np.nanmax(md_jan["X_gpm"][gi_idx, :, :, 0].astype(np.float32)))
    gpm_max = max(gpm_max, 0.0)
    index_rows.append({
        "month":        1,
        "gi":           gi_idx,
        "t_hour":       str(t_hour),
        "n_him_valid":  int(him_valid.sum()),
        "gpm_max_mm":   gpm_max,
    })

sample_index = pd.DataFrame(index_rows)
sample_index.to_parquet(OUT / "sample_index.parquet", index=False)
print(f"  {len(sample_index)} valid samples in January")
print(f"  saved: {OUT / 'sample_index.parquet'}")

# Sampler weights
sample_weights = np.where(
    sample_index["gpm_max_mm"] >= cfg.HEAVY_RAIN_THR_MM,
    cfg.HEAVY_WEIGHT,
    np.where(sample_index["gpm_max_mm"] > 0.0, cfg.WET_WEIGHT, cfg.DRY_WEIGHT),
).astype(np.float32)
np.save(str(OUT / "sample_weights.npy"), sample_weights)
n_heavy = int((sample_index["gpm_max_mm"] >= cfg.HEAVY_RAIN_THR_MM).sum())
n_wet   = int(((sample_index["gpm_max_mm"] > 0) &
               (sample_index["gpm_max_mm"] < cfg.HEAVY_RAIN_THR_MM)).sum())
n_dry   = int((sample_index["gpm_max_mm"] == 0).sum())
print(f"  weight distribution: dry={n_dry} wet={n_wet} heavy={n_heavy}")
print(f"  saved: {OUT / 'sample_weights.npy'}")

# ---------------------------------------------------------------------------
# 7. Normalisation stats — provisional from January
# ---------------------------------------------------------------------------
print("[7/7] Computing provisional normalisation stats ...")

# Himawari per-channel Welford mean/std
X_him    = md_jan["X_him"]  # (4464, 100, 112, 6) float16
him_count = np.zeros(cfg.CHANNELS_HIM, dtype=np.float64)
him_mean  = np.zeros(cfg.CHANNELS_HIM, dtype=np.float64)
him_M2    = np.zeros(cfg.CHANNELS_HIM, dtype=np.float64)
for t in range(X_him.shape[0]):
    frame = X_him[t].astype(np.float32)  # (100, 112, 6)
    for c in range(cfg.CHANNELS_HIM):
        vals = frame[:, :, c].ravel()
        vals = vals[np.isfinite(vals)]
        n = len(vals)
        if n == 0:
            continue
        new_count    = him_count[c] + n
        delta        = vals - him_mean[c]
        him_mean[c] += delta.sum() / new_count
        delta2       = vals - him_mean[c]
        him_M2[c]   += float((delta * delta2).sum())
        him_count[c] = new_count
him_std  = np.sqrt(him_M2 / np.maximum(him_count - 1, 1)).astype(np.float32)
him_std  = np.maximum(him_std, 1e-6)
him_mean = him_mean.astype(np.float32)
print(f"  him_mean: {him_mean.round(4)}")
print(f"  him_std:  {him_std.round(4)}")

# GPM log1p mean/std
X_gpm    = md_jan["X_gpm"][:, :, :, 0].astype(np.float32)
X_gpm    = np.clip(X_gpm, 0.0, None)
X_gpm_log = np.log1p(X_gpm)
gpm_mean  = float(np.nanmean(X_gpm_log))
gpm_std   = max(float(np.nanstd(X_gpm_log)), 1e-6)
print(f"  gpm_mean: {gpm_mean:.4f}  gpm_std: {gpm_std:.4f}")

# DEM 4-channel stats (static)
d = np.load(str(OUT / "dem_auckland.npz"))
elev  = np.nan_to_num(d["elevation"], nan=0.0).astype(np.float32)
slope = np.nan_to_num(d["slope"],     nan=0.0).astype(np.float32)
asp   = np.nan_to_num(d["aspect"],    nan=0.0).astype(np.float32)
dem_stack = np.stack([elev, slope, np.sin(asp), np.cos(asp)], axis=0)
dem_mean  = dem_stack.reshape(4, -1).mean(axis=1).astype(np.float32)
dem_std   = np.maximum(dem_stack.reshape(4, -1).std(axis=1).astype(np.float32), 1e-6)
print(f"  dem_mean: {dem_mean.round(4)}")
print(f"  dem_std:  {dem_std.round(4)}")

# Per-fold gauge log1p mean/std (over all year's gauge data for provisional)
gauge_vals  = gauge_idx["gauge_vals"]   # (n_hours, 76)
gauge_avail = gauge_idx["gauge_avail"]  # (n_hours, 76)
gauge_log_mean_by_fold = []
gauge_log_std_by_fold  = []
for fold_k in range(cfg.K_FOLDS):
    non_holdout_mask = np.array([
        fold_assignment[int(sid)] != fold_k for sid in station_ids
    ])  # (76,) bool
    vals  = gauge_vals[:, non_holdout_mask]    # (n_hours, n_non_holdout)
    avail = gauge_avail[:, non_holdout_mask]   # (n_hours, n_non_holdout)
    log_vals = np.log1p(np.clip(vals[avail], 0.0, None))
    mu  = float(log_vals.mean()) if len(log_vals) > 0 else 0.0
    std = max(float(log_vals.std()),  1e-6) if len(log_vals) > 1 else 1.0
    gauge_log_mean_by_fold.append(mu)
    gauge_log_std_by_fold.append(std)
    print(f"  fold {fold_k} gauge: mean={mu:.4f}  std={std:.4f}  "
          f"n_non_holdout={int(non_holdout_mask.sum())}")

# GPM normalisation round-trip assertion
test_mm    = np.array([0.0, 0.5, 1.0, 5.0, 10.0, 50.0], dtype=np.float32)
recovered  = np.expm1((np.log1p(test_mm) - gpm_mean) / gpm_std * gpm_std + gpm_mean)
max_err    = float(np.abs(test_mm - recovered).max())
assert max_err < 1e-3, f"GPM round-trip error: {max_err}"
print(f"  GPM round-trip assertion passed (max_err={max_err:.2e})")

# Save
norm_stats = {
    "status": "provisional-local-january-val-month",
    "note": (
        "Himawari and GPM stats from January 2025 only (a validation month). "
        "Gauge stats from all 12 months of gauge data. "
        "Authoritative stats from the 8 training months: train_g.compute_norm_stats_authoritative."
    ),
    "him_mean":               him_mean.tolist(),
    "him_std":                him_std.tolist(),
    "gpm_mean":               gpm_mean,
    "gpm_std":                gpm_std,
    "dem_mean":               dem_mean.tolist(),
    "dem_std":                dem_std.tolist(),
    "gauge_log_mean_by_fold": gauge_log_mean_by_fold,
    "gauge_log_std_by_fold":  gauge_log_std_by_fold,
}
(OUT / "norm_stats_local.json").write_text(json.dumps(norm_stats, indent=2))
print(f"  saved: {OUT / 'norm_stats_local.json'}")

print("\nprep_splits.py complete.")
print("  norm_stats_local.json : provisional stats (January + full-year gauges)")
print("  station_folds.json    : K=5 spatial partition")
print("  loso_config.json      : LOSO fallback documentation")
print("  split_config.json     : month split")
print("  split_matrix.csv      : fold × month reconciliation")
print("  sample_index.parquet  : January sample index")
print("  sample_weights.npy    : wet/heavy sampling weights")
