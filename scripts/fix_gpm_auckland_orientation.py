"""
fix_gpm_auckland_orientation.py — regenerate GPM_2025_01_auckland.npz.

Root cause (found 2026-06-10): the NZ-wide GPM_2025_01.npz stores its data
with ASCENDING latitude (row 0 = 48S) while its lat metadata claims
descending (row 0 = 34S). The original Auckland crop rows 88:188 therefore
sampled ~44-46S (Southland/Fiordland), not Auckland.

This script:
1. Decides orientation by correlating BOTH candidate Auckland crops against
   the rain gauges (ground truth); the Southern Alps orographic ratio is
   reported as advisory only (IMERG's orographic contrast is too weak for a
   confident standalone call).
2. Crops the TRUE Auckland window and flips rows to the canonical
   descending-lat convention.
3. Aggregates 30-min pairs to hourly (precip summed, QI pairwise min).
4. Validates the new file against the rain gauges (corr must improve and
   peak at lag 0), then writes GPM_2025_01_auckland_FIXED.npz alongside the
   original (the original is NOT modified; swap manually after review).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "Dataset"
PROCESSED = ROOT / "data" / "processed"
sys.path.insert(0, str(ROOT / "scripts"))

from gpm_crop_utils import (  # noqa: E402
    aggregate_gpm_to_hourly,
    detect_row0_is_north,
    hourly_gpm_mask,
)

N = 701
ROW_S, ROW_E = 88, 188     # Auckland lat rows on the north-up 701 grid
COL_S, COL_E = 433, 545


def pearson(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    aa, bb = a[m], b[m]
    if aa.std() == 0 or bb.std() == 0:
        return float("nan")
    return float(np.corrcoef(aa, bb)[0, 1])


print("[1/5] Loading NZ-wide GPM_2025_01.npz ...")
raw = np.load(DATASET / "GPM_2025_01.npz", allow_pickle=True)
rX = raw["X"]  # (1488, 701, 701, 2) float16
mean_map = rX[:, :, :, 0].astype(np.float32).mean(axis=0)

try:
    _, ratio_n, ratio_s = detect_row0_is_north(mean_map)
    print(f"  advisory orographic wet/dry ratio: north-up={ratio_n:.2f}  south-up={ratio_s:.2f}")
except ValueError as e:
    print(f"  advisory orographic check: {e}")

# --- decide orientation from gauge correlation (ground truth) --------------
grid = np.load(PROCESSED / "grid_coords.npz")
lat_akl, lon_akl = grid["lat"], grid["lon"]

cm = pd.read_csv(PROCESSED / "gauge_cell_map.csv")
cm = cm[cm["station_id"] != 648826].sort_values("station_id").reset_index(drop=True)
rows = cm["row"].to_numpy(int)
cols = cm["col"].to_numpy(int)
sids = cm["station_id"].tolist()

time_h = raw["time"][::2]
times = pd.to_datetime(time_h.astype("datetime64[h]").astype("datetime64[ns]"))
gl = pd.read_parquet(PROCESSED / "gauges_long.parquet")
g = gl[gl["station_id"].isin(sids)].copy()
g["hour"] = g["time_utc"].dt.tz_localize(None)
gw = (
    g.pivot_table(index="hour", columns="station_id", values="rainfall_mm", aggfunc="mean")
    .reindex(index=times, columns=sids)
    .to_numpy(dtype=np.float32)
)
fin = np.isfinite(gw)

def gauge_corr_for_rows(row_idx):
    """Hourly gauge corr using only the gauge cells of a candidate crop."""
    at = rX[:, row_idx, COL_S + cols, 0].astype(np.float32)
    at_h = at[0::2] + at[1::2]
    return pearson(gw[fin], at_h[fin])

corr_north_up = gauge_corr_for_rows(ROW_S + rows)               # metadata orientation
corr_south_up = gauge_corr_for_rows(N - 1 - (ROW_S + rows))     # mirrored rows
print(f"  gauge corr if row0=north (as metadata): {corr_north_up:.3f}")
print(f"  gauge corr if row0=south (mirrored)   : {corr_south_up:.3f}")
row0_north = corr_north_up >= corr_south_up
winner, loser = max(corr_north_up, corr_south_up), min(corr_north_up, corr_south_up)
assert winner > 0.3 and winner - loser > 0.2, (
    f"Orientation decision not clear-cut (winner={winner:.3f}, loser={loser:.3f}) — aborting")
print(f"  decided: row 0 = {'NORTH' if row0_north else 'SOUTH'} edge")

print("[2/5] Cropping true Auckland window ...")
if row0_north:
    sub = rX[:, ROW_S:ROW_E, COL_S:COL_E, :]
    print("  data already north-up; standard crop used")
else:
    # data ascending lat: Auckland lives at mirrored rows, then flip to descending
    sub = rX[:, N - ROW_E:N - ROW_S, COL_S:COL_E, :][:, ::-1, :, :]
    print(f"  data south-up; cropped rows {N - ROW_E}:{N - ROW_S} and flipped to descending lat")
sub = np.ascontiguousarray(sub)

print("[3/5] Aggregating 30-min -> hourly ...")
hourly = aggregate_gpm_to_hourly(sub.astype(np.float32), time_axis=0, channel_axis=-1).astype(np.float16)
mask_h = hourly_gpm_mask(raw["mask"])
time_h = raw["time"][::2]
time_str_h = raw["time_str"][::2]
print(f"  hourly X: {hourly.shape}  precip range {float(hourly[..., 0].min()):.2f}..{float(hourly[..., 0].max()):.2f}")
print(f"  QI range {float(hourly[..., 1].min()):.3f}..{float(hourly[..., 1].max()):.3f}")

print("[4/5] Validating against gauges ...")
prec = hourly[:, :, :, 0].astype(np.float32)
at_g = prec[:, rows, cols]
fin = np.isfinite(gw)
wet = fin & ((gw > 0.1) | (at_g > 0.1))
ca = pearson(gw[fin], at_g[fin])
cw = pearson(gw[wet], at_g[wet])
cn = pearson(np.nanmean(gw, axis=1), at_g.mean(axis=1))
print(f"  corr_all={ca:.3f}  corr_wet={cw:.3f}  network_corr={cn:.3f}")

print("  lag sweep (should peak at 0):")
best_lag, best_c = 0, -9.9
for lag in range(-4, 5):
    if lag > 0:
        a, b = np.nanmean(gw, axis=1)[:-lag], at_g.mean(axis=1)[lag:]
    elif lag < 0:
        a, b = np.nanmean(gw, axis=1)[-lag:], at_g.mean(axis=1)[:lag]
    else:
        a, b = np.nanmean(gw, axis=1), at_g.mean(axis=1)
    c = pearson(a, b)
    if c > best_c:
        best_lag, best_c = lag, c
    print(f"    lag {lag:+d}: {c:.3f}")

assert ca > 0.3, f"corr_all={ca:.3f} too low — fix did not work, NOT writing file"
assert cn > 0.5, f"network corr={cn:.3f} too low — fix did not work, NOT writing file"
assert abs(best_lag) <= 1, f"best lag {best_lag} != 0 — time alignment issue, NOT writing file"

print("[5/5] Writing corrected GPM_2025_01_auckland_FIXED.npz ...")
out_path = DATASET / "GPM_2025_01_auckland_FIXED.npz"
np.savez_compressed(
    out_path,
    X=hourly,
    mask=mask_h.astype(np.uint8),
    time_str=time_str_h,
    time=time_h,
    channels=raw["channels"],
    lat=lat_akl.astype(np.float32),
    lon=lon_akl.astype(np.float32),
    cadence_minutes=np.array([60], dtype=raw["cadence_minutes"].dtype),
    start_time=raw["start_time"],
    end_time=np.array([str(time_str_h[-1])]),
)
print(f"  wrote {out_path}")
print("  NOTE: original GPM_2025_01_auckland.npz left untouched — swap manually:")
print("    move Dataset\\GPM_2025_01_auckland_FIXED.npz over Dataset\\GPM_2025_01_auckland.npz")
print("\nDone — corrected-orientation GPM Auckland file generated and validated.")
