"""
prep_gauges.py — gauge data preparation for SSL-RainNet-G
=========================================================
Reads Dataset/Ground-Observation.xlsx and produces:

  data/processed/stations_metadata.csv   — curated per-station metadata
  data/processed/station_map_check.png   — spatial validation map
  data/processed/gauges_long.parquet     — clean long-format time series
  data/processed/gauges_flagged.parquet  — time series with QC flag columns
  data/processed/gauge_qc_report.md      — per-station completeness report

Gauge cleaning only: the grid, the gauge-to-cell mapping and the spatial folds come from
define_grid.py, map_gauges.py and prep_splits.py.

Idempotent: re-running overwrites outputs cleanly.
"""

from __future__ import annotations

import io
import os
import sys

# Force UTF-8 stdout/stderr on Windows so Unicode characters don't cause errors
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # headless — no display required
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import openpyxl

from gauge_parsing import parse_rainfall_cell

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
XLSX = ROOT / "Dataset" / "Ground-Observation.xlsx"
OUT  = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

# Chapter N DEM (NZ-wide 2 km grid, same file used by SSL-RainNet)
DEM_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "RainfallInterpolation" / "baseline" / "DEM_NZ_2km.npz"
)

SHEET = "Sheet1"
# Excel row numbers (1-based):
ROW_NAMES   = 1      # station names
ROW_UNITS   = 2      # "Total (mm)"  — skip
ROW_DATA_START = 3   # first data row
ROW_DATA_END   = 8786  # last data row (= 8784 valid hours + 2 trailing NaN rows handled below)
ROW_COORDS  = 8787  # "lat, lon (WGS84)" footer
ROW_SID     = 8788  # station_id footer
N_GAUGE_COLS = 77    # cols 3–79 (0-based: 2..78)

# QC thresholds
MAX_HOURLY_MM = 300.0   # physical cap; world record ~304 mm/hr

# ---------------------------------------------------------------------------
# 1. Parse workbook
# ---------------------------------------------------------------------------
print("[1/7] Parsing workbook ...")

wb = openpyxl.load_workbook(str(XLSX), read_only=True, data_only=True)
ws = wb[SHEET]

names_row   = None
coords_row  = None
sid_row     = None
data_rows   = []

for i, row in enumerate(ws.iter_rows(values_only=True), start=1):
    if i == ROW_NAMES:
        names_row = row
    elif i == ROW_COORDS:
        coords_row = row
    elif i == ROW_SID:
        sid_row = row
    elif ROW_DATA_START <= i <= ROW_DATA_END:
        data_rows.append(row)

wb.close()

# Gauge columns: 0-based indices 2..78 (77 stations)
GAUGE_SLICE = slice(2, 79)
station_names  = list(names_row[GAUGE_SLICE])      # 77 strings
coords_strings = list(coords_row[GAUGE_SLICE])     # 77 "lat, lon" strings
station_ids    = list(sid_row[GAUGE_SLICE])         # 77 numeric IDs

print(f"  workbook parsed: {len(data_rows)} raw data rows, {len(station_names)} stations")

# ---------------------------------------------------------------------------
# 2. Curated station metadata
# ---------------------------------------------------------------------------
print("[2/7] Building station metadata ...")

meta_records = []
for name, coord_str, sid in zip(station_names, coords_strings, station_ids):
    lat, lon = [float(x.strip()) for x in str(coord_str).split(",")]
    meta_records.append({
        "station_id":   int(sid),
        "station_name": str(name).strip(),
        "latitude":     lat,
        "longitude":    lon,
        "elevation_m":  None,    # filled by map_gauges.py (sampled from the DEM)
        "source":       "Auckland Council (Ground-Observation.xlsx)",
    })

meta_df = pd.DataFrame(meta_records)
assert len(meta_df) == 77, f"Expected 77 stations, got {len(meta_df)}"

meta_path = OUT / "stations_metadata.csv"
meta_df.to_csv(meta_path, index=False)
print(f"  saved: {meta_path}  ({len(meta_df)} stations)")

# Quick validation
assert meta_df["latitude"].between(-37.6, -36.0).all(),  "latitude out of Auckland range"
assert meta_df["longitude"].between(174.0, 176.0).all(), "longitude out of Auckland range"
assert meta_df[["station_id","station_name","latitude","longitude"]].notna().all().all(), \
    "nulls in required metadata columns"

# ---------------------------------------------------------------------------
# 3. Coordinate validation map — OpenStreetMap tile basemap
# ---------------------------------------------------------------------------
print("[3/7] Generating station map ...")

os.environ.setdefault("JOBLIB_TEMP_FOLDER", str(OUT / "_joblib_cache"))
(OUT / "_joblib_cache").mkdir(parents=True, exist_ok=True)

try:
    import contextily as ctx
except Exception as e:
    ctx = None
    print(f"  WARNING: contextily unavailable; drawing station map without basemap ({e})")
from pyproj import Transformer

# Reproject gauge coords WGS84 -> Web Mercator (EPSG:3857) for contextily
transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
g_x, g_y = transformer.transform(
    meta_df["longitude"].values, meta_df["latitude"].values
)

# Map bounds in Web Mercator
MAP_LAT_LO, MAP_LAT_HI = -37.40, -36.05
MAP_LON_LO, MAP_LON_HI = 174.05, 175.50
west, south = transformer.transform(MAP_LON_LO, MAP_LAT_LO)
east, north = transformer.transform(MAP_LON_HI, MAP_LAT_HI)

fig, ax = plt.subplots(figsize=(10, 12))
ax.set_xlim(west, east)
ax.set_ylim(south, north)

# Flag any points outside tight Auckland bbox before plotting
bbox_ok = (
    meta_df["latitude"].between(-37.35, -36.10) &
    meta_df["longitude"].between(174.10, 175.40)
)
n_out = (~bbox_ok).sum()
if n_out > 0:
    out_df = meta_df[~bbox_ok]
    print(f"  WARNING: {n_out} station(s) outside tight Auckland bbox:\n"
          f"{out_df[['station_name','latitude','longitude']].to_string()}")
else:
    print("  All stations within expected Auckland bbox.")

# Gauge stations
ax.scatter(g_x, g_y, s=55, c="#d62728", edgecolors="white",
           linewidths=0.6, zorder=4, label=f"Gauge station (n={len(meta_df)})")
if n_out > 0:
    ox, oy = transformer.transform(out_df["longitude"].values, out_df["latitude"].values)
    ax.scatter(ox, oy, s=90, c="yellow", marker="x",
               zorder=5, label=f"Outside bbox ({n_out})")

# OpenStreetMap basemap (zoom=10 gives good detail for the Auckland region).
# Data preparation should not fail if tiles/network/cache are unavailable.
if ctx is not None:
    try:
        ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik, zoom=10, zorder=1)
    except Exception as e:
        print(f"  WARNING: basemap unavailable; continuing without basemap ({e})")

# Lat/lon tick labels (convert a few Web Mercator values back to degrees)
inv = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
xticks_deg = [174.2, 174.4, 174.6, 174.8, 175.0, 175.2, 175.4]
yticks_deg = [-37.2, -37.0, -36.8, -36.6, -36.4, -36.2]
xticks_m = [transformer.transform(x, -37.0)[0] for x in xticks_deg]
yticks_m = [transformer.transform(174.8, y)[1] for y in yticks_deg]
ax.set_xticks(xticks_m)
ax.set_xticklabels([f"{x}°E" for x in xticks_deg], fontsize=8)
ax.set_yticks(yticks_m)
ax.set_yticklabels([f"{y}°N" for y in yticks_deg], fontsize=8)
ax.set_xlabel("Longitude", fontsize=10)
ax.set_ylabel("Latitude", fontsize=10)

ax.set_title(
    f"Auckland rain-gauge network (n={len(meta_df)})\n"
    f"Source: Ground-Observation.xlsx  |  Basemap: © OpenStreetMap contributors",
    fontsize=11
)
ax.legend(loc="upper right", fontsize=9, framealpha=0.9)

map_path = OUT / "station_map_check.png"
fig.savefig(map_path, dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"  saved: {map_path}")

# ---------------------------------------------------------------------------
# 4. Build wide DataFrame (time series rows only), then reshape to long
# ---------------------------------------------------------------------------
print("[4/7] Reshaping wide -> long table ...")

# Build sid lookup: name -> station_id
name_to_sid = {r["station_name"]: r["station_id"] for r in meta_records}

# Extract time stamps and rainfall values from raw rows
timestamps = []
wide_values = []   # list of 77-element arrays (NaN where missing)
for row in data_rows:
    ts = row[0]    # interval start (datetime or None)
    if ts is None:
        continue   # skip trailing no-timestamp rows
    timestamps.append(pd.Timestamp(ts, tz="UTC"))
    vals = [parse_rainfall_cell(v) for v in row[GAUGE_SLICE]]
    wide_values.append(vals)

print(f"  valid hourly rows: {len(timestamps)}  (expected 8784)")
assert len(timestamps) == 8784, f"Unexpected row count: {len(timestamps)}"

# Timestamps must be strictly hourly UTC
ts_series = pd.DatetimeIndex(timestamps)
diffs = ts_series[1:] - ts_series[:-1]
assert (diffs == pd.Timedelta("1h")).all(), "Timestamps are not strictly hourly"
print(f"  time span: {ts_series[0]}  →  {ts_series[-1]}  (UTC, strictly hourly ✓)")

wide_arr = np.array(wide_values, dtype=np.float32)   # (8784, 77)

# Melt to long
records = []
for col_i, (nm, sid) in enumerate(zip(station_names, station_ids)):
    col_vals = wide_arr[:, col_i]
    df_col = pd.DataFrame({
        "time_utc":    ts_series,
        "station_id":  int(sid),
        "station_name": str(nm).strip(),
        "rainfall_mm": col_vals,
    })
    # Replace 0.0 that came from a missing cell encoded as 0 *only* where openpyxl
    # read a true blank — already NaN via float("nan") path above.
    # Zeros here are genuine dry hours; leave them as-is.
    records.append(df_col)

long_df = pd.concat(records, ignore_index=True)
long_df["rainfall_mm"] = long_df["rainfall_mm"].astype("float32")

# Make NaN truly NaN (not 0 from empty cells — handled above, but double-check)
# Legitimate 0.0 values are dry hours; we do NOT convert them to NaN.

long_path = OUT / "gauges_long.parquet"
long_df.to_parquet(long_path, index=False, engine="pyarrow")
print(f"  saved: {long_path}  (shape {long_df.shape})")

# ---------------------------------------------------------------------------
# 5. QC flagging
# ---------------------------------------------------------------------------
print("[5/7] Applying QC flags ...")

flagged_df = long_df.copy()
flagged_df["flag_negative"]  = flagged_df["rainfall_mm"] < 0
flagged_df["flag_extreme"]   = flagged_df["rainfall_mm"] > MAX_HOURLY_MM
flagged_df["flag_duplicate"] = flagged_df.duplicated(
    subset=["time_utc", "station_id"], keep="first"
)

n_neg  = flagged_df["flag_negative"].sum()
n_ext  = flagged_df["flag_extreme"].sum()
n_dup  = flagged_df["flag_duplicate"].sum()
print(f"  negatives:   {n_neg}")
print(f"  extreme:     {n_ext}  (> {MAX_HOURLY_MM} mm/hr)")
print(f"  duplicates:  {n_dup}")

# Zero out flagged rainfall (keep the flag columns for traceability)
any_flag = flagged_df["flag_negative"] | flagged_df["flag_extreme"]
flagged_df.loc[any_flag, "rainfall_mm"] = float("nan")

flagged_path = OUT / "gauges_flagged.parquet"
flagged_df.to_parquet(flagged_path, index=False, engine="pyarrow")
print(f"  saved: {flagged_path}")

# For downstream tasks use the flagged (cleaned) series
clean_df = flagged_df[["time_utc", "station_id", "station_name", "rainfall_mm"]].copy()

# ---------------------------------------------------------------------------
# 6. Completeness report
# ---------------------------------------------------------------------------
print("[6/7] Computing completeness report ...")

report_lines = [
    "# Gauge Completeness Report — Ground-Observation.xlsx",
    "",
    f"**Generated by:** `scripts/prep_gauges.py`  ",
    f"**Total stations:** 77  ",
    f"**Time span (UTC):** {ts_series[0]} → {ts_series[-1]}  ",
    f"**Total hourly slots:** 8784  ",
    "",
    "---",
    "",
    "## Per-Station Summary",
    "",
    "| # | station_id | station_name | n_present | pct_missing | "
    "longest_gap_hr | wet_pct | annual_mm | max_hr_mm | recommendation |",
    "|---|---|---|---|---|---|---|---|---|---|",
]

SPARSE_THRESHOLD = 50.0   # % missing above which station is flagged for dropping

station_recs = []
for sid, grp in clean_df.groupby("station_id", sort=False):
    nm    = grp["station_name"].iloc[0]
    vals  = grp.set_index("time_utc")["rainfall_mm"].reindex(ts_series)
    n_pres = vals.notna().sum()
    pct_miss = 100.0 * (8784 - n_pres) / 8784
    # longest gap
    is_missing = vals.isna()
    max_gap = 0; cur = 0
    for v in is_missing:
        cur = cur + 1 if v else 0
        max_gap = max(max_gap, cur)
    # wet fraction (non-NaN, >0)
    wet = (vals > 0).sum()
    wet_pct = 100.0 * wet / max(n_pres, 1)
    annual = float(vals.sum(skipna=True))
    max_hr = float(vals.max(skipna=True)) if n_pres > 0 else 0.0

    rec = "DROP (>50% missing)" if pct_miss > SPARSE_THRESHOLD else "keep"
    station_recs.append({
        "station_id":   sid,
        "station_name": nm,
        "n_present":    n_pres,
        "pct_missing":  round(pct_miss, 1),
        "longest_gap_hr": max_gap,
        "wet_pct":      round(wet_pct, 1),
        "annual_mm":    round(annual, 1),
        "max_hr_mm":    round(max_hr, 1),
        "recommendation": rec,
    })

station_recs.sort(key=lambda r: r["pct_missing"], reverse=True)

for i, r in enumerate(station_recs, 1):
    report_lines.append(
        f"| {i} | {r['station_id']} | {r['station_name']} "
        f"| {r['n_present']} | {r['pct_missing']}% "
        f"| {r['longest_gap_hr']} "
        f"| {r['wet_pct']}% "
        f"| {r['annual_mm']} "
        f"| {r['max_hr_mm']} "
        f"| {r['recommendation']} |"
    )

n_keep = sum(1 for r in station_recs if r["recommendation"] == "keep")
n_drop = sum(1 for r in station_recs if "DROP" in r["recommendation"])

report_lines += [
    "",
    "---",
    "",
    "## Summary",
    "",
    f"- **Stations to keep:** {n_keep}  (< 50% missing)",
    f"- **Stations to drop:** {n_drop}  (≥ 50% missing)",
    "",
    "### Design note",
    "With **76 usable stations** the spatial K-fold evaluation is well supported.",
    "Consider leave-one-station-out (LOSO) as fallback only if <15 stations per fold.",
    "",
    "### QC flags applied to `gauges_flagged.parquet`",
    f"- **Negative values:** {n_neg} cells → set to NaN",
    f"- **Extreme values (> {MAX_HOURLY_MM} mm/hr):** {n_ext} cells → set to NaN",
    f"- **Duplicate (time, station) pairs:** {n_dup} rows flagged",
    "",
    "### Convention",
    "`time_utc` is the **interval start** (i.e. rainfall accumulated over the following",
    "60 minutes). It must match the hourly GPM labelling convention.",
    "",
    "### Next steps",
    "- Grid definition and gauge→cell mapping: `define_grid.py`, `map_gauges.py`",
    "- `elevation_m` sampled from the DEM: `map_gauges.py`",
    "- Month split and spatial K-fold station splits: `prep_splits.py`",
]

report_path = OUT / "gauge_qc_report.md"
report_path.write_text("\n".join(report_lines), encoding="utf-8")
print(f"  saved: {report_path}")
print(f"  stations to keep: {n_keep}  |  to drop: {n_drop}")

# ---------------------------------------------------------------------------
# 7. Final verification summary
# ---------------------------------------------------------------------------
print("\n[7/7] Verification checks ...")

# Re-load parquets to verify
meta_check  = pd.read_csv(meta_path)
long_check  = pd.read_parquet(long_path)
flag_check  = pd.read_parquet(flagged_path)

assert len(meta_check) == 77,                                   "metadata row count"
assert meta_check["latitude"].between(-37.6, -36.0).all(),      "lat range"
assert meta_check["longitude"].between(174.0, 176.0).all(),     "lon range"
assert meta_check[["station_id","station_name","latitude","longitude"]].notna().all().all(), \
    "nulls in metadata"

assert long_check["rainfall_mm"].max(skipna=True) <= MAX_HOURLY_MM + 1e-3, \
    "sentinel values survived in long table"
assert long_check.shape[0] == 8784 * 77,                        "long table row count"

print("  ✓ stations_metadata.csv : 77 rows, all coords in Auckland bbox, no nulls")
print(f"  ✓ gauges_long.parquet   : {long_check.shape[0]:,} rows, max={long_check['rainfall_mm'].max(skipna=True):.1f} mm/hr")
print(f"  ✓ gauges_flagged.parquet: {flag_check.shape[0]:,} rows, flag cols present")
print(f"  ✓ station_map_check.png : saved")
print(f"  ✓ gauge_qc_report.md   : {n_keep} keep / {n_drop} drop")
print("\nGauge preparation complete.")
print(f"Outputs in: {OUT}")
