"""
map_gauges.py — gauges to grid cells
====================================
Maps each gauge station lat/lon to its nearest (row, col) cell on the
canonical 100x112 Auckland 2 km grid. Also samples DEM elevation for each
station (the elevation_m field of stations_metadata).

Reads:
  data/processed/grid_coords.npz       — lat/lon 1-D arrays for the Auckland grid
  data/processed/dem_auckland.npz      — elevation cropped to Auckland grid
  data/processed/stations_metadata.csv — 77 gauge lat/lon

Writes:
  data/processed/gauge_cell_map.csv        — station_id, row, col, cell_lat, cell_lon,
                                             dist_km, elevation_m
  data/processed/stations_metadata.csv     — updated with elevation_m column
  data/processed/gauge_cell_map_check.png  — visual verification map
"""

from __future__ import annotations
import os
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyproj import Transformer
from pathlib import Path

ROOT_FOR_CACHE = Path(__file__).resolve().parent.parent
JOBLIB_CACHE = ROOT_FOR_CACHE / "data" / "processed" / "_joblib_cache"
JOBLIB_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("JOBLIB_TEMP_FOLDER", str(JOBLIB_CACHE))

try:
    import contextily as ctx
except Exception as e:
    ctx = None
    print(f"WARNING: contextily unavailable; maps will be drawn without basemaps ({e})")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT     = Path(__file__).resolve().parent.parent
OUT      = ROOT / "data" / "processed"
COORDS   = OUT / "grid_coords.npz"
DEM      = OUT / "dem_auckland.npz"
META_CSV = OUT / "stations_metadata.csv"

# ---------------------------------------------------------------------------
# 1. Load grid and DEM
# ---------------------------------------------------------------------------
print("[1/4] Loading grid coordinates and DEM ...")
grid     = np.load(str(COORDS))
grid_lat = grid["lat"]   # (100,) descending
grid_lon = grid["lon"]   # (112,) ascending
dem      = np.load(str(DEM))
elev2d   = dem["elevation"]   # (100, 112)
print(f"  grid: {len(grid_lat)} rows x {len(grid_lon)} cols")
print(f"  lat: {grid_lat[0]:.4f} (N) -> {grid_lat[-1]:.4f} (S)")
print(f"  lon: {grid_lon[0]:.4f} (W) -> {grid_lon[-1]:.4f} (E)")

# ---------------------------------------------------------------------------
# 2. Map each gauge to nearest grid cell
# ---------------------------------------------------------------------------
print("[2/4] Mapping gauges to grid cells ...")
meta = pd.read_csv(META_CSV)

# For each station, find the row with minimum |lat - station_lat| and
# the col with minimum |lon - station_lon|. This is exact nearest-centre
# on the regular 0.02-deg grid (no great-circle needed at this scale).
rows, cols = [], []
dist_km_list, cell_lat_list, cell_lon_list, elev_list = [], [], [], []

for _, stn in meta.iterrows():
    r = int(np.argmin(np.abs(grid_lat - stn["latitude"])))
    c = int(np.argmin(np.abs(grid_lon - stn["longitude"])))
    rows.append(r)
    cols.append(c)
    cell_lat_list.append(float(grid_lat[r]))
    cell_lon_list.append(float(grid_lon[c]))

    # Haversine distance (station → cell centre), in km
    dlat = np.radians(grid_lat[r] - stn["latitude"])
    dlon = np.radians(grid_lon[c] - stn["longitude"])
    a = np.sin(dlat/2)**2 + np.cos(np.radians(stn["latitude"])) * \
        np.cos(np.radians(grid_lat[r])) * np.sin(dlon/2)**2
    dist_km_list.append(round(2 * 6371 * np.arcsin(np.sqrt(a)), 3))

    # DEM elevation at that cell
    elev_list.append(round(float(elev2d[r, c]), 1))

cell_map = meta[["station_id", "station_name", "latitude", "longitude"]].copy()
cell_map["row"]        = rows
cell_map["col"]        = cols
cell_map["cell_lat"]   = cell_lat_list
cell_map["cell_lon"]   = cell_lon_list
cell_map["dist_km"]    = dist_km_list
cell_map["elevation_m"] = elev_list

# --- sanity checks ---
oob = cell_map[(cell_map["row"] < 0) | (cell_map["row"] >= 100) |
               (cell_map["col"] < 0) | (cell_map["col"] >= 112)]
if len(oob):
    print(f"  WARNING: {len(oob)} station(s) map outside the Auckland grid:")
    for _, r in oob.iterrows():
        print(f"    {r['station_name']}  row={r['row']}  col={r['col']}")

# Check for duplicate (row, col) assignments — multiple gauges in the same cell
dup_cells = cell_map.groupby(["row", "col"]).size()
dup_cells = dup_cells[dup_cells > 1]
if len(dup_cells):
    print(f"  NOTE: {len(dup_cells)} grid cell(s) contain >1 gauge station:")
    for (r, c), n in dup_cells.items():
        stns = cell_map[(cell_map["row"] == r) & (cell_map["col"] == c)]["station_name"].tolist()
        print(f"    cell ({r},{c}): {stns}")
else:
    print(f"  All {len(cell_map)} stations map to unique cells.")

print(f"  Max station-to-cell-centre distance: {cell_map['dist_km'].max():.3f} km")
print(f"  Mean distance: {cell_map['dist_km'].mean():.3f} km")

map_path = OUT / "gauge_cell_map.csv"
cell_map.to_csv(map_path, index=False)
print(f"  saved: {map_path}")

# ---------------------------------------------------------------------------
# 3. Back-fill elevation_m into stations_metadata.csv
# ---------------------------------------------------------------------------
print("[3/4] Updating stations_metadata.csv with elevation_m ...")
meta_updated = meta.copy()
elev_series  = cell_map.set_index("station_id")["elevation_m"]
meta_updated["elevation_m"] = meta_updated["station_id"].map(elev_series).round(1)
meta_updated.to_csv(META_CSV, index=False)
print(f"  elevation_m range: {meta_updated['elevation_m'].min():.0f} – "
      f"{meta_updated['elevation_m'].max():.0f} m")
print(f"  saved: {META_CSV}")

# ---------------------------------------------------------------------------
# 4. Verification map
# ---------------------------------------------------------------------------
print("[4/4] Generating gauge-cell mapping verification map ...")
tf = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)

# Station coords in Web Mercator
sx, sy = tf.transform(meta["longitude"].values, meta["latitude"].values)
# Mapped cell-centre coords in Web Mercator
cx, cy = tf.transform(cell_map["cell_lon"].values, cell_map["cell_lat"].values)

# Grid boundary for context
lon_w, lat_s = float(grid_lon[0]), float(grid_lat[-1])
lon_e, lat_n = float(grid_lon[-1]), float(grid_lat[0])
west,  south = tf.transform(lon_w, lat_s)
east,  north = tf.transform(lon_e, lat_n)

fig, ax = plt.subplots(figsize=(10, 12))
PAD = 30_000
ax.set_xlim(west - PAD, east + PAD)
ax.set_ylim(south - PAD, north + PAD)
if ctx is not None:
    try:
        ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik, zoom=9, zorder=1)
    except Exception as e:
        print(f"  WARNING: basemap unavailable; continuing without basemap ({e})")

# Grid boundary
bx = [west, east, east, west, west]
by = [south, south, north, north, south]
ax.plot(bx, by, color="#1f77b4", linestyle="--", linewidth=1.8, zorder=3,
        label="Auckland 2 km grid (100x112)")

# Lines from station -> cell centre (snap arrows)
for i in range(len(meta)):
    ax.plot([sx[i], cx[i]], [sy[i], cy[i]], color="gray", linewidth=0.6, zorder=3)

# Cell centres (mapped)
ax.scatter(cx, cy, s=45, c="#ff7f0e", marker="s", edgecolors="white",
           linewidths=0.4, zorder=5, label="Mapped grid cell centre")

# Actual station locations
ax.scatter(sx, sy, s=25, c="#d62728", edgecolors="white",
           linewidths=0.4, zorder=6, label=f"Gauge station (n={len(meta)})")

# Lat/lon ticks
xticks_deg = [173.8, 174.2, 174.6, 175.0, 175.4, 175.8]
yticks_deg = [-37.8, -37.4, -37.0, -36.6, -36.2, -35.8]
ax.set_xticks([tf.transform(x, -37.0)[0] for x in xticks_deg])
ax.set_xticklabels([f"{x}°E" for x in xticks_deg], fontsize=8)
ax.set_yticks([tf.transform(174.8, y)[1] for y in yticks_deg])
ax.set_yticklabels([f"{y}°N" for y in yticks_deg], fontsize=8)
ax.set_xlabel("Longitude", fontsize=10)
ax.set_ylabel("Latitude", fontsize=10)
ax.set_title(
    "SSL-RainNet-G  —  Gauge → Grid Cell Mapping\n"
    "Orange squares = nearest 2 km cell centre  |  Red dots = gauge station  |"
    "  Lines = snap offset",
    fontsize=10
)
ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

fig_path = OUT / "gauge_cell_map_check.png"
fig.savefig(fig_path, dpi=180, bbox_inches="tight")
plt.close(fig)
print(f"  saved: {fig_path}")

# ---------------------------------------------------------------------------
# 5. Summary table (top-10 largest offsets)
# ---------------------------------------------------------------------------
print("\n--- Gauge-to-Cell Mapping Summary ---")
print(f"  Stations mapped  : {len(cell_map)}")
print(f"  Unique cells used: {cell_map[['row','col']].drop_duplicates().shape[0]}")
print(f"  Cells with >1 stn: {len(dup_cells)}")
print(f"  Max snap dist    : {cell_map['dist_km'].max():.3f} km")
print(f"  Mean snap dist   : {cell_map['dist_km'].mean():.3f} km")
print("\nTop-10 largest station-to-cell-centre offsets:")
top10 = cell_map.nlargest(10, "dist_km")[
    ["station_name", "row", "col", "dist_km", "elevation_m"]]
for _, r in top10.iterrows():
    print(f"  [{r['row']:3d},{r['col']:3d}]  {r['dist_km']:.3f} km  "
          f"elev={r['elevation_m']:.0f} m  {r['station_name']}")

print("\nGauge mapping complete.")
print("  gauge_cell_map.csv        : station -> (row, col) on the 100x112 Auckland grid")
print("  stations_metadata.csv     : updated with DEM-sampled elevation_m")
print("  gauge_cell_map_check.png  : visual snap-offset verification map")
