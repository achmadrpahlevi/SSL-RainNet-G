"""
define_grid.py — the canonical Auckland 2 km grid
=================================================
Locks the canonical Auckland 2 km grid, generates grid-centre
coordinate arrays, crops the DEM, and validates the gauge-to-grid
alignment visually.

Reads:
  data/processed/grid_2km.json          — locked crop parameters
  data/processed/stations_metadata.csv  — gauge lat/lon
  Dataset/DEM_NZ_2km.npz

Writes:
  data/processed/grid_coords.npz        — lat/lon arrays for the crop
  data/processed/dem_auckland.npz       — DEM cropped to Auckland grid
  data/processed/grid_overview.png      — verification map
"""

from __future__ import annotations
import io, sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import contextily as ctx
from pyproj import Transformer
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT     = Path(__file__).resolve().parent.parent
OUT      = ROOT / "data" / "processed"
DEM_NZ   = ROOT / "Dataset" / "DEM_NZ_2km.npz"
GRID_CFG = OUT / "grid_2km.json"
META_CSV = OUT / "stations_metadata.csv"

# ---------------------------------------------------------------------------
# 1. Load grid config
# ---------------------------------------------------------------------------
print("[1/4] Loading grid config ...")
cfg = json.loads(GRID_CFG.read_text())
r0  = cfg["nz_grid_slice"]["row_start"]
r1  = cfg["nz_grid_slice"]["row_end"]
c0  = cfg["nz_grid_slice"]["col_start"]
c1  = cfg["nz_grid_slice"]["col_end"]
NROWS = cfg["shape"]["nrows"]
NCOLS = cfg["shape"]["ncols"]
print(f"  NZ grid slice: rows {r0}:{r1+1}  cols {c0}:{c1+1}")
print(f"  Auckland grid shape: {NROWS} rows x {NCOLS} cols")

# ---------------------------------------------------------------------------
# 2. Grid-centre coordinate arrays
# ---------------------------------------------------------------------------
print("[2/4] Generating grid-centre coordinates ...")
dem_nz  = np.load(str(DEM_NZ))
nz_lats = dem_nz["lat"]    # descending
nz_lons = dem_nz["lon"]    # ascending

grid_lats = nz_lats[r0:r1+1].copy()   # shape (100,) descending
grid_lons = nz_lons[c0:c1+1].copy()   # shape (112,) ascending

assert len(grid_lats) == NROWS, f"lat mismatch: {len(grid_lats)} != {NROWS}"
assert len(grid_lons) == NCOLS, f"lon mismatch: {len(grid_lons)} != {NCOLS}"

# 2-D meshgrid for convenience (same shape as any cropped array)
lon2d, lat2d = np.meshgrid(grid_lons, grid_lats)   # both (100, 112)

coords_path = OUT / "grid_coords.npz"
np.savez(coords_path,
         lat=grid_lats, lon=grid_lons,
         lat2d=lat2d,   lon2d=lon2d)
print(f"  lat: {grid_lats[0]:.4f} (N) -> {grid_lats[-1]:.4f} (S)  [{NROWS} cells]")
print(f"  lon: {grid_lons[0]:.4f} (W) -> {grid_lons[-1]:.4f} (E)  [{NCOLS} cells]")
print(f"  saved: {coords_path}")

# ---------------------------------------------------------------------------
# 3. Crop DEM to Auckland grid
# ---------------------------------------------------------------------------
print("[3/4] Cropping DEM to Auckland grid ...")
elev  = dem_nz["elevation"][r0:r1+1, c0:c1+1].copy()
slope = dem_nz["slope"    ][r0:r1+1, c0:c1+1].copy()
asp   = dem_nz["aspect"   ][r0:r1+1, c0:c1+1].copy()

assert elev.shape == (NROWS, NCOLS)
print(f"  elevation: min={np.nanmin(elev):.0f} m  max={np.nanmax(elev):.0f} m  shape={elev.shape}")

dem_path = OUT / "dem_auckland.npz"
np.savez(dem_path, elevation=elev, slope=slope, aspect=asp,
         lat=grid_lats, lon=grid_lons)
print(f"  saved: {dem_path}")

# ---------------------------------------------------------------------------
# 4. Verification map — single panel, wider context, two bounding boxes
# ---------------------------------------------------------------------------
print("[4/4] Generating grid overview map ...")

meta = pd.read_csv(META_CSV)
tf   = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)

# Gauge coords in Web Mercator
gx, gy = tf.transform(meta["longitude"].values, meta["latitude"].values)

# 50 km buffer grid boundary
lon_w, lat_s = float(grid_lons[0]),  float(grid_lats[-1])
lon_e, lat_n = float(grid_lons[-1]), float(grid_lats[0])
west,  south = tf.transform(lon_w, lat_s)
east,  north = tf.transform(lon_e, lat_n)

# Tight gauge network boundary
gn_w, gn_s = tf.transform(cfg["gauge_extent"]["lon_min"], cfg["gauge_extent"]["lat_min"])
gn_e, gn_n = tf.transform(cfg["gauge_extent"]["lon_max"], cfg["gauge_extent"]["lat_max"])

# Map viewport: 80 km extra beyond the 50 km buffer on all sides
PAD = 80_000   # metres in Web Mercator
fig, ax = plt.subplots(figsize=(10, 12))
ax.set_xlim(west - PAD, east + PAD)
ax.set_ylim(south - PAD, north + PAD)

# OSM basemap
ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik, zoom=8, zorder=1)

# Box 1 — 50 km buffer grid boundary (blue)
bx = [west,  east,  east,  west,  west ]
by = [south, south, north, north, south]
ax.plot(bx, by, color="#1f77b4", linestyle="--", linewidth=2.0, zorder=4,
        label=f"50 km buffer grid  ({NROWS}×{NCOLS} cells, {NROWS*0.02*111:.0f}×{NCOLS*0.02*89:.0f} km)")

# Box 2 — tight gauge network extent (red)
rx = [gn_w, gn_e, gn_e, gn_w, gn_w]
ry = [gn_s, gn_s, gn_n, gn_n, gn_s]
ax.plot(rx, ry, color="#d62728", linestyle="--", linewidth=1.8, zorder=4,
        label="Tight gauge network extent")

# Gauges
ax.scatter(gx, gy, s=30, c="#d62728", edgecolors="white",
           linewidths=0.5, zorder=5, label=f"Gauge station (n={len(meta)})")

# Lat/lon tick labels
xticks_deg = [173.6, 174.0, 174.4, 174.8, 175.2, 175.6, 176.0]
yticks_deg = [-38.0, -37.6, -37.2, -36.8, -36.4, -36.0, -35.6]
ax.set_xticks([tf.transform(x, -37.0)[0] for x in xticks_deg])
ax.set_xticklabels([f"{x}°E" for x in xticks_deg], fontsize=8)
ax.set_yticks([tf.transform(174.8, y)[1] for y in yticks_deg])
ax.set_yticklabels([f"{y}°N" for y in yticks_deg], fontsize=8)
ax.set_xlabel("Longitude", fontsize=10)
ax.set_ylabel("Latitude", fontsize=10)
ax.set_title(
    f"SSL-RainNet-G  —  Canonical Auckland 2 km Grid\n"
    f"50 km buffer around gauge network  |  "
    f"Basemap: © OpenStreetMap contributors",
    fontsize=11
)
ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

fig_path = OUT / "grid_overview.png"
fig.savefig(fig_path, dpi=180, bbox_inches="tight")
plt.close(fig)
print(f"  saved: {fig_path}")

print("\nGrid definition complete.")
print(f"  grid_coords.npz  : lat/lon 1-D and 2-D arrays for the {NROWS}x{NCOLS} Auckland grid")
print(f"  dem_auckland.npz : elevation/slope/aspect cropped to Auckland grid")
print(f"  grid_overview.png: grid boundary + gauge locations")
