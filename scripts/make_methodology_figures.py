"""
Generate methodology figures for the SSL-RainNet-G write-up.

This script is intentionally read-only with respect to the processed data:
it reads existing metadata/grid mapping files and writes clean figure PNGs to
Result/paper. Use the pipeline scripts only if the required inputs are
missing:

  python scripts/prep_gauges.py
  python scripts/define_grid.py
  python scripts/map_gauges.py

Then run:

  python scripts/make_methodology_figures.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LATITUDE_FORMATTER, LONGITUDE_FORMATTER


ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "Result" / "paper"
OUT.mkdir(parents=True, exist_ok=True)

STATIONS = PROCESSED / "stations_metadata.csv"
GRID_COORDS = PROCESSED / "grid_coords.npz"
GAUGE_CELL_MAP = PROCESSED / "gauge_cell_map.csv"
GENERATE_APPENDIX_MAPS = False

os.environ.setdefault("JOBLIB_TEMP_FOLDER", str(PROCESSED / "_joblib_cache"))
(PROCESSED / "_joblib_cache").mkdir(parents=True, exist_ok=True)

PLATE = ccrs.PlateCarree()


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run the relevant preparation script first."
        )


def add_geo_context(ax, extent, grid_step: float = 0.4, labels: bool = True) -> None:
    """Draw an offline map context using cached Natural Earth coastlines."""
    ax.set_extent(extent, crs=PLATE)
    ax.set_facecolor("#dceefa")

    land = cfeature.NaturalEarthFeature(
        "physical", "land", "10m", facecolor="#f2efe4", edgecolor="none"
    )
    coast = cfeature.NaturalEarthFeature(
        "physical", "coastline", "10m", facecolor="none", edgecolor="#6b6b6b"
    )
    ax.add_feature(land, zorder=0)
    ax.add_feature(coast, linewidth=0.7, zorder=1)

    if not labels:
        ax.set_xticks([])
        ax.set_yticks([])
        return

    lon_min, lon_max, lat_min, lat_max = extent
    x0 = np.ceil(lon_min / grid_step) * grid_step
    x1 = np.floor(lon_max / grid_step) * grid_step
    y0 = np.ceil(lat_min / grid_step) * grid_step
    y1 = np.floor(lat_max / grid_step) * grid_step
    ax.set_xticks(np.arange(x0, x1 + 0.001, grid_step), crs=PLATE)
    ax.set_yticks(np.arange(y0, y1 + 0.001, grid_step), crs=PLATE)
    ax.xaxis.set_major_formatter(LONGITUDE_FORMATTER)
    ax.yaxis.set_major_formatter(LATITUDE_FORMATTER)
    ax.tick_params(labelsize=8)
    ax.gridlines(
        crs=PLATE,
        linewidth=0.35,
        color="#8a8a8a",
        alpha=0.45,
        linestyle="--",
        draw_labels=False,
    )
    ax.set_xlabel("Longitude", fontsize=10)
    ax.set_ylabel("Latitude", fontsize=10)


def add_nz_locator_inset(fig, highlight_extent) -> None:
    """Add a New Zealand locator inset with the Auckland study area boxed."""
    inset = fig.add_axes([0.64, 0.15, 0.22, 0.22], projection=PLATE)
    add_geo_context(
        inset,
        extent=[165.0, 179.8, -48.0, -33.5],
        grid_step=5.0,
        labels=False,
    )
    lon_min, lon_max, lat_min, lat_max = highlight_extent
    rect = mpatches.Rectangle(
        (lon_min, lat_min),
        lon_max - lon_min,
        lat_max - lat_min,
        transform=PLATE,
        fill=False,
        edgecolor="#c9342f",
        linewidth=1.6,
        zorder=5,
    )
    inset.add_patch(rect)
    inset.text(
        (lon_min + lon_max) / 2,
        lat_max + 0.95,
        "Auckland",
        transform=PLATE,
        fontsize=7,
        color="#303030",
        ha="center",
        va="bottom",
        zorder=6,
    )
    inset.set_title("Location in New Zealand", fontsize=8, pad=2)


def save(fig, filename: str) -> None:
    path = OUT / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {path}")


def plot_station_network(meta: pd.DataFrame) -> None:
    """Study area and rain-gauge station distribution."""
    main_extent = [173.65, 176.05, -38.05, -35.65]
    gauge_extent = [
        float(meta["longitude"].min()),
        float(meta["longitude"].max()),
        float(meta["latitude"].min()),
        float(meta["latitude"].max()),
    ]

    # The 76 gauges used in the study are those assigned to a spatial fold; the rest
    # failed quality control (gauge_qc_report.md) and are drawn as a separate marker.
    with open(PROCESSED / "station_folds.json") as fh:
        used_ids = {int(k) for k in json.load(fh)["fold_assignment"]}
    used = meta[meta["station_id"].isin(used_ids)]
    dropped = meta[~meta["station_id"].isin(used_ids)]

    fig = plt.figure(figsize=(8.0, 9.5))
    ax = fig.add_subplot(1, 1, 1, projection=PLATE)
    add_geo_context(ax, main_extent, grid_step=0.4)
    ax.scatter(
        used["longitude"],
        used["latitude"],
        s=42,
        c="#c9342f",
        edgecolors="white",
        linewidths=0.6,
        zorder=4,
        label=f"Rain gauge used in this study (n={len(used)})",
        transform=PLATE,
    )
    if len(dropped):
        ax.scatter(
            dropped["longitude"],
            dropped["latitude"],
            s=70,
            marker="X",
            c="#4d4d4d",
            edgecolors="white",
            linewidths=0.6,
            zorder=5,
            label=f"Excluded by quality control (n={len(dropped)})",
            transform=PLATE,
        )
    rect = mpatches.Rectangle(
        (gauge_extent[0], gauge_extent[2]),
        gauge_extent[1] - gauge_extent[0],
        gauge_extent[3] - gauge_extent[2],
        transform=PLATE,
        fill=False,
        edgecolor="#c9342f",
        linestyle=":",
        linewidth=1.7,
        zorder=3,
        label="Gauge network extent",
    )
    ax.add_patch(rect)
    ax.text(
        175.02,
        -36.86,
        "Auckland",
        transform=PLATE,
        fontsize=9,
        color="#303030",
        ha="left",
        va="center",
        zorder=5,
        path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
    )
    ax.set_title("Auckland study domain and rain-gauge network", fontsize=12)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.92)
    add_nz_locator_inset(fig, highlight_extent=main_extent)
    save(fig, "fig02_study_area_gauge_network.png")


def plot_grid_overview(meta: pd.DataFrame, grid: np.lib.npyio.NpzFile) -> None:
    """Canonical 2 km grid extent relative to gauge locations."""
    grid_lat = grid["lat"]
    grid_lon = grid["lon"]
    grid_extent = [
        float(grid_lon[0]),
        float(grid_lon[-1]),
        float(grid_lat[-1]),
        float(grid_lat[0]),
    ]
    gauge_extent = [
        float(meta["longitude"].min()),
        float(meta["longitude"].max()),
        float(meta["latitude"].min()),
        float(meta["latitude"].max()),
    ]

    fig = plt.figure(figsize=(8.0, 9.5))
    ax = fig.add_subplot(1, 1, 1, projection=PLATE)
    add_geo_context(ax, [173.3, 176.3, -38.25, -35.4], grid_step=0.4)

    ax.plot(
        [grid_extent[0], grid_extent[1], grid_extent[1], grid_extent[0], grid_extent[0]],
        [grid_extent[2], grid_extent[2], grid_extent[3], grid_extent[3], grid_extent[2]],
        color="#1f5fbf",
        linestyle="--",
        linewidth=2.0,
        zorder=3,
        label=f"2 km grid ({len(grid_lat)} x {len(grid_lon)})",
        transform=PLATE,
    )
    ax.plot(
        [
            gauge_extent[0],
            gauge_extent[1],
            gauge_extent[1],
            gauge_extent[0],
            gauge_extent[0],
        ],
        [
            gauge_extent[2],
            gauge_extent[2],
            gauge_extent[3],
            gauge_extent[3],
            gauge_extent[2],
        ],
        color="#c9342f",
        linestyle=":",
        linewidth=2.0,
        zorder=4,
        label="Gauge network extent",
        transform=PLATE,
    )
    ax.scatter(
        meta["longitude"],
        meta["latitude"],
        s=28,
        c="#c9342f",
        edgecolors="white",
        linewidths=0.5,
        zorder=5,
        transform=PLATE,
    )
    ax.set_title("Canonical Auckland 2 km analysis grid", fontsize=12)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    save(fig, "appendix_auckland_2km_grid_overview.png")


def plot_gauge_cell_mapping(cell_map: pd.DataFrame, grid: np.lib.npyio.NpzFile) -> None:
    """Nearest-grid-cell assignment used to anchor gauge observations."""
    grid_lat = grid["lat"]
    grid_lon = grid["lon"]
    grid_extent = [
        float(grid_lon[0]),
        float(grid_lon[-1]),
        float(grid_lat[-1]),
        float(grid_lat[0]),
    ]

    fig = plt.figure(figsize=(8.0, 9.5))
    ax = fig.add_subplot(1, 1, 1, projection=PLATE)
    add_geo_context(ax, [173.45, 176.05, -38.05, -35.65], grid_step=0.4)

    ax.plot(
        [grid_extent[0], grid_extent[1], grid_extent[1], grid_extent[0], grid_extent[0]],
        [grid_extent[2], grid_extent[2], grid_extent[3], grid_extent[3], grid_extent[2]],
        color="#1f5fbf",
        linestyle="--",
        linewidth=1.8,
        zorder=3,
        label="2 km grid boundary",
        transform=PLATE,
    )
    for i in range(len(cell_map)):
        ax.plot(
            [cell_map["longitude"].iloc[i], cell_map["cell_lon"].iloc[i]],
            [cell_map["latitude"].iloc[i], cell_map["cell_lat"].iloc[i]],
            color="#5f6368",
            linewidth=0.55,
            zorder=4,
            transform=PLATE,
        )

    ax.scatter(
        cell_map["cell_lon"],
        cell_map["cell_lat"],
        s=42,
        c="#e88923",
        marker="s",
        edgecolors="white",
        linewidths=0.45,
        zorder=5,
        label="Nearest grid-cell centre",
        transform=PLATE,
    )
    ax.scatter(
        cell_map["longitude"],
        cell_map["latitude"],
        s=24,
        c="#c9342f",
        edgecolors="white",
        linewidths=0.45,
        zorder=6,
        label="Rain gauge",
        transform=PLATE,
    )
    ax.set_title("Gauge-to-grid-cell mapping", fontsize=12)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    save(fig, "appendix_gauge_to_grid_cell_mapping.png")


def main() -> None:
    global OUT
    import argparse
    ap = argparse.ArgumentParser(description="Methodology figures.")
    ap.add_argument("--out", help="write the figures here instead of Result/paper")
    a = ap.parse_args()
    if a.out:
        OUT = Path(a.out)
        OUT.mkdir(parents=True, exist_ok=True)
    require(STATIONS)
    meta = pd.read_csv(STATIONS)

    plot_station_network(meta)
    if GENERATE_APPENDIX_MAPS:
        require(GRID_COORDS)
        require(GAUGE_CELL_MAP)
        grid = np.load(GRID_COORDS)
        cell_map = pd.read_csv(GAUGE_CELL_MAP)
        plot_grid_overview(meta, grid)
        plot_gauge_cell_mapping(cell_map, grid)


if __name__ == "__main__":
    main()
