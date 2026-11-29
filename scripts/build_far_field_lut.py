"""
build_far_field_lut.py — gauge-calibrated far-field lookup table for one fold.

Takes every eligible gauge-hour of the fold's training months (gauge available and
not a holdout station of the fold) and tabulates the gauge rain by the IMERG rate
and the coldest valid Himawari B13 brightness temperature at the gauge's cell.
Himawari pixels are read one month at a time, B13 only. Every training hour counts
once (no sampler weights).

Usage:
  python scripts/build_far_field_lut.py --fold 0 [--drive-root "G:/My Drive/SSL-RainNet-G"]
                                        [--out PATH] [--min-count 30] [--gpm-scale 0.5]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Tuple

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_DRIVE_CODE = Path(os.environ.get("SSL_RAINNET_CODE", "G:/My Drive/SSL-RainNet-G/Code"))
if _DRIVE_CODE.is_dir() and str(_DRIVE_CODE) not in sys.path:
    sys.path.append(str(_DRIVE_CODE))      # ssl_rainnet_lib, needed by model_g via train_g

from dataset_g import GConfig, RainNetGDataset, build_gauge_index, load_norm_stats  # noqa: E402
from far_field import B13_BAND, MIN_CELL_COUNT, FarFieldLUT, build_lut, save_lut  # noqa: E402
from train_g import GColabConfig  # noqa: E402

IMERG_LABELS = ["0-0.1", "0.1-0.3", "0.3-1", "1-3", "3-10", ">=10"]
BT_LABELS = ["<225 K", "225-240", "240-255", "255-270", ">=270 K"]


def _gconfig(root: Path, cfg: GColabConfig) -> GConfig:
    train = tuple(sorted(cfg.TRAIN_MONTHS))
    return GConfig(DATASET_DIR=str(root / "Dataset"), PROCESSED_DIR=str(root / "processed"),
                   YEAR=cfg.YEAR, TRAIN_MONTHS=train,
                   HOLDOUT_MONTHS=tuple(sorted(set(range(1, 13)) - set(train))))


def _load_month_index(root: Path, year: int, month: int, gpm_scale: float = 0.5) -> dict:
    """What RainNetGDataset needs for its sample index, plus raw GPM; no Himawari pixels.
    The hourly GPM mask follows load_month_eager."""
    with np.load(root / "Dataset" / f"GPM_{year}_{month:02d}_auckland.npz") as g:
        x_gpm, time_gpm = np.array(g["X"], dtype=np.float16), np.array(g["time"])
        raw = np.array(g["mask"], dtype=np.uint8)
    if gpm_scale != 1.0:
        x_gpm[..., 0] *= np.float16(gpm_scale)       # same rule as dataset_g.load_month_eager
    with np.load(root / "Dataset" / f"Himawari_{year}_{month:02d}_auckland.npz") as h:
        time_him, mask_him = np.array(h["time"]), np.array(h["mask"], dtype=np.uint8)
    n = len(time_gpm)
    hourly = raw[0::2].astype(bool) & raw[1::2].astype(bool) if len(raw) == 2 * n else raw[:n].astype(bool)
    return {"X_gpm": x_gpm, "time_gpm": time_gpm, "mask_gpm_hourly": hourly,
            "time_him": time_him, "mask_him": mask_him}


def collect_gauge_hours(root: Path, fold: int,
                        cfg: GColabConfig,
                        gpm_scale: float = 0.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(obs_mm, imerg_mm, b13_k) at the fold's eligible gauges, one row per gauge-hour."""
    gcfg = _gconfig(root, cfg)
    gidx = build_gauge_index(str(root / "processed/gauges_long.parquet"),
                             str(root / "processed/gauge_cell_map.csv"), gcfg)
    stats = load_norm_stats(str(root / "checkpoints/norm_stats.json"))   # gauge statistics only
    with open(root / "processed/station_folds.json") as f:
        folds = {int(k): int(v) for k, v in json.load(f)["fold_assignment"].items()}
    months = {m: _load_month_index(root, cfg.YEAR, m, gpm_scale) for m in cfg.TRAIN_MONTHS}
    ds = RainNetGDataset(months, gidx, dem=None, stats=stats, fold=fold,
                         fold_assignment=folds, cfg=gcfg, mode="train")
    rows, cols = gidx["positions"][:, 0].astype(int), gidx["positions"][:, 1].astype(int)
    obs, imerg, bt = [], [], []
    for month in cfg.TRAIN_MONTHS:
        with np.load(root / "Dataset" / f"Himawari_{cfg.YEAR}_{month:02d}_auckland.npz") as h:
            b13 = np.array(h["X"][..., B13_BAND], dtype=np.float16)
        for m, gi, him_idxs, him_valid, g_row in ds.samples:
            if m != month:
                continue
            elig = gidx["gauge_avail"][g_row] & ~ds.gauge_holdout
            if not elig.any():
                continue
            frames = [i for i, ok in zip(him_idxs, him_valid) if ok]
            r, c = rows[elig], cols[elig]
            obs.append(np.clip(gidx["gauge_vals"][g_row][elig], 0.0, None))
            g = np.asarray(months[m]["X_gpm"][gi, r, c, 0], dtype=np.float32)
            imerg.append(np.clip(np.nan_to_num(g, nan=0.0), 0.0, None))
            bt.append(b13[frames][:, r, c].astype(np.float32).min(axis=0))
        del b13
        print(f"[lut] month {month:02d} done", flush=True)
    return np.concatenate(obs), np.concatenate(imerg), np.concatenate(bt)


def build_far_field_lut(root: Path, fold: int, out: Path,
                        min_count: int = MIN_CELL_COUNT, gpm_scale: float = 0.5) -> FarFieldLUT:
    """Build fold `fold`'s table from the Drive data under `root` and save it to `out`.
    `gpm_scale` must match the run's GPM_SCALE (recorded in meta)."""
    cfg = GColabConfig()
    obs, imerg, bt = collect_gauge_hours(Path(root), fold, cfg, gpm_scale)
    lut = build_lut(obs, imerg, bt, min_count=min_count, meta={
        "fold": fold, "train_months": list(cfg.TRAIN_MONTHS), "year": cfg.YEAR,
        "gpm_scale": float(gpm_scale),
        "source": "build_far_field_lut.py", "created": dt.date.today().isoformat(),
    })
    save_lut(lut, out)
    return lut


def print_lut(lut: FarFieldLUT) -> None:
    print(f"far-field table, fold {lut.meta.get('fold')}, {lut.meta.get('n_gauge_hours')} gauge-hours")
    print("mean gauge rain mm/h (wet share); * = IMERG-row fallback")
    print(f"{'IMERG mm':>9} | " + " ".join(f"{b:>15}" for b in BT_LABELS))
    for i, label in enumerate(IMERG_LABELS):
        cells = [f"{lut.mean_mm[i, b]:6.3f} ({lut.wet_share[i, b]:4.0%}){'*' if lut.fallback[i, b] else ' '}"
                 for b in range(len(BT_LABELS))]
        print(f"{label:>9} | " + " ".join(f"{c:>15}" for c in cells))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build the far-field lookup table for one fold.")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--drive-root", default="G:/My Drive/SSL-RainNet-G")
    ap.add_argument("--out", default=None,
                    help="default: {drive-root}/checkpoints/far_field_lut_fold{fold}.json")
    ap.add_argument("--min-count", type=int, default=MIN_CELL_COUNT)
    ap.add_argument("--gpm-scale", type=float, default=0.5)
    a = ap.parse_args(argv)
    root = Path(a.drive_root)
    out = Path(a.out) if a.out else root / "checkpoints" / f"far_field_lut_fold{a.fold}.json"
    lut = build_far_field_lut(root, a.fold, out, a.min_count, a.gpm_scale)
    print_lut(lut)
    print(f"[lut] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
