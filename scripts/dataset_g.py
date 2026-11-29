"""
dataset_g.py — SSL-RainNet-G: PyTorch Dataset and data pipeline for the 100×112 Auckland 2 km domain.

Per-sample output contract:
  x_him        : (6, 6, 100, 112) float32  — 6×10-min Himawari frames × 6 bands, z-scored
  mask_him     : (6,)             bool      — which frames are valid (mask==1 in npz)
  x_gpm        : (1, 100, 112)   float32  — GPM precipitation, log1p + z-score
  gpm_qi       : (1, 100, 112)   float32  — GPM quality index, raw
  x_dem        : (4, 100, 112)   float32  — [elev, slope, sin(asp), cos(asp)] z-scored
  gauge_pos    : (76, 2)         int16    — (row, col) per station; static
  gauge_latlon : (76, 2)         float32  — (lat, lon) per station; static
  gauge_val    : (76,)           float32  — log1p-normalised rainfall; 0 where unavailable
  gauge_avail  : (76,)           bool     — station reported a finite value this hour
  gauge_holdout: (76,)           bool     — fold-k members; True in ALL modes (K-model isolation)
  time         : ()              int64    — UTC hour ordinal (np.datetime64[h])
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

# torch is imported lazily inside Dataset / build_dataloader so that
# prep_splits.py (which only needs GConfig, build_gauge_index, load_month_eager)
# can run without PyTorch installed.
try:
    import torch
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class GConfig:
    DATASET_DIR:        str = "Dataset"
    PROCESSED_DIR:      str = "data/processed"
    NORM_STATS_PATH:    str = "data/processed/norm_stats_local.json"
    STATION_FOLDS_PATH: str = "data/processed/station_folds.json"
    SPLIT_CONFIG_PATH:  str = "data/processed/split_config.json"

    YEAR: int = 2025

    # Hourly IMERG = mean of the two half-hourly mm/h rates. The stored hourly files
    # hold their SUM, so the precipitation channel (channel 0 only) is scaled by 0.5.
    GPM_SCALE: float = 0.5

    GRID_H: int = 100
    GRID_W: int = 112

    T_HIM:        int = 6   # 6 raw 10-min frames per GPM hour
    CHANNELS_HIM: int = 6   # B01/B05/B08/B11/B13/B14
    CHANNELS_DEM: int = 4   # elev, slope, sin(asp), cos(asp)

    DROP_STATION_IDS: Tuple[int, ...] = (648826,)  # Mission Bay, 80.5% missing

    TRAIN_MONTHS:         Tuple[int, ...] = (2, 3, 5, 6, 8, 9, 11, 12)
    HOLDOUT_MONTHS:       Tuple[int, ...] = (1, 4, 7, 10)  # one per NZ season
    VAL_HOLDOUT_DAYS_END: int             = 10             # days 1-10 → val; days 11-end → test

    K_FOLDS: int = 5
    SEED:    int = 42

    BATCH:       int  = 8
    NUM_WORKERS: int  = 0
    PIN_MEMORY:  bool = False

    HEAVY_RAIN_THR_MM: float = 5.0
    WET_WEIGHT:        float = 2.0
    HEAVY_WEIGHT:      float = 5.0
    DRY_WEIGHT:        float = 1.0


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------
def load_norm_stats(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return {
        "him_mean": np.array(d["him_mean"], dtype=np.float32),
        "him_std":  np.array(d["him_std"],  dtype=np.float32),
        "gpm_mean": np.array([d["gpm_mean"]], dtype=np.float32),
        "gpm_std":  np.array([d["gpm_std"]],  dtype=np.float32),
        "dem_mean": np.array(d["dem_mean"], dtype=np.float32),
        "dem_std":  np.array(d["dem_std"],  dtype=np.float32),
        "gauge_log_mean_by_fold": np.array(d["gauge_log_mean_by_fold"], dtype=np.float32),
        "gauge_log_std_by_fold":  np.array(d["gauge_log_std_by_fold"],  dtype=np.float32),
    }


def load_dem_stack(dem_npz_path: str, stats: dict) -> np.ndarray:
    """Returns (4, H, W) float32 normalised DEM stack [elev, slope, sin(asp), cos(asp)]."""
    d = np.load(dem_npz_path)
    elev  = np.nan_to_num(d["elevation"], nan=0.0).astype(np.float32)
    slope = np.nan_to_num(d["slope"],     nan=0.0).astype(np.float32)
    asp   = np.nan_to_num(d["aspect"],    nan=0.0).astype(np.float32)
    stack = np.stack([elev, slope, np.sin(asp), np.cos(asp)], axis=0)  # (4, H, W)
    m = stats["dem_mean"].reshape(4, 1, 1)
    s = stats["dem_std"].reshape(4, 1, 1)
    return ((stack - m) / s).astype(np.float32)


# ---------------------------------------------------------------------------
# Gauge index builder
# ---------------------------------------------------------------------------
def build_gauge_index(gauges_long_path: str, cell_map_path: str, cfg: GConfig) -> dict:
    """Pivot gauge long table to (n_hours, 76) wide arrays.

    Returns:
      station_ids : (76,) int64            — fixed ascending order
      gauge_hours : (n_hours,) datetime64[h] tz-naive UTC
      gauge_vals  : (n_hours, 76) float32  — NaN where missing
      gauge_avail : (n_hours, 76) bool
      positions   : (76, 2) int16          — (row, col) on 100×112 grid
      latlons     : (76, 2) float32        — (lat, lon)
    """
    gl = pd.read_parquet(gauges_long_path)
    cm = pd.read_csv(cell_map_path)

    drop_ids = set(cfg.DROP_STATION_IDS)
    gl = gl[~gl["station_id"].isin(drop_ids)].copy()
    cm = cm[~cm["station_id"].isin(drop_ids)].copy()

    station_ids = sorted(cm["station_id"].tolist())
    cm_sorted   = cm.set_index("station_id").loc[station_ids]

    # Strip tz, floor to hour
    gl["hour"] = (
        gl["time_utc"]
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
        .dt.floor("h")
    )

    wide = gl.pivot_table(
        index="hour", columns="station_id",
        values="rainfall_mm", aggfunc="mean",
    )
    wide = wide.reindex(columns=station_ids)

    gauge_hours = wide.index.values.astype("datetime64[h]")
    gauge_vals  = wide.values.astype(np.float32)
    gauge_avail = np.isfinite(gauge_vals)

    positions = np.stack([
        cm_sorted["row"].values.astype(np.int16),
        cm_sorted["col"].values.astype(np.int16),
    ], axis=1)
    latlons = np.stack([
        cm_sorted["latitude"].values.astype(np.float32),
        cm_sorted["longitude"].values.astype(np.float32),
    ], axis=1)

    return {
        "station_ids": np.array(station_ids, dtype=np.int64),
        "gauge_hours": gauge_hours,
        "gauge_vals":  gauge_vals,
        "gauge_avail": gauge_avail,
        "positions":   positions,
        "latlons":     latlons,
    }


# ---------------------------------------------------------------------------
# Eager monthly loader  (mirrors ssl_rainnet_lib.load_phase_eager)
# ---------------------------------------------------------------------------
def load_month_eager(month: int, cfg: GConfig) -> dict:
    """Load one month of Himawari + GPM into RAM.

    Derives `mask_gpm_hourly` (bool, shape T_gpm) from the 30-min mask pairs
    stored in older GPM npz files, or falls back to the raw mask if already
    hourly-length. A summed hourly accumulation is complete only when both
    half-hour pieces are valid.
    """
    ds_dir = Path(cfg.DATASET_DIR)
    him_path = ds_dir / f"Himawari_{cfg.YEAR}_{month:02d}_auckland.npz"
    gpm_path = ds_dir / f"GPM_{cfg.YEAR}_{month:02d}_auckland.npz"
    if not him_path.exists():
        raise FileNotFoundError(f"[load_month_eager] missing: {him_path}")
    if not gpm_path.exists():
        raise FileNotFoundError(f"[load_month_eager] missing: {gpm_path}")

    him = np.load(him_path)
    gpm = np.load(gpm_path)

    X_gpm    = np.array(gpm["X"],    dtype=np.float16)
    gpm_scale = float(cfg.GPM_SCALE)
    if gpm_scale != 1.0:
        X_gpm[..., 0] *= np.float16(gpm_scale)    # precipitation only; QI untouched
    time_gpm = np.array(gpm["time"])
    raw_mask = np.array(gpm["mask"], dtype=np.uint8)

    T_gpm = len(time_gpm)
    if len(raw_mask) == 2 * T_gpm:
        mask_gpm_hourly = raw_mask[0::2].astype(bool) & raw_mask[1::2].astype(bool)
    else:
        mask_gpm_hourly = raw_mask[:T_gpm].astype(bool)

    X_him    = np.array(him["X"],    dtype=np.float16)
    mask_him = np.array(him["mask"], dtype=np.uint8)
    time_him = np.array(him["time"])

    him.close()
    gpm.close()

    print(f"[load_month_eager] month {month:02d}: "
          f"X_him={X_him.shape}  X_gpm={X_gpm.shape}")
    return {
        "X_him":           X_him,
        "mask_him":        mask_him,
        "time_him":        time_him,
        "X_gpm":           X_gpm,
        "mask_gpm_hourly": mask_gpm_hourly,
        "time_gpm":        time_gpm,
    }


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
_DatasetBase = Dataset if _TORCH_AVAILABLE else object


class RainNetGDataset(_DatasetBase):
    """SSL-RainNet-G training/evaluation dataset.

    Parameters
    ----------
    month_data      : dict  month_int -> dict from load_month_eager
    gauge_index     : dict from build_gauge_index
    dem             : (4, 100, 112) float32 normalised DEM (from load_dem_stack)
    stats           : dict from load_norm_stats
    fold            : int   spatial fold held out (gauge_holdout set from this; True in ALL modes)
    fold_assignment : dict  station_id (int) -> fold int
    cfg             : GConfig
    mode            : 'train' | 'val' | 'test'
    """

    def __init__(
        self,
        month_data: dict,
        gauge_index: dict,
        dem: np.ndarray,
        stats: dict,
        fold: int,
        fold_assignment: dict,
        cfg: GConfig,
        mode: str = "train",
    ):
        if not _TORCH_AVAILABLE:
            raise ImportError("PyTorch is required to use RainNetGDataset. "
                              "Install it with: pip install torch")
        self.month_data     = month_data
        self.gauge_index    = gauge_index
        self.dem            = dem
        self.stats          = stats
        self.fold           = fold
        self.cfg            = cfg
        self.mode           = mode

        # gauge_holdout: True for fold-k stations in ALL modes (K-model isolation)
        sid = gauge_index["station_ids"]  # (76,)
        self.gauge_holdout = np.array(
            [fold_assignment[int(s)] == fold for s in sid], dtype=bool
        )

        # Per-fold gauge normalisation constants
        self.gauge_log_mean = float(stats["gauge_log_mean_by_fold"][fold])
        self.gauge_log_std  = max(float(stats["gauge_log_std_by_fold"][fold]), 1e-6)

        # Hour -> row-in-gauge_vals lookup (built once)
        gh = gauge_index["gauge_hours"]  # (n_hours,) datetime64[h]
        self._hour_to_row: Dict = {h: i for i, h in enumerate(gh)}

        self.samples = self._build_index()

    def _build_index(self) -> list:
        cfg   = self.cfg
        T_HIM = cfg.T_HIM
        samples = []

        # Enforce temporal split: train months vs holdout months (val/test).
        # Val takes days 1-VAL_HOLDOUT_DAYS_END of holdout months;
        # test takes the remaining days. Raises on wrong months to prevent leakage.
        if self.mode == "train":
            allowed_months = set(cfg.TRAIN_MONTHS)
        else:
            allowed_months = set(cfg.HOLDOUT_MONTHS)

        for month, md in self.month_data.items():
            if month not in allowed_months:
                raise ValueError(
                    f"[RainNetGDataset] month {month} is not a {self.mode!r} month "
                    f"(allowed: {sorted(allowed_months)}). Pass only the correct months "
                    f"for mode={self.mode!r} to avoid leakage."
                )
            tgpm   = md["time_gpm"].astype("datetime64[m]")
            thim   = md["time_him"].astype("datetime64[m]")
            mask_g = md["mask_gpm_hourly"]
            mask_h = md["mask_him"].astype(bool)

            for gi in range(len(tgpm)):
                if not mask_g[gi]:
                    continue

                t0     = tgpm[gi]
                t_hour = t0.astype("datetime64[h]")

                # Intra-month day filter for val/test within holdout months
                if self.mode in ("val", "test"):
                    t_day = int(
                        (t_hour.astype("datetime64[D]") -
                         t_hour.astype("datetime64[M]").astype("datetime64[D]")
                        ).astype(int)
                    ) + 1
                    if self.mode == "val" and t_day > cfg.VAL_HOLDOUT_DAYS_END:
                        continue
                    if self.mode == "test" and t_day <= cfg.VAL_HOLDOUT_DAYS_END:
                        continue

                # 6 Himawari frames: t0, t0+10, t0+20, t0+30, t0+40, t0+50 min
                want = np.array([t0 + np.timedelta64(10 * k, "m") for k in range(T_HIM)])
                idxs = np.searchsorted(thim, want, side="left")
                idxs = np.clip(idxs, 0, len(thim) - 1)
                dt_m = np.abs((thim[idxs] - want).astype("timedelta64[m]").astype(int))
                him_valid = (dt_m <= 5) & mask_h[idxs]

                if him_valid.sum() == 0:
                    continue

                if t_hour not in self._hour_to_row:
                    continue

                g_row = self._hour_to_row[t_hour]
                samples.append((
                    month,
                    int(gi),
                    tuple(int(i) for i in idxs),
                    tuple(bool(v) for v in him_valid),
                    int(g_row),
                ))

        print(f"[dataset] {len(samples)} valid samples "
              f"({len(self.month_data)} months, mode={self.mode}, fold={self.fold})")
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        month, gi, him_idxs, him_valid, g_row = self.samples[idx]
        md    = self.month_data[month]
        cfg   = self.cfg
        stats = self.stats

        # ---- Himawari (6, 6, 100, 112) ----
        him_raw = np.zeros(
            (cfg.T_HIM, cfg.GRID_H, cfg.GRID_W, cfg.CHANNELS_HIM), dtype=np.float32
        )
        for k, hi in enumerate(him_idxs):
            if him_valid[k]:
                chunk = np.asarray(md["X_him"][hi], dtype=np.float32)  # (100, 112, 6)
                him_raw[k] = np.nan_to_num(chunk, nan=0.0)

        hm = stats["him_mean"].reshape(1, 1, 1, cfg.CHANNELS_HIM)
        hs = stats["him_std"].reshape(1, 1, 1, cfg.CHANNELS_HIM)
        x_him = ((him_raw - hm) / hs).transpose(0, 3, 1, 2).astype(np.float32)
        # shape: (6, 6, 100, 112)

        # ---- GPM (1, 100, 112) + quality index ----
        gpm_raw = np.asarray(md["X_gpm"][gi, :, :, 0], dtype=np.float32)
        gpm_raw = np.clip(np.nan_to_num(gpm_raw, nan=0.0), 0.0, None)
        x_gpm = (
            (np.log1p(gpm_raw) - stats["gpm_mean"][0]) / stats["gpm_std"][0]
        )[None].astype(np.float32)

        gpm_qi = np.nan_to_num(
            np.asarray(md["X_gpm"][gi, :, :, 1], dtype=np.float32), nan=0.0
        )[None]

        # ---- DEM (4, 100, 112) — static ----
        x_dem = self.dem.copy()

        # ---- Gauges ----
        g_idx    = self.gauge_index
        raw_vals = g_idx["gauge_vals"][g_row].copy()   # (76,) float32
        avail    = g_idx["gauge_avail"][g_row].copy()  # (76,) bool

        log_vals  = np.log1p(np.clip(raw_vals, 0.0, None))
        norm_vals = (log_vals - self.gauge_log_mean) / self.gauge_log_std
        norm_vals = np.where(avail, norm_vals, 0.0).astype(np.float32)

        # ---- Time ordinal ----
        t_val = int(g_idx["gauge_hours"][g_row].astype("int64"))

        return {
            "x_him":         torch.from_numpy(x_him),
            "mask_him":      torch.from_numpy(np.array(him_valid, dtype=bool)),
            "x_gpm":         torch.from_numpy(x_gpm),
            "gpm_qi":        torch.from_numpy(gpm_qi),
            "x_dem":         torch.from_numpy(x_dem),
            "gauge_pos":     torch.from_numpy(g_idx["positions"]),
            "gauge_latlon":  torch.from_numpy(g_idx["latlons"]),
            "gauge_val":     torch.from_numpy(norm_vals),
            "gauge_avail":   torch.from_numpy(avail),
            "gauge_holdout": torch.from_numpy(self.gauge_holdout.copy()),
            "time":          torch.tensor(t_val, dtype=torch.int64),
        }


# ---------------------------------------------------------------------------
# DataLoader
# ---------------------------------------------------------------------------
def build_dataloader(
    ds: "RainNetGDataset",
    cfg: GConfig,
    sample_weights: Optional[np.ndarray] = None,
    shuffle: bool = True,
) -> "DataLoader":
    """DataLoader with optional WeightedRandomSampler for wet/heavy-rain oversampling."""
    if not _TORCH_AVAILABLE:
        raise ImportError("PyTorch is required to use build_dataloader.")
    sampler = None
    do_shuffle = shuffle
    if sample_weights is not None and shuffle:
        assert len(sample_weights) == len(ds), (
            f"sample_weights length {len(sample_weights)} != dataset length {len(ds)}"
        )
        sampler    = WeightedRandomSampler(
            weights=torch.from_numpy(sample_weights.astype(np.float32)),
            num_samples=len(ds),
            replacement=True,
        )
        do_shuffle = False

    return DataLoader(
        ds,
        batch_size=cfg.BATCH,
        shuffle=do_shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=cfg.PIN_MEMORY,
        drop_last=False,
    )
