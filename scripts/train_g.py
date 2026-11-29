"""
train_g.py  --  SSL-RainNet-G: configuration, data loading, training and checkpoint loading
==========================================================================================
Provides GColabConfig, init(), the fold training loop (run_fold_training_g), the validation
metrics (evaluate_fold), the IDW baseline and build_model_from_ckpt, for the Colab notebooks
in notebooks/ (01 trains the five folds, 03 evaluates them, 04 runs the ablation).

Drive layout expected (DRIVE_ROOT field in GColabConfig):

  {DRIVE_ROOT}/
    Code/        <- this file + dataset_g.py / model_g.py / losses_g.py / output_stage.py /
                    hourly_scale.py / far_field.py / eval_*.py + ssl_rainnet_lib.py (backbone)
    Dataset/     <- Himawari_2025_NN_auckland.npz
                    GPM_2025_NN_auckland.npz   (NN = 01..12)
                    DEM_NZ_2km.npz
    processed/   <- grid_coords.npz, dem_auckland.npz,
                    gauge_cell_map.csv, gauges_long.parquet,
                    station_folds.json, split_config.json,
                    sample_index.parquet, sample_weights.npy
    checkpoints/ <- norm_stats.json (compute_norm_stats_authoritative),
                    far_field_lut_fold{k}.json (scripts/build_far_field_lut.py)
    Result/      <- model/ (the five trained folds and their evaluations)
"""
from __future__ import annotations

import dataclasses
import gc
import json
import math
import os
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# sys.path injection -- works both locally (scripts/) and on Drive (Code/).
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

# ---------------------------------------------------------------------------
# Conditional torch import (allows module to be imported for path/config
# purposes without torch, e.g. during norm-stats computation on CPU-only).
# ---------------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn
    from torch.optim.lr_scheduler import LambdaLR
    _TORCH_OK = True
except ImportError:
    _TORCH_OK = False

# Library imports (must be on sys.path -- handled by notebooks).
from dataset_g import (
    GConfig,
    RainNetGDataset,
    build_dataloader,
    build_gauge_index,
    load_dem_stack,
    load_month_eager,
    load_norm_stats,
)
from losses_g import (
    LossConfig,
    compute_joint_loss,
    gauge_to_logmm,
    make_mgr_masks,
    sample_at_gauges,
    train_step,
)
from model_g import (
    ModelConfig,
    SSLRainNetG,
    build_model,
)

# ---------------------------------------------------------------------------
# Module-level globals (set by init(); read back by notebooks like the
# reference ssl_rainnet_lib's LAST_CKPT / BEST_CKPT / STATS_PATH pattern).
# ---------------------------------------------------------------------------
CKPT_DIR:   Optional[Path] = None
STATS_PATH: Optional[Path] = None
RESULT_DIR: Optional[Path] = None
DEVICE:     Optional[Any]  = None   # torch.device after init()

# Prefixes frozen during the first FROZEN_WARMUP_EPOCHS. The backbone encoder and the GPM
# calibration stay fixed so the gauge branch, decoder and source gate settle first; they are then
# unfrozen at 0.1x the learning rate. The fusion block and the gauge expert's 1x1 projection are
# listed here only to keep them out of the trainable group: HARD_FREEZE_PREFIXES keeps them fixed.
FREEZE_PREFIXES: Tuple[str, ...] = (
    "temporal.", "in_proj.",
    "enc1.", "enc2.", "enc3.",
    "bottleneck.",
    "pool.",
    "up3.", "up2.", "up1.",
    "gpm_residual_proj.",
    "gauge_residual_proj.",
    "fusion.",
)

# Never trained: the fusion block keeps its initial GPM features, so it cannot learn
# training-month GPM patterns that bias the gate, and the gauge expert's projection stays at
# its identity initialisation, so the gauge expert is exactly the grid IDW of the supplied gauges.
HARD_FREEZE_PREFIXES: Tuple[str, ...] = (
    "fusion.",
    "gauge_residual_proj.",
)


# ===========================================================================
# 1. Configuration
# ===========================================================================
@dataclasses.dataclass
class GColabConfig:
    """Single source of truth for Drive paths and all hyperparameters.

    init() fills the *_PATH fields from DRIVE_ROOT + sub-directory names,
    so notebooks only need to set DRIVE_ROOT (and whatever overrides they
    need).  All other fields have research-grade defaults.
    """
    # --- Drive layout ---
    DRIVE_ROOT:        str = "/content/drive/MyDrive/SSL-RainNet-G"
    _DATASET_SUBDIR:   str = "Dataset"
    _PROCESSED_SUBDIR: str = "processed"
    _CKPT_SUBDIR:      str = "checkpoints"
    _RESULT_SUBDIR:    str = "Result"
    _CODE_SUBDIR:      str = "Code"
    # Resolved absolute paths (written by init(); do not set manually)
    DATASET_DIR:       str = ""
    PROCESSED_DIR:     str = ""
    CKPT_DIR_PATH:     str = ""
    RESULT_DIR_PATH:   str = ""
    GRID_COORDS_PATH:  str = ""
    NORM_STATS_PATH:   str = ""   # norm_stats.json inside CKPT_DIR_PATH

    # --- Dataset / splits ---
    YEAR:          int             = 2025
    K_FOLDS:       int             = 5
    TRAIN_MONTHS:  Tuple[int, ...] = (2, 3, 5, 6, 8, 9, 11, 12)
    VAL_MONTHS:    Tuple[int, ...] = (1, 7)
    TEST_MONTHS:   Tuple[int, ...] = (4, 10)

    # --- Training ---
    EPOCHS:               int   = 30   # after the frozen period: WARMUP_EPOCHS linear, then cosine
    FROZEN_WARMUP_EPOCHS: int   = 5    # encoder frozen; gauge branch + decoder only
    WARMUP_EPOCHS:        int   = 5    # linear LR warmup after frozen period
    LR:                   float = 5e-5
    WEIGHT_DECAY:         float = 1e-5
    BATCH:                int   = 8
    NUM_WORKERS:          int   = 2
    AMP:                  bool  = True
    EMA_DECAY:            float = 0.99
    PATIENCE:             int   = 10   # epochs without improvement of val_mgr or val_rmse
    MIN_DELTA:            float = 0.0002  # min val_mgr improvement to count
    MIN_DELTA_RMSE:       float = 0.002   # min val_rmse_mm improvement to count (mm scale).
                                          # Early stop only when NEITHER val_mgr NOR val_rmse
                                          # improves; best.ckpt tracks val_rmse.
    SEED:                 int   = 42

    # --- Loss ---
    W_MGR:        float = 1.0   # masked gauge reconstruction at the hidden gauges
    W_ANCHOR:     float = 1.0   # anchoring at the supplied gauges
    W_SMOOTH:     float = 0.3   # smoothness
    SMOOTH_MODE:  str   = "excess_tv"   # penalise only roughness beyond IMERG's ("tv": all)
    SUPPLY_FRAC:  float = 0.6
    GAUGE_DROPOUT_P: float = 0.15  # per-sample prob of zero supplied gauges
                                   # (satellite-only samples — forces the
                                   # Himawari+GPM path to learn rain mapping)
    HEAVY_THR_MM: float = 5.0
    HEAVY_WEIGHT: float = 3.0

    # --- Model ---
    EXPERT_LOG_FLOOR:   float = 0.0    # lowest log1p(mm) of an expert: 0 keeps every expert >= 0 mm
    OUTPUT_STAGE:       bool  = True   # learnable output stage (output_stage.py)
    STAGE_LR:           float = 1e-3   # learning rate of the stage's 7 raw parameters
    # Expert and gate switches (the ablation turns one off at a time)
    USE_HIMAWARI_EXPERT: bool = True   # False: zero satellite expert, renorm mix
    USE_GPM_EXPERT:      bool = True   # False: zero GPM expert, renorm mix
    USE_SOURCE_GATE:     bool = True   # False: equal-weight mix [1/3,1/3,1/3]

    # --- Data and evaluation ---
    GPM_SCALE:          float = 0.5    # hourly IMERG = mean of the two half-hourly rates
                                       # (the stored files hold their sum)
    FAR_LUT_PATH:       str   = ""     # "" → {CKPT_DIR_PATH}/far_field_lut_fold{fold}.json;
                                       # else a path with an optional {fold} placeholder
    BEST_FAR_RATIO_MIN: Optional[float] = 0.6   # best.ckpt only from epochs whose val
                                                # far/near rain ratio reaches this


# ===========================================================================
# 2. Runtime initialisation
# ===========================================================================
def resolve_paths(cfg: GColabConfig) -> GColabConfig:
    """Fill the *_PATH fields from DRIVE_ROOT. No side effects: init() calls this,
    and local scripts call it instead of init() so Drive Code/ is not put first
    on sys.path."""
    root = Path(cfg.DRIVE_ROOT)
    cfg.DATASET_DIR      = str(root / cfg._DATASET_SUBDIR)
    cfg.PROCESSED_DIR    = str(root / cfg._PROCESSED_SUBDIR)
    cfg.CKPT_DIR_PATH    = str(root / cfg._CKPT_SUBDIR)
    cfg.RESULT_DIR_PATH  = str(root / cfg._RESULT_SUBDIR)
    cfg.GRID_COORDS_PATH = str(root / cfg._PROCESSED_SUBDIR / "grid_coords.npz")
    cfg.NORM_STATS_PATH  = str(root / cfg._CKPT_SUBDIR / "norm_stats.json")
    return cfg


def init(cfg: GColabConfig) -> Tuple[GColabConfig, Any]:
    """Mount Drive (if in Colab), resolve paths, seed RNG, select device.

    Returns (cfg, DEVICE).  Module globals CKPT_DIR / STATS_PATH /
    RESULT_DIR / DEVICE are also set so notebooks can read them back.
    """
    global CKPT_DIR, STATS_PATH, RESULT_DIR, DEVICE

    # --- Google Drive mount (no-op outside Colab) ---
    try:
        from google.colab import drive as _gdrive  # type: ignore
        _gdrive.mount("/content/drive")
    except Exception:
        pass

    # --- Resolve paths ---
    root = Path(cfg.DRIVE_ROOT)
    code_dir = root / cfg._CODE_SUBDIR
    # inject Code/ so sibling modules are importable after init()
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))

    resolve_paths(cfg)

    Path(cfg.CKPT_DIR_PATH).mkdir(parents=True, exist_ok=True)
    Path(cfg.RESULT_DIR_PATH).mkdir(parents=True, exist_ok=True)

    CKPT_DIR   = Path(cfg.CKPT_DIR_PATH)
    STATS_PATH = Path(cfg.NORM_STATS_PATH)
    RESULT_DIR = Path(cfg.RESULT_DIR_PATH)

    # --- RNG seeding ---
    _seed_everything(cfg.SEED)

    # --- Device ---
    if _TORCH_OK:
        if torch.cuda.is_available():
            DEVICE = torch.device("cuda")
            props = torch.cuda.get_device_properties(0)
            print(f"[init] GPU: {props.name}  VRAM: {props.total_memory/1e9:.1f} GB")
        else:
            DEVICE = torch.device("cpu")
            print("[init] WARNING: no GPU found -- running on CPU (very slow for training)")
    else:
        DEVICE = "cpu"
        print("[init] torch not available -- CPU only")

    print(f"[init] DRIVE_ROOT : {cfg.DRIVE_ROOT}")
    print(f"[init] CKPT_DIR   : {cfg.CKPT_DIR_PATH}")
    print(f"[init] RESULT_DIR : {cfg.RESULT_DIR_PATH}")
    print(f"[init] NORM_STATS : {cfg.NORM_STATS_PATH}")
    return cfg, DEVICE


def _seed_everything(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if _TORCH_OK:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


# ===========================================================================
# 3. Utilities (JSONL logging, atomic checkpoints, RNG capture, EMA)
# ===========================================================================

def append_log(path, row: dict) -> None:
    """Append one JSON row to a JSONL log file (creates if absent)."""
    with open(path, "a", encoding="utf-8") as f:
        print(json.dumps(row, default=str), file=f)


def load_log(path) -> List[dict]:
    """Load all rows from a JSONL log; silently skip malformed lines."""
    rows = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    except FileNotFoundError:
        pass
    return rows


def save_checkpoint_atomic(path, state: dict) -> None:
    """Write checkpoint atomically: write to .tmp then os.replace."""
    path   = Path(path)
    tmp    = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    if _TORCH_OK:
        torch.save(state, tmp)
    os.replace(tmp, path)


def try_resume(path) -> Optional[dict]:
    """Load a checkpoint if it exists, else return None."""
    p = Path(path)
    if not p.exists():
        return None
    if _TORCH_OK:
        return torch.load(p, map_location="cpu", weights_only=False)
    return None


def capture_rng() -> dict:
    """Capture Python, NumPy and (if available) PyTorch RNG states."""
    import random
    state: dict = {
        "python":  random.getstate(),
        "numpy":   np.random.get_state(),
    }
    if _TORCH_OK:
        state["torch"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state: dict) -> None:
    """Restore previously captured RNG states."""
    import random
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if _TORCH_OK and "torch" in state:
        torch.set_rng_state(state["torch"])
        if torch.cuda.is_available() and "cuda" in state:
            torch.cuda.set_rng_state_all(state["cuda"])


class _EMAState:
    """Exponential Moving Average for model parameters (mirrors v42 recipe)."""
    def __init__(self, model: "nn.Module", decay: float = 0.997) -> None:
        self.decay = decay
        self.shadow: Dict[str, Any] = {
            n: p.detach().clone()
            for n, p in model.named_parameters()
            if p.requires_grad
        }

    def update(self, model: "nn.Module") -> None:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad and n in self.shadow:
                    self.shadow[n].mul_(self.decay).add_(
                        p.detach(), alpha=1.0 - self.decay
                    )

    @contextmanager
    def swap(self, model: "nn.Module"):
        """Temporarily replace model params with EMA weights for evaluation."""
        orig: Dict[str, Any] = {}
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad and n in self.shadow:
                    orig[n] = p.detach().clone()
                    p.copy_(self.shadow[n])
        try:
            yield
        finally:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in orig:
                        p.copy_(orig[n])

    def state_dict(self) -> dict:
        return {"decay": self.decay, "shadow": self.shadow}

    @classmethod
    def from_state_dict(cls, model: "nn.Module", sd: dict) -> "_EMAState":
        obj = cls.__new__(cls)
        obj.decay  = sd["decay"]
        obj.shadow = sd["shadow"]
        return obj


# ===========================================================================
# 4. Authoritative normalisation statistics
# ===========================================================================

def compute_norm_stats_authoritative(
    cfg: GColabConfig,
    out_path: Optional[str] = None,
    verbose: bool = True,
) -> dict:
    """Compute authoritative norm stats from the 8 training months.

    Streams each month sequentially (no full-year load into RAM).
    Writes the result as {out_path} (default: cfg.NORM_STATS_PATH).

    Returns the stats dict in the same format as load_norm_stats().
    """
    if out_path is None:
        out_path = cfg.NORM_STATS_PATH

    gcfg = GConfig(
        DATASET_DIR=cfg.DATASET_DIR,
        PROCESSED_DIR=cfg.PROCESSED_DIR,
        YEAR=cfg.YEAR,
        GPM_SCALE=cfg.GPM_SCALE,
    )

    # Load station folds to determine per-fold gauge sets
    with open(Path(cfg.PROCESSED_DIR) / "station_folds.json") as f:
        sf = json.load(f)
    fold_assignment = {int(k): int(v) for k, v in sf["fold_assignment"].items()}

    # Load gauge index (needed for raw values + station membership)
    gauge_idx = build_gauge_index(
        str(Path(cfg.PROCESSED_DIR) / "gauges_long.parquet"),
        str(Path(cfg.PROCESSED_DIR) / "gauge_cell_map.csv"),
        gcfg,
    )
    station_ids = gauge_idx["station_ids"]   # (N,)
    gauge_vals  = gauge_idx["gauge_vals"]    # (n_hours, N) float32
    gauge_avail = gauge_idx["gauge_avail"]   # (n_hours, N) bool
    gauge_hours = gauge_idx["gauge_hours"]   # (n_hours,) datetime64[h]

    # Welford running mean / variance accumulator
    class Welford:
        def __init__(self):
            self.n   = 0.0
            self.mu  = 0.0
            self.M2  = 0.0
        def update(self, x: np.ndarray) -> None:
            x = x[np.isfinite(x)].ravel()
            if len(x) == 0:
                return
            self.n  += len(x)
            delta    = x - self.mu
            self.mu += (delta / self.n).sum()
            delta2   = x - self.mu
            self.M2 += (delta * delta2).sum()
        @property
        def std(self) -> float:
            return float(np.sqrt(self.M2 / max(self.n - 1, 1)))
        @property
        def mean(self) -> float:
            return float(self.mu)

    him_w = [Welford() for _ in range(6)]  # 6 Himawari channels
    gpm_w = Welford()

    # Per-fold gauge Welford (accumulates log1p of raw mm, avail only)
    gauge_w = [Welford() for _ in range(cfg.K_FOLDS)]

    if verbose:
        print(f"[compute_norm_stats] streaming {len(cfg.TRAIN_MONTHS)} training months ...")

    for month in cfg.TRAIN_MONTHS:
        if verbose:
            print(f"  month {month:02d} ...", end=" ", flush=True)
        t0 = time.time()
        md = load_month_eager(month, gcfg)

        # --- Himawari ---
        X_him = md["X_him"].astype(np.float32)  # (T, H, W, 6)
        valid = md["mask_him"].astype(bool)
        for c in range(6):
            vals = X_him[valid, :, :, c].ravel() if valid.ndim == 1 else X_him[:, :, :, c][
                np.broadcast_to(valid[:, None, None], X_him.shape[:3])
            ]
            him_w[c].update(vals)

        # --- GPM ---
        X_gpm = md["X_gpm"][:, :, :, 0].astype(np.float32)  # (T, H, W)
        X_gpm = np.clip(np.nan_to_num(X_gpm, nan=0.0), 0.0, None)
        gpm_w.update(np.log1p(X_gpm))

        # --- Per-fold gauge accumulation (from gauge_hours in this month) ---
        # Identify which gauge_hours rows belong to this training month
        time_m = np.array(
            [np.datetime64(f"{cfg.YEAR}-{month:02d}"), np.datetime64(f"{cfg.YEAR}-{month+1:02d}")]
            if month < 12 else
            [np.datetime64(f"{cfg.YEAR}-{month:02d}"), np.datetime64(f"{cfg.YEAR+1}-01")]
        )
        row_mask = (gauge_hours >= time_m[0]) & (gauge_hours < time_m[1])
        g_vals_m  = gauge_vals[row_mask]   # (T_m, N)
        g_avail_m = gauge_avail[row_mask]  # (T_m, N)

        for k in range(cfg.K_FOLDS):
            # Non-holdout stations for fold k = stations NOT assigned to fold k
            non_holdout = np.array(
                [fold_assignment[int(sid)] != k for sid in station_ids], dtype=bool
            )
            mask_kn = g_avail_m & non_holdout[None, :]  # (T_m, N)
            raw = np.clip(np.nan_to_num(g_vals_m, nan=0.0), 0.0, None)
            gauge_w[k].update(np.log1p(raw[mask_kn]))

        del md, X_him, X_gpm
        gc.collect()
        if verbose:
            print(f"{time.time() - t0:.0f}s")

    # --- DEM stats (static -- compute from the DEM file) ---
    dem_path = Path(cfg.PROCESSED_DIR) / "dem_auckland.npz"
    d = np.load(dem_path)
    elev  = np.nan_to_num(d["elevation"], nan=0.0).astype(np.float32)
    slope = np.nan_to_num(d["slope"],     nan=0.0).astype(np.float32)
    asp   = np.nan_to_num(d["aspect"],    nan=0.0).astype(np.float32)
    sin_a = np.sin(asp)
    cos_a = np.cos(asp)
    dem_mean = [float(elev.mean()), float(slope.mean()),
                float(sin_a.mean()), float(cos_a.mean())]
    dem_std  = [max(float(elev.std()),  1e-6), max(float(slope.std()), 1e-6),
                max(float(sin_a.std()), 1e-6), max(float(cos_a.std()), 1e-6)]

    stats_json = {
        "status": "authoritative",
        "note":   (f"Computed from TRAIN_MONTHS={list(cfg.TRAIN_MONTHS)} "
                   f"of year {cfg.YEAR}. K={cfg.K_FOLDS} spatial folds."),
        "him_mean": [him_w[c].mean for c in range(6)],
        "him_std":  [max(him_w[c].std, 1e-6) for c in range(6)],
        "gpm_mean": gpm_w.mean,
        "gpm_std":  max(gpm_w.std, 1e-6),
        "dem_mean": dem_mean,
        "dem_std":  dem_std,
        "gauge_log_mean_by_fold": [gauge_w[k].mean for k in range(cfg.K_FOLDS)],
        "gauge_log_std_by_fold":  [max(gauge_w[k].std, 1e-6) for k in range(cfg.K_FOLDS)],
    }

    # Atomic write
    out_p = Path(out_path)
    tmp   = out_p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stats_json, indent=2), encoding="utf-8")
    os.replace(tmp, out_p)
    if verbose:
        print(f"[compute_norm_stats] wrote: {out_p}")
        print(f"  gpm_mean={stats_json['gpm_mean']:.4f}  "
              f"gpm_std={stats_json['gpm_std']:.4f}")
        for k in range(cfg.K_FOLDS):
            print(f"  fold {k}: gauge_log_mean="
                  f"{stats_json['gauge_log_mean_by_fold'][k]:.4f}  "
                  f"gauge_log_std="
                  f"{stats_json['gauge_log_std_by_fold'][k]:.4f}")

    return load_norm_stats(str(out_p))


# ===========================================================================
# 5. Data-loading helpers for Colab
# ===========================================================================

def _make_gcfg(cfg: GColabConfig) -> GConfig:
    """Build a GConfig from a GColabConfig (for RainNetGDataset).

    Propagates TRAIN_MONTHS and HOLDOUT_MONTHS so month-split overrides
    in GColabConfig are respected.
    """
    # GConfig's HOLDOUT_MONTHS must cover everything that is NOT in TRAIN_MONTHS.
    # Derive it as the complement within the standard 12 months.
    train_set    = set(cfg.TRAIN_MONTHS)
    holdout_set  = set(range(1, 13)) - train_set
    return GConfig(
        DATASET_DIR=cfg.DATASET_DIR,
        PROCESSED_DIR=cfg.PROCESSED_DIR,
        YEAR=cfg.YEAR,
        BATCH=cfg.BATCH,
        NUM_WORKERS=cfg.NUM_WORKERS,
        TRAIN_MONTHS=tuple(sorted(cfg.TRAIN_MONTHS)),
        HOLDOUT_MONTHS=tuple(sorted(holdout_set)),
        GPM_SCALE=cfg.GPM_SCALE,
    )


def load_months(months: Tuple[int, ...], cfg: GColabConfig) -> dict:
    """Load several months eagerly; returns {month: md_dict}."""
    gcfg = _make_gcfg(cfg)
    return {m: load_month_eager(m, gcfg) for m in months}


def load_shared_data(cfg: GColabConfig) -> Tuple[dict, dict, np.ndarray, dict]:
    """Load gauge index, norm stats, DEM, and fold assignment.

    Returns (gauge_idx, stats, dem, fold_assignment).
    """
    gcfg = _make_gcfg(cfg)
    stats = load_norm_stats(cfg.NORM_STATS_PATH)
    gauge_idx = build_gauge_index(
        str(Path(cfg.PROCESSED_DIR) / "gauges_long.parquet"),
        str(Path(cfg.PROCESSED_DIR) / "gauge_cell_map.csv"),
        gcfg,
    )
    dem = load_dem_stack(
        str(Path(cfg.PROCESSED_DIR) / "dem_auckland.npz"), stats
    )
    with open(Path(cfg.PROCESSED_DIR) / "station_folds.json") as f:
        sf = json.load(f)
    fold_assignment = {int(k): int(v) for k, v in sf["fold_assignment"].items()}
    return gauge_idx, stats, dem, fold_assignment


def compute_sample_weights(train_ds) -> np.ndarray:
    """Per-sample wet/heavy oversampling weights from raw GPM.

    Computed from the dataset's own sample index so the weights always match
    the selected months/fold. Scheme mirrors prep_splits.py: per training
    hour, GPM domain max >= HEAVY_RAIN_THR_MM -> HEAVY_WEIGHT (5.0);
    > 0 -> WET_WEIGHT (2.0); else DRY_WEIGHT (1.0).
    """
    gcfg = train_ds.cfg
    weights = np.empty(len(train_ds.samples), dtype=np.float32)
    for i, sample in enumerate(train_ds.samples):
        month, gi = sample[0], sample[1]
        gpm_max = float(train_ds.month_data[month]["X_gpm"][gi, :, :, 0].max())
        if gpm_max >= gcfg.HEAVY_RAIN_THR_MM:
            weights[i] = gcfg.HEAVY_WEIGHT
        elif gpm_max > 0.0:
            weights[i] = gcfg.WET_WEIGHT
        else:
            weights[i] = gcfg.DRY_WEIGHT
    n_heavy = int((weights == gcfg.HEAVY_WEIGHT).sum())
    n_wet   = int((weights == gcfg.WET_WEIGHT).sum())
    n_dry   = int((weights == gcfg.DRY_WEIGHT).sum())
    print(f"[sampler] on-the-fly weights: dry={n_dry} wet={n_wet} heavy={n_heavy}")
    return weights


def build_fold_loaders(
    cfg: GColabConfig,
    fold: int,
    stats: dict,
    month_data: dict,
    gauge_idx: dict,
    dem: np.ndarray,
    fold_assignment: dict,
    sample_weights: Optional[np.ndarray] = None,
) -> Tuple[Any, Any]:
    """Build (train_loader, val_loader) for one spatial fold."""
    gcfg = _make_gcfg(cfg)

    # Train months
    train_md = {m: v for m, v in month_data.items() if m in set(cfg.TRAIN_MONTHS)}
    # Val months  (holdout months with days 1-10)
    val_months = set(cfg.TRAIN_MONTHS) - set(cfg.TRAIN_MONTHS)  # empty start
    # Use first available holdout month that we have data for
    val_md = {m: v for m, v in month_data.items() if m not in set(cfg.TRAIN_MONTHS)}

    if not train_md:
        raise ValueError(f"No train months found in month_data keys={list(month_data)}")

    train_ds = RainNetGDataset(
        month_data=train_md, gauge_index=gauge_idx,
        dem=dem, stats=stats, fold=fold,
        fold_assignment=fold_assignment, cfg=gcfg, mode="train",
    )
    train_loader = build_dataloader(train_ds, gcfg, sample_weights=sample_weights)

    val_loader = None
    if val_md:
        val_ds = RainNetGDataset(
            month_data=val_md, gauge_index=gauge_idx,
            dem=dem, stats=stats, fold=fold,
            fold_assignment=fold_assignment, cfg=gcfg, mode="val",
        )
        val_loader = build_dataloader(val_ds, gcfg, shuffle=False)

    return train_loader, val_loader


def _make_lcfg(cfg: GColabConfig) -> LossConfig:
    """Build a LossConfig from GColabConfig."""
    settings = dict(
        w_mgr           = cfg.W_MGR,
        w_anchor        = cfg.W_ANCHOR,
        w_smooth        = cfg.W_SMOOTH,
        supply_frac     = cfg.SUPPLY_FRAC,
        gauge_dropout_p = cfg.GAUGE_DROPOUT_P,
        heavy_thr_mm    = cfg.HEAVY_THR_MM,
        heavy_weight    = cfg.HEAVY_WEIGHT,
        smooth_mode     = cfg.SMOOTH_MODE,
    )
    # a losses_g.py from another copy of the code would train its extra terms at their defaults
    extra = sorted({f.name for f in dataclasses.fields(LossConfig)} - set(settings))
    if extra:
        raise RuntimeError(f"losses_g.LossConfig has settings train_g.py does not set: {extra}; "
                           "copy all of scripts/ together")
    return LossConfig(**settings)


def _make_mcfg(cfg: GColabConfig, stats: Optional[dict] = None,
               fold: int = 0) -> ModelConfig:
    """Build a ModelConfig; calibrate the mixture experts from norm stats.

    The expert init must be the exact z → log1p(mm) identity: scale = std,
    bias = mean of the SAME stats the dataset z-scores with, so always pass
    the run's authoritative stats here.
    """
    mcfg = ModelConfig()
    if stats is not None:
        mcfg.GPM_LOG_MEAN   = float(stats["gpm_mean"][0])
        mcfg.GPM_LOG_STD    = float(stats["gpm_std"][0])
        mcfg.GAUGE_LOG_STD  = float(stats["gauge_log_std_by_fold"][fold])
        mcfg.GAUGE_LOG_MEAN = float(stats["gauge_log_mean_by_fold"][fold])
        print(f"[mcfg] expert calibration from stats: "
              f"gpm μ={mcfg.GPM_LOG_MEAN:.4f} σ={mcfg.GPM_LOG_STD:.4f}  "
              f"gauge μ={mcfg.GAUGE_LOG_MEAN:.4f} σ={mcfg.GAUGE_LOG_STD:.4f} "
              f"(fold {fold})")
    mcfg.USE_HIMAWARI_EXPERT = cfg.USE_HIMAWARI_EXPERT
    mcfg.USE_GPM_EXPERT      = cfg.USE_GPM_EXPERT
    mcfg.USE_SOURCE_GATE     = cfg.USE_SOURCE_GATE
    mcfg.EXPERT_LOG_FLOOR    = cfg.EXPERT_LOG_FLOOR
    mcfg.OUTPUT_STAGE        = cfg.OUTPUT_STAGE
    return mcfg


# ---------------------------------------------------------------------------
# Checkpoint settings and the far-field table
# ---------------------------------------------------------------------------
def far_lut_path(cfg: GColabConfig, fold: int) -> Path:
    """Where fold `fold`'s far-field table lives (used by the far-field evaluation)."""
    if cfg.FAR_LUT_PATH:
        return Path(cfg.FAR_LUT_PATH.format(fold=fold))
    return Path(cfg.CKPT_DIR_PATH) / f"far_field_lut_fold{fold}.json"


def model_config_dict(cfg: GColabConfig) -> dict:
    """Model settings stored in every checkpoint; build_model_from_ckpt rebuilds from them."""
    return {"EXPERT_LOG_FLOOR": float(cfg.EXPERT_LOG_FLOOR), "OUTPUT_STAGE": bool(cfg.OUTPUT_STAGE)}


def run_config_dict(cfg: GColabConfig) -> dict:
    """Settings that define a run's model and objective. Stored in last.ckpt and compared
    on resume, so a resumed run cannot silently switch them."""
    return {
        "EXPERT_LOG_FLOOR":   float(cfg.EXPERT_LOG_FLOOR),
        "SMOOTH_MODE":        cfg.SMOOTH_MODE,
        "BEST_FAR_RATIO_MIN": cfg.BEST_FAR_RATIO_MIN,
        "OUTPUT_STAGE":       bool(cfg.OUTPUT_STAGE),
    }


def check_resume_config(ckpt: dict, cfg: GColabConfig) -> None:
    """Refuse to resume a run whose settings changed since it started."""
    saved = {"OUTPUT_STAGE": False, **ckpt.get("run_config", {})}   # runs without the stage left it out
    now = run_config_dict(cfg)
    changed = {k: (saved.get(k), v) for k, v in now.items() if saved.get(k) != v}
    if changed:
        raise RuntimeError(
            f"resume refused: run settings changed since this run started {changed} "
            "(saved, now). Restore the original settings or use a new output folder.")


def check_lut_scale(lut, cfg: GColabConfig) -> None:
    """The far-field table's IMERG bins must be in the run's units."""
    if "gpm_scale" not in lut.meta:
        raise ValueError("far-field table records no gpm_scale: rebuild it with scripts/build_far_field_lut.py")
    lut_scale = float(lut.meta["gpm_scale"])
    if abs(lut_scale - float(cfg.GPM_SCALE)) > 1e-9:
        raise ValueError(f"far-field table built with gpm_scale={lut_scale}, run has "
                         f"GPM_SCALE={cfg.GPM_SCALE}: rebuild it with --gpm-scale {cfg.GPM_SCALE}")


def data_config_dict(cfg: GColabConfig, stats: dict) -> dict:
    """The IMERG units a model was trained with, stored in every checkpoint."""
    return {"GPM_SCALE": float(cfg.GPM_SCALE),
            "gpm_mean": float(stats["gpm_mean"][0]), "gpm_std": float(stats["gpm_std"][0])}


def check_data_config(ckpt: dict, cfg: GColabConfig, stats: dict) -> None:
    """Refuse to rebuild a model whose IMERG scale or normalisation differs from this session's."""
    saved = ckpt.get("data_config")
    if saved is None:
        raise ValueError("checkpoint has no data_config: it does not record its IMERG units")
    scale = float(saved["GPM_SCALE"])
    if abs(scale - float(cfg.GPM_SCALE)) > 1e-9:
        raise ValueError(f"checkpoint trained with GPM_SCALE={scale}, session has "
                         f"GPM_SCALE={cfg.GPM_SCALE}: IMERG units would not match")
    for key in ("gpm_mean", "gpm_std"):
        now = float(stats[key][0])
        if abs(float(saved[key]) - now) > 1e-6:
            raise ValueError(f"checkpoint {key}={saved[key]:.6f} but stats {key}={now:.6f}: "
                             "use the normalisation file the model was trained with")


def build_model_from_ckpt(cfg: GColabConfig, stats: dict, fold: int, ckpt_path,
                          device=None) -> "SSLRainNetG":
    """Rebuild a trained model: fold-calibrated experts plus the checkpoint's own expert floor
    and output stage. The expert and gate switches (USE_*) come from `cfg`.
    Use this wherever a model is loaded from a checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    check_data_config(ckpt, cfg, stats)
    if "model_config" not in ckpt:
        raise ValueError("checkpoint has no model_config: it does not record its expert floor and output stage")
    mcfg = _make_mcfg(cfg, stats=stats, fold=fold)
    mcfg.EXPERT_LOG_FLOOR = float(ckpt["model_config"]["EXPERT_LOG_FLOOR"])
    mcfg.OUTPUT_STAGE = bool(ckpt["model_config"].get("OUTPUT_STAGE", False))   # absent: no stage
    model = build_model(mcfg, grid_coords_path=cfg.GRID_COORDS_PATH)
    model.load_state_dict(ckpt["model"], strict=False)
    return model.to(device or torch.device("cpu")).eval()


def far_near_stats(rain_logmm: "torch.Tensor", confidence: "torch.Tensor",
                   far_conf: float = 0.05, near_conf: float = 0.5,
                   wet_mm: float = 0.1) -> Dict[str, float]:
    """Sums for the far-field monitor of the checkpoint rule: rain where confidence <
    far_conf and > near_conf, and wet pixels where confidence < far_conf."""
    rain_mm = torch.expm1(rain_logmm.detach().float().clamp(min=0.0))
    far = confidence < far_conf
    near = confidence > near_conf
    return {
        "far_sum":  float(rain_mm[far].sum()),
        "far_n":    int(far.sum()),
        "far_wet":  int((rain_mm[far] >= wet_mm).sum()),
        "near_sum": float(rain_mm[near].sum()),
        "near_n":   int(near.sum()),
    }


def far_near_metrics(acc: Dict[str, float]) -> Dict[str, float]:
    """far_near_ratio and far_wet from summed far_near_stats; NaN for an empty region."""
    nan = float("nan")
    far_mean = acc["far_sum"] / acc["far_n"] if acc["far_n"] else nan
    near_mean = acc["near_sum"] / acc["near_n"] if acc["near_n"] else nan
    return {
        "far_near_ratio": far_mean / near_mean if near_mean > 0 else nan,
        "far_wet":        acc["far_wet"] / acc["far_n"] if acc["far_n"] else nan,
    }


@dataclasses.dataclass
class BestStep:
    improved:       bool   # best RMSE improved, ignoring the guard (drives early stopping)
    save_best:      bool   # write fold{k}_best.ckpt
    save_unguarded: bool   # write fold{k}_best_unguarded.ckpt (only with a guard)


@dataclasses.dataclass
class BestTracker:
    """Best-checkpoint rule. Without a guard: best validation RMSE. With a guard,
    best.ckpt only takes epochs whose val far/near rain ratio reaches it; the plain
    best-RMSE epoch is tracked (and saved) separately."""
    guard:         Optional[float]
    min_delta:     float
    best_rmse:     float = float("inf")   # epoch saved as best.ckpt
    best_rmse_any: float = float("inf")   # best RMSE regardless of the guard

    def update(self, rmse: float, far_near_ratio: float) -> BestStep:
        improved = rmse < self.best_rmse_any - self.min_delta
        if improved:
            self.best_rmse_any = rmse
        if self.guard is None:
            if improved:
                self.best_rmse = rmse
            return BestStep(improved, improved, False)
        qualifies = math.isfinite(far_near_ratio) and far_near_ratio >= self.guard
        save_best = qualifies and rmse < self.best_rmse - self.min_delta
        if save_best:
            self.best_rmse = rmse
        return BestStep(improved, save_best, improved)


# ===========================================================================
# 6. evaluate_fold  -- held-out station metrics
# ===========================================================================

def evaluate_fold(
    model: "SSLRainNetG",
    val_loader,
    lcfg: LossConfig,
    stats: dict,
    fold: int,
    device,
    ema_state: Optional["_EMAState"] = None,
) -> dict:
    """Compute held-out gauge metrics for one spatial fold.

    Metrics computed at HOLDOUT stations only (never seen in training).
    All values converted to physical mm space via expm1(gauge_to_logmm(...)).

    Returns dict with keys:
        mgr_loss, rmse_mm, mae_mm, cc, bias_mm,
        csi_01, csi_1, csi_5, pod_1, far_1,
        n_samples, n_gauge_obs
    """
    model.eval()
    if ema_state is not None:
        ctx = ema_state.swap(model)
    else:
        from contextlib import nullcontext
        ctx = nullcontext()

    fold_mean = float(stats["gauge_log_mean_by_fold"][fold])
    fold_std  = float(stats["gauge_log_std_by_fold"][fold])

    all_pred_mm:     List[np.ndarray] = []
    all_pred_mm_bil: List[np.ndarray] = []
    all_tgt_mm:      List[np.ndarray] = []
    total_mgr_loss = 0.0
    n_batches = 0
    gen = torch.Generator().manual_seed(0)
    far_acc = {"far_sum": 0.0, "far_n": 0, "far_wet": 0, "near_sum": 0.0, "near_n": 0}

    # Lat/lon grid bounds for bilinear sampling (from model buffers)
    import torch.nn.functional as _F
    lat_max = float(model._lat_max)
    lat_min = float(model._lat_min)
    lon_min = float(model._lon_min)
    lon_max = float(model._lon_max)

    with ctx:
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) if hasattr(v, "to") else v
                         for k, v in batch.items()}

                # Val-mode masks: all eligible as input, holdout as target
                input_mask, target_mask = make_mgr_masks(
                    batch["gauge_avail"], batch["gauge_holdout"],
                    mode="val", supply_frac=lcfg.supply_frac, generator=gen,
                )

                gauge_val_input = batch["gauge_val"] * input_mask.float()
                out = model(
                    batch["x_him"], batch["x_dem"], batch["x_gpm"],
                    batch["gauge_latlon"], gauge_val_input, input_mask,
                )

                # MGR loss (scalar, logged for monitoring)
                total, terms = compute_joint_loss(
                    out, batch, input_mask, target_mask, lcfg, stats, fold,
                )
                total_mgr_loss += terms["mgr"]
                n_batches += 1
                # Far-field monitor for the checkpoint rule, every batch
                for _k, _v in far_near_stats(out["rain"], out["gauge_map"][:, 1:2]).items():
                    far_acc[_k] += _v

                # Sample predictions and targets at holdout gauge positions
                rain_pred = out["rain"]  # (B, 1, H, W) log1p(mm) space
                pred_logmm = sample_at_gauges(rain_pred, batch["gauge_pos"])  # (B, N)

                # Bilinear sampling at exact gauge lat/lon (fair gridded eval)
                B_, _, H_, W_ = rain_pred.shape
                field_mm_bil = torch.expm1(rain_pred.clamp(min=0.0))
                lat_ = batch["gauge_latlon"][..., 0]
                lon_ = batch["gauge_latlon"][..., 1]
                fr = (lat_max - lat_) / (lat_max - lat_min) * (H_ - 1)
                fc = (lon_ - lon_min) / (lon_max - lon_min) * (W_ - 1)
                gx = 2.0 * fc / (W_ - 1) - 1.0
                gy = 2.0 * fr / (H_ - 1) - 1.0
                bil_grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)  # (B,N,1,2)
                pred_mm_bil = _F.grid_sample(
                    field_mm_bil, bil_grid, mode="bilinear",
                    align_corners=True, padding_mode="border",
                ).squeeze(1).squeeze(-1).clamp(min=0.0)  # (B, N)

                # Target gauge values: logmm space
                tgt_norm = batch["gauge_val"]           # (B, N) z-scored-log
                tgt_logmm = gauge_to_logmm(tgt_norm, fold_mean, fold_std)  # (B, N)

                # Only evaluate at holdout positions with valid observations
                holdout = batch["gauge_holdout"]   # (B, N) bool
                avail   = batch["gauge_avail"]     # (B, N) bool
                eval_mask = holdout & avail        # (B, N)

                if eval_mask.sum() == 0:
                    continue

                # Convert to mm
                pred_mm = torch.expm1(pred_logmm.clamp(min=0.0))  # (B, N)
                tgt_mm  = torch.expm1(tgt_logmm.clamp(min=0.0))   # (B, N)

                all_pred_mm.append(pred_mm[eval_mask].detach().cpu().numpy())
                all_pred_mm_bil.append(pred_mm_bil[eval_mask].detach().cpu().numpy())
                all_tgt_mm.append(tgt_mm[eval_mask].detach().cpu().numpy())

    far_metrics = far_near_metrics(far_acc)

    if not all_pred_mm:
        return {
            **far_metrics,
            "mgr_loss": float(total_mgr_loss / max(n_batches, 1)),
            "r2": float("nan"), "rmse_mm": float("nan"), "mae_mm": float("nan"),
            "cc": float("nan"), "bias_mm": float("nan"),
            "csi_01": float("nan"), "csi_1": float("nan"), "csi_5": float("nan"),
            "pod_1": float("nan"), "far_1": float("nan"),
            "r2_bilinear": float("nan"), "rmse_mm_bilinear": float("nan"),
            "cc_bilinear": float("nan"),
            "n_samples": 0, "n_gauge_obs": 0,
        }

    p = np.concatenate(all_pred_mm)
    t = np.concatenate(all_tgt_mm)

    def _csi(p_arr, t_arr, thr):
        tp = np.sum((p_arr >= thr) & (t_arr >= thr))
        fp = np.sum((p_arr >= thr) & (t_arr <  thr))
        fn = np.sum((p_arr <  thr) & (t_arr >= thr))
        denom = tp + fp + fn
        return float(tp / denom) if denom > 0 else float("nan")

    def _pod(p_arr, t_arr, thr):
        tp  = np.sum((p_arr >= thr) & (t_arr >= thr))
        fn  = np.sum((p_arr <  thr) & (t_arr >= thr))
        return float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")

    def _far(p_arr, t_arr, thr):
        tp  = np.sum((p_arr >= thr) & (t_arr >= thr))
        fp  = np.sum((p_arr >= thr) & (t_arr <  thr))
        return float(fp / (tp + fp)) if (tp + fp) > 0 else float("nan")

    pb = np.concatenate(all_pred_mm_bil) if all_pred_mm_bil else p

    def _r2(p_arr: np.ndarray, t_arr: np.ndarray) -> float:
        if len(p_arr) < 2:
            return float("nan")
        ss_res = float(np.sum((p_arr - t_arr) ** 2))
        ss_tot = float(np.sum((t_arr - t_arr.mean()) ** 2))
        return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    def _cc(p_arr: np.ndarray, t_arr: np.ndarray) -> float:
        with np.errstate(invalid="ignore"):
            c = float(np.corrcoef(p_arr, t_arr)[0, 1]) if len(p_arr) > 1 else float("nan")
        return c if np.isfinite(c) else float("nan")

    return {
        **far_metrics,
        "mgr_loss":        float(total_mgr_loss / max(n_batches, 1)),
        "r2":              _r2(p, t),
        "rmse_mm":         float(np.sqrt(np.mean((p - t) ** 2))),
        "mae_mm":          float(np.mean(np.abs(p - t))),
        "cc":              _cc(p, t),
        "bias_mm":         float(np.mean(p - t)),
        "csi_01":          _csi(p, t, 0.1),
        "csi_1":           _csi(p, t, 1.0),
        "csi_5":           _csi(p, t, 5.0),
        "pod_1":           _pod(p, t, 1.0),
        "far_1":           _far(p, t, 1.0),
        "r2_bilinear":     _r2(pb, t),
        "rmse_mm_bilinear": float(np.sqrt(np.mean((pb - t) ** 2))),
        "cc_bilinear":     _cc(pb, t),
        "n_samples":       int(n_batches),
        "n_gauge_obs":     int(len(p)),
    }


# ===========================================================================
# 7. Full per-fold training loop
# ===========================================================================

def run_fold_training_g(
    cfg:            GColabConfig,
    fold:           int,
    stats:          dict,
    month_data:     dict,
    gauge_idx:      dict,
    dem:            np.ndarray,
    fold_assignment:dict,
    tag:            str,
    out_dir:        str,
) -> dict:
    """Train one spatial fold of SSL-RainNet-G (resumable).

    Saves:
      {out_dir}/fold{fold}_best.ckpt
      {out_dir}/fold{fold}_last.ckpt
      {out_dir}/fold{fold}_log.jsonl

    Returns a summary dict with the best validation metrics.
    """
    if not _TORCH_OK:
        raise RuntimeError("PyTorch required for training.")

    device = DEVICE or torch.device("cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_ckpt = out_dir / f"fold{fold}_best.ckpt"
    unguarded_ckpt = out_dir / f"fold{fold}_best_unguarded.ckpt"
    last_ckpt = out_dir / f"fold{fold}_last.ckpt"
    log_path  = out_dir / f"fold{fold}_log.jsonl"

    # Build data loaders. Wet/heavy oversampling weights are computed from this run's
    # own training samples, so they always match the selected months and fold.
    train_loader, val_loader = build_fold_loaders(
        cfg, fold, stats, month_data, gauge_idx, dem, fold_assignment,
        sample_weights=None,
    )
    sample_weights = compute_sample_weights(train_loader.dataset)
    train_loader, val_loader = build_fold_loaders(
        cfg, fold, stats, month_data, gauge_idx, dem, fold_assignment,
        sample_weights=sample_weights,
    )

    # Build model
    mcfg = _make_mcfg(cfg, stats=stats, fold=fold)
    model = build_model(mcfg, grid_coords_path=cfg.GRID_COORDS_PATH).to(device)
    lcfg  = _make_lcfg(cfg)

    # AdamW optimizer -- two param groups: frozen encoder + trainable rest
    all_params = list(model.named_parameters())
    encoder_params = [p for n, p in all_params
                      if any(n.startswith(pf) for pf in FREEZE_PREFIXES)
                      and not any(n.startswith(pf) for pf in HARD_FREEZE_PREFIXES)]
    stage_params   = [p for n, p in all_params if n.startswith("output_stage.")]
    other_params   = [p for n, p in all_params
                      if not any(n.startswith(pf) for pf in FREEZE_PREFIXES)
                      and not n.startswith("output_stage.")]

    # Start with encoder frozen
    for p in encoder_params:
        p.requires_grad_(False)
    # Permanently freeze HARD_FREEZE_PREFIXES (fusion.*) — never gets gradients
    for n, p in all_params:
        if any(n.startswith(pf) for pf in HARD_FREEZE_PREFIXES):
            p.requires_grad_(False)

    groups = [{"params": other_params, "lr": cfg.LR, "initial_lr": cfg.LR}]
    if stage_params:                     # own group, never frozen; the encoder group comes last
        groups.append({"params": stage_params, "lr": cfg.STAGE_LR, "initial_lr": cfg.STAGE_LR,
                       "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.WEIGHT_DECAY)

    total_epochs = cfg.FROZEN_WARMUP_EPOCHS + cfg.EPOCHS
    # Warmup + cosine scheduler (applied after frozen period)
    def _lr_lambda(epoch_idx: int) -> float:
        # epoch_idx is relative to unfreezing (0 = first epoch after thaw)
        if epoch_idx < cfg.WARMUP_EPOCHS:
            return float(epoch_idx + 1) / float(max(cfg.WARMUP_EPOCHS, 1))
        # Cosine decay
        progress = (epoch_idx - cfg.WARMUP_EPOCHS) / max(
            cfg.EPOCHS - cfg.WARMUP_EPOCHS, 1
        )
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    post_thaw_sched: Optional[LambdaLR] = None  # created after thaw

    scaler = torch.amp.GradScaler('cuda', enabled=cfg.AMP)  # type: ignore
    ema    = _EMAState(model, cfg.EMA_DECAY)
    gen    = torch.Generator().manual_seed(cfg.SEED + fold)

    best_mgr         = float("inf")
    tracker          = BestTracker(cfg.BEST_FAR_RATIO_MIN, cfg.MIN_DELTA_RMSE)
    best_val_metrics: dict = {}
    best_val_metrics_any: dict = {}
    patience_ct      = 0
    start_epoch      = 0
    rng_state        = None

    # --- Resume ---
    ckpt = try_resume(last_ckpt)
    if ckpt is not None:
        check_data_config(ckpt, cfg, stats)   # refuse to continue in other IMERG units
        check_resume_config(ckpt, cfg)   # refuse a silent switch of objective/floor
        model.load_state_dict(ckpt["model"], strict=False)
        # Encoder param group and scheduler must be rebuilt BEFORE loading the
        # optimizer state dict. The checkpoint was saved after epoch-5 unfreeze
        # (2 groups: other + encoder). Loading a 2-group state into a 1-group
        # optimizer raises "different number of parameter groups".
        # Scheduler is created here so its base_lrs are captured from the
        # freshly-initialised groups (cfg.LR / cfg.LR*0.1); load_state_dict
        # then overwrites the actual lr values with the saved checkpoint lrs.
        if ckpt.get("encoder_unfrozen"):
            for p in encoder_params:
                p.requires_grad_(True)
            optimizer.add_param_group(
                {"params": encoder_params, "lr": cfg.LR * 0.1}
            )
            # PyTorch requires initial_lr in every param group when
            # last_epoch >= 0 (resuming mid-schedule).
            optimizer.param_groups[0]["initial_lr"] = cfg.LR
            optimizer.param_groups[-1]["initial_lr"] = cfg.LR * 0.1      # encoder group is last
            _resume_thaw_epoch = (ckpt.get("epoch", 0) + 1) - cfg.FROZEN_WARMUP_EPOCHS
            post_thaw_sched = LambdaLR(
                optimizer,
                lr_lambda=[_lr_lambda] * len(optimizer.param_groups),
                last_epoch=_resume_thaw_epoch - 1,
            )
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        ema = _EMAState.from_state_dict(model, ckpt["ema"])
        # try_resume uses map_location="cpu"; ema.update() and optimizer.step()
        # both fail on mixed-device tensors, so move shadows + optimizer state
        # to the model's device after load.
        for _n in list(ema.shadow.keys()):
            ema.shadow[_n] = ema.shadow[_n].to(device)
        for _state in optimizer.state.values():
            for _k, _v in _state.items():
                if hasattr(_v, "to"):
                    _state[_k] = _v.to(device)
        best_mgr         = ckpt.get("best_mgr", float("inf"))
        tracker.best_rmse     = ckpt.get("best_rmse", float("inf"))
        tracker.best_rmse_any = ckpt.get("best_rmse_any", tracker.best_rmse)
        best_val_metrics = ckpt.get("best_val_metrics", {})
        best_val_metrics_any = ckpt.get("best_val_metrics_any", {})
        patience_ct      = ckpt.get("patience_ct", 0)
        start_epoch      = ckpt.get("epoch", 0) + 1
        rng_state        = ckpt.get("rng_state")
        if rng_state is not None:
            restore_rng(rng_state)
        print(f"[fold {fold}] resumed from epoch {start_epoch}")
    else:
        print(f"[fold {fold}] starting fresh ({total_epochs} total epochs)")

    encoder_unfrozen = ckpt.get("encoder_unfrozen", False) if ckpt else False

    # ---------- Training loop ----------
    for epoch in range(start_epoch, total_epochs):
        # Unfreeze encoder after FROZEN_WARMUP_EPOCHS
        if epoch == cfg.FROZEN_WARMUP_EPOCHS and not encoder_unfrozen:
            for p in encoder_params:
                p.requires_grad_(True)
            optimizer.add_param_group(
                {"params": encoder_params, "lr": cfg.LR * 0.1}
            )
            post_thaw_sched = LambdaLR(
                optimizer,
                lr_lambda=[_lr_lambda] * len(optimizer.param_groups),
            )
            encoder_unfrozen = True
            print(f"[fold {fold}] epoch {epoch}: encoder unfrozen")

        # ----- train one epoch -----
        model.train()
        train_terms: Dict[str, float] = {"total": 0.0, "mgr": 0.0, "anchor": 0.0, "smooth": 0.0}
        n_train = 0
        for batch in train_loader:
            batch = {k: v.to(device) if hasattr(v, "to") else v
                     for k, v in batch.items()}
            terms = train_step(
                model, batch, optimizer, scaler, lcfg, stats, fold,
                generator=gen, amp=cfg.AMP,
            )
            for k in train_terms:
                if k in terms:
                    train_terms[k] += terms[k]
            ema.update(model)
            n_train += 1

        if n_train > 0:
            for k in train_terms:
                train_terms[k] /= n_train

        # Step LR scheduler after optimizer updates (must come after optimizer.step())
        if post_thaw_sched is not None:
            post_thaw_sched.step()

        # ----- val one epoch -----
        val_metrics: dict = {}
        if val_loader is not None:
            val_metrics = evaluate_fold(
                model, val_loader, lcfg, stats, fold, device, ema_state=ema,
            )

        mgr_now  = val_metrics.get("mgr_loss", train_terms["mgr"])
        rmse_now = val_metrics.get("rmse_mm", float("inf"))

        # Early stopping on BOTH metrics: keep training while EITHER val_mgr or
        # val_rmse still improves; stop only when NEITHER has improved for
        # PATIENCE epochs. The saved "best" checkpoint tracks val_rmse_mm — the
        # metric we report — because val_mgr includes anchor/smooth regularisation
        # and can pick a smoother-but-less-accurate epoch. With BEST_FAR_RATIO_MIN set, best.ckpt only takes epochs whose val
        # far/near rain ratio reaches it; the plain best-RMSE epoch is kept as
        # fold{k}_best_unguarded.ckpt.
        improved_mgr = mgr_now < best_mgr - cfg.MIN_DELTA
        if improved_mgr:
            best_mgr = mgr_now
        step = tracker.update(rmse_now, val_metrics.get("far_near_ratio", float("nan")))
        if step.save_best or step.save_unguarded:
            # Save with EMA weights, inside the swap
            with ema.swap(model):
                state = {
                    "model":        model.state_dict(),
                    "val_metrics":  val_metrics,
                    "epoch":        epoch,
                    "fold":         fold,
                    "tag":          tag,
                    "model_config": model_config_dict(cfg),
                    "data_config":  data_config_dict(cfg, stats),
                }
                if step.save_best:
                    save_checkpoint_atomic(best_ckpt, state)
                if step.save_unguarded:
                    save_checkpoint_atomic(unguarded_ckpt, state)
        if step.save_best:
            best_val_metrics = dict(val_metrics)
        if step.save_unguarded:
            best_val_metrics_any = dict(val_metrics)
        patience_ct = 0 if (improved_mgr or step.improved) else patience_ct + 1

        # Log row
        row = {
            "epoch": epoch, "fold": fold, "tag": tag,
            **{f"train_{k}": v for k, v in train_terms.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
            "best_mgr": best_mgr,
            "patience": patience_ct,
            "lr": optimizer.param_groups[0]["lr"],
        }
        if getattr(model, "output_stage", None) is not None:
            row.update({f"stage_{n}": float(t) for n, t in model.output_stage.values().items()})
        append_log(log_path, row)
        print(
            f"  fold {fold} epoch {epoch:3d}  "
            f"train_mgr={train_terms['mgr']:.4f}  "
            f"val_mgr={val_metrics.get('mgr_loss', float('nan')):.4f}  "
            f"val_rmse={val_metrics.get('rmse_mm', float('nan')):.3f} mm  "
            f"val_far/near={val_metrics.get('far_near_ratio', float('nan')):.2f}  "
            f"pat={patience_ct}/{cfg.PATIENCE}"
        )

        # Save last checkpoint
        save_checkpoint_atomic(last_ckpt, {
            "model":            model.state_dict(),
            "ema":              ema.state_dict(),
            "optimizer":        optimizer.state_dict(),
            "scaler":           scaler.state_dict(),
            "epoch":            epoch,
            "fold":             fold,
            "tag":              tag,
            "best_mgr":         best_mgr,
            "best_rmse":        tracker.best_rmse,
            "best_rmse_any":    tracker.best_rmse_any,
            "best_val_metrics": best_val_metrics,
            "best_val_metrics_any": best_val_metrics_any,
            "model_config":     model_config_dict(cfg),
            "run_config":       run_config_dict(cfg),
            "data_config":      data_config_dict(cfg, stats),
            "patience_ct":      patience_ct,
            "encoder_unfrozen": encoder_unfrozen,
            "rng_state":        capture_rng(),
        })

        if patience_ct >= cfg.PATIENCE:
            print(f"  [fold {fold}] early stop at epoch {epoch}")
            break

    if tracker.guard is not None and not math.isfinite(tracker.best_rmse):
        msg = (f"[fold {fold}] WARNING: no epoch reached val far/near ratio >= "
               f"{tracker.guard}; best.ckpt = the best-RMSE epoch without the guard")
        print(msg)
        append_log(log_path, {"fold": fold, "tag": tag, "warning": msg})
        if unguarded_ckpt.exists():
            shutil.copyfile(unguarded_ckpt, best_ckpt)
        best_val_metrics = best_val_metrics_any

    print(f"[fold {fold}] done. best_mgr={best_mgr:.4f}")
    return {"fold": fold, "best_mgr": best_mgr, **best_val_metrics}


# ===========================================================================
# 8. IDW baseline
# ===========================================================================

def baseline_idw(
    supplied_latlons: np.ndarray,   # (M, 2) float32 lat/lon of supplied gauges
    supplied_vals_mm: np.ndarray,   # (M,)   float32 mm values
    query_latlons:    np.ndarray,   # (Q, 2) float32 lat/lon of holdout gauges
    power:            float = 2.0,
    eps:              float = 1e-6,
) -> np.ndarray:
    """Inverse-Distance-Weighting interpolation.

    Returns (Q,) float32 predicted mm at query positions.
    Falls back to nearest-neighbour when M < 2.
    """
    if len(supplied_vals_mm) == 0:
        return np.zeros(len(query_latlons), dtype=np.float32)

    lat_s, lon_s = supplied_latlons[:, 0], supplied_latlons[:, 1]
    lat_q, lon_q = query_latlons[:, 0], query_latlons[:, 1]

    # Great-circle distance (approx): degrees -> km
    dlat = lat_q[:, None] - lat_s[None, :]   # (Q, M)
    dlon = (lon_q[:, None] - lon_s[None, :]) * np.cos(np.radians(lat_q[:, None]))
    dist_km = np.sqrt(dlat**2 + dlon**2) * 111.0 + eps

    weights = 1.0 / (dist_km ** power)
    weights = weights / weights.sum(axis=1, keepdims=True)
    return (weights @ supplied_vals_mm).astype(np.float32)
