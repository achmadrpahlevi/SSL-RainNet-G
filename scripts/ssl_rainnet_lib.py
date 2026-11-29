# =============================================================================
# ssl_rainnet_lib.py — Shared library for SSL-RainNet notebooks
# =============================================================================
# Imported by all split notebooks via:
#   import importlib, ssl_rainnet_lib as _lib
#   importlib.reload(_lib)
#   from ssl_rainnet_lib import *
#   cfg, DEVICE = _lib.init(cfg)   # sets module-level globals functions use
# =============================================================================

import os, sys, gc, time, math, random, json, shutil, zipfile, copy
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm.auto import tqdm

# Silence DataLoader worker-cleanup AssertionError (cosmetic only)
import warnings as _warnings
_default_unraisable = sys.unraisablehook
def _filtered_unraisable(unraisable):
    obj  = getattr(unraisable, 'object', None)
    name = getattr(obj, '__qualname__', '') or repr(obj)
    exc  = getattr(unraisable, 'exc_type', None)
    if '_MultiProcessingDataLoaderIter.__del__' in name and exc is AssertionError:
        return
    _default_unraisable(unraisable)
sys.unraisablehook = _filtered_unraisable
_warnings.filterwarnings('ignore', category=ResourceWarning,
                         module=r'torch\.utils\.data.*')

# =============================================================================
# Config
# =============================================================================
@dataclass
class Config:
    # Data paths — adjust to your Drive layout
    HIMAWARI_DIR: str = '/content/drive/MyDrive/RainfallEstimation/Dataset/Himawari'
    GPM_DIR:      str = '/content/drive/MyDrive/RainfallEstimation/Dataset/GPM'
    DEM_PATH:     str = '/content/drive/MyDrive/RainfallEstimation/Dataset/DEM/DEM_NZ_2km.npz'
    CHECKPOINT_DIR: str = '/content/drive/MyDrive/RainfallEstimation/checkpoints'
    # Use 'auto' on Colab so the separate local-scratch disk is preferred.
    # Set an explicit path if your runtime exposes local scratch somewhere else.
    SCRATCH_DIR: str = 'auto'
    SCRATCH_NAME: str = 'rainnet_scratch'
    LOCAL_SCRATCH_CANDIDATES: Tuple[str, ...] = field(default_factory=lambda: (
        '/mnt/localssd',
        '/mnt/local-ssd',
        '/mnt/disks/localssd',
        '/mnt/disks/local-ssd',
        '/content/local-scratch',
        '/content/local_scratch',
        '/local-scratch',
        '/local_scratch',
        '/tmp',
    ))
    PREPARED_SUBDIR: str = 'prepared'
    DELETE_STAGED_NPZ_ON_CLOSE: bool = False
    DELETE_PREPARED_MMAP_ON_CLOSE: bool = True
    DELETE_STAGED_NPZ_AFTER_PREPARE: bool = True
    V42_STAGE_B_MAX_EPOCHS: int = 16
    V42_STAGE_B_PATIENCE: int = 4
    V42_STAGE_B_MIN_DELTA: float = 0.002
    V42_VAL_EVAL_N: int = 1024
    V42_VAL_PIXELS_PER_BATCH: int = 200000
    V42_BALANCED_CDF_MATCH_W: float = 0.10
    V42_BALANCED_HEAVY_RAIN_W: float = 1.70
    V42_BALANCED_FALSE_RAIN_W: float = 0.35
    V42_VAL_FAR1_W: float = 3.00
    V42_VAL_BIAS_OVER_W: float = 2.00
    V42_VAL_BIAS_SOFT_LIMIT: float = 0.10
    V42_GATE_POS_WEIGHT_CAP: float = 6.00
    V42_GATE_NONRAIN_W: float = 1.20
    V42_GATE_HEAVY_W: float = 1.50
    V42_GATE_NIGHT_FP_W: float = 1.20
    V42_REG_GATE_PASS_THR: float = 0.62
    V42_INFER_GATE_GAMMA: float = 1.70
    V42_INFER_GATE_MIN_DAY: float = 0.58
    V42_INFER_GATE_MIN_NIGHT: float = 0.68
    # Which full-run checkpoint to use for the final val/test printout.
    # "best" follows validation score; "last" keeps the completed Stage-B
    # extreme-rain operating point.
    FULL_RUN_EVAL_CHECKPOINT: str = 'best'
    FULL_RUN_WRITE_EVAL_CACHE: bool = True
    FULL_RUN_EVAL_CACHE_NUM_WORKERS: int = 1
    FULL_RUN_EVAL_CACHE_BATCH: int = 80
    FULL_RUN_EVAL_CACHE_OVERWRITE: bool = False

    # Model / input shape — scaled for A100 80 GB
    PATCH: int = 160
    STRIDE: int = 96
    T: int = 3
    CHANNELS_HIM: int = 6
    CHANNELS_DEM: int = 4
    CONVLSTM_HIDDEN: int = 96
    RESUNET_BASE: int = 96

    # Training
    BATCH: int = 80
    GRAD_ACCUM: int = 1
    LR: float = 1e-4
    WEIGHT_DECAY: float = 1e-5
    WARMUP_EPOCHS: int = 5
    EPOCHS_PER_PHASE: int = 20
    EARLY_STOP_PATIENCE: int = 5
    INPAINT_PROB: float = 0.8
    INPAINT_BLOCK: int = 48
    AMP: bool = True
    NUM_WORKERS: int = 4
    SEED: int = 42
    EVAL_MAX_SAMPLES: int = 1000
    MODEL_BASELINE_BASE: int = 48
    MODEL_BASELINE_BATCH: int = 32
    MODEL_BASELINE_EPOCHS: int = 6
    MODEL_BASELINE_EPOCHS_PER_PHASE: int = 6
    MODEL_BASELINE_PATIENCE: int = 3
    MODEL_BASELINE_LR: float = 1e-4
    MODEL_BASELINE_WEIGHT_DECAY: float = 1e-5
    MODEL_BASELINE_VAL_PATCHES: int = 768
    MODEL_BASELINE_TEST_PATCHES: int = 2048
    MODEL_BASELINE_EVAL_BATCH: int = 64
    MODEL_BASELINE_MAX_TRAIN_BATCHES: int = 0
    MODEL_BASELINE_AGG_FACTOR: int = 5
    MODEL_BASELINE_INCLUDE_DEM: bool = True

    # Ablation toggles (all True = full architecture)
    USE_CONVLSTM:      bool = True
    USE_DEM:           bool = True
    USE_DEM_ATTENTION: bool = True

    SWEEP_MODE: Optional[str] = None

    YEAR: int = 2025
    TRAIN_PHASES: Tuple[Tuple[int, ...], ...] = field(
        default_factory=lambda: ((2, 3), (4, 5), (6, 8), (9, 10), (11, 12))
    )
    HELDOUT_MONTHS: Tuple[int, ...] = (1, 7)

# =============================================================================
# Module-level runtime globals (set by init(); functions reference these)
# =============================================================================
cfg = Config()
DEVICE = torch.device('cpu')
ON_COLAB = False
LAST_CKPT = ''
BEST_CKPT = ''
STATS_PATH = ''
TRAIN_LOG = ''
PARTIAL_STATS_PATH = ''

def _free_space_gb(path):
    try:
        st = os.statvfs(str(path))
        return st.f_bavail * st.f_frsize / 1e9
    except Exception:
        return 0.0

def _is_writable_dir(path, create=False):
    path = Path(path)
    try:
        if create:
            path.mkdir(parents=True, exist_ok=True)
        elif not path.is_dir():
            return False
        probe = path / '.rainnet_write_test'
        with open(probe, 'w', encoding='utf-8') as f:
            f.write('ok')
        probe.unlink(missing_ok=True)
        return True
    except Exception:
        return False

def _resolve_scratch_dir(config):
    requested = str(getattr(config, 'SCRATCH_DIR', 'auto') or 'auto')
    scratch_name = str(getattr(config, 'SCRATCH_NAME', 'rainnet_scratch'))
    if requested.lower() not in ('auto', 'local-scratch', 'local_scratch'):
        path = Path(requested)
        path.mkdir(parents=True, exist_ok=True)
        return path

    mounted_candidates = []
    try:
        with open('/proc/mounts', 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.split()
                if len(parts) < 2:
                    continue
                mount_path = parts[1].replace('\\040', ' ')
                low = mount_path.lower()
                if any(tok in low for tok in ('localssd', 'local-ssd', 'local_scratch', 'local-scratch')):
                    mounted_candidates.append(mount_path)
    except Exception:
        pass

    env_candidates = [
        os.environ.get('COLAB_LOCAL_SCRATCH'),
        os.environ.get('LOCAL_SCRATCH'),
        os.environ.get('TMPDIR'),
    ]
    configured_candidates = list(getattr(config, 'LOCAL_SCRATCH_CANDIDATES', ()))
    candidates = []
    for raw in mounted_candidates + env_candidates + configured_candidates:
        if raw and raw not in candidates:
            candidates.append(raw)

    usable = []
    for raw in candidates:
        root = Path(raw)
        if _is_writable_dir(root, create=False):
            usable.append((raw == '/tmp', _free_space_gb(root), root))

    if usable:
        usable.sort(key=lambda item: (item[0], -item[1]))
        root = usable[0][2]
    else:
        root = Path('/tmp')
        root.mkdir(parents=True, exist_ok=True)

    scratch_dir = root / scratch_name
    scratch_dir.mkdir(parents=True, exist_ok=True)
    return scratch_dir

def init(config=None):
    """Call from each notebook after importing to configure runtime globals.

    Returns (cfg, DEVICE) so the notebook can bind local aliases conveniently.
    All lib functions use the module-level globals set here.
    """
    global cfg, DEVICE, ON_COLAB, LAST_CKPT, BEST_CKPT, STATS_PATH, TRAIN_LOG, PARTIAL_STATS_PATH

    ON_COLAB = False
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        ON_COLAB = True
    except Exception:
        pass
    print('Colab mode:', ON_COLAB)

    if config is not None:
        cfg = config

    cfg.SCRATCH_DIR = str(_resolve_scratch_dir(cfg))
    print(f'Scratch dir: {cfg.SCRATCH_DIR}  '
          f'({ _free_space_gb(Path(cfg.SCRATCH_DIR).parent):.1f} GB free on parent)')

    Path(cfg.CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
    LAST_CKPT          = str(Path(cfg.CHECKPOINT_DIR) / 'last.ckpt')
    BEST_CKPT          = str(Path(cfg.CHECKPOINT_DIR) / 'best.ckpt')
    STATS_PATH         = str(Path(cfg.CHECKPOINT_DIR) / 'norm_stats.npz')
    TRAIN_LOG          = str(Path(cfg.CHECKPOINT_DIR) / 'train_log.jsonl')
    PARTIAL_STATS_PATH = STATS_PATH.replace('.npz', '_partial.npz')

    random.seed(cfg.SEED)
    np.random.seed(cfg.SEED)
    torch.manual_seed(cfg.SEED)

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.SEED)

    print('Device:', DEVICE)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f'GPU: {props.name}  |  VRAM: {props.total_memory/1e9:.1f} GB')

    return cfg, DEVICE

def _sync_runtime_globals(config=None, label='runtime'):
    """Refresh module globals after importlib.reload() or direct entrypoint calls."""
    global cfg, DEVICE, ON_COLAB

    if config is not None:
        cfg = config

    try:
        import google.colab  # noqa: F401
        ON_COLAB = True
    except Exception:
        ON_COLAB = False

    random.seed(getattr(cfg, 'SEED', 42))
    np.random.seed(getattr(cfg, 'SEED', 42))
    torch.manual_seed(getattr(cfg, 'SEED', 42))

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(getattr(cfg, 'SEED', 42))
        props = torch.cuda.get_device_properties(0)
        print(f'[{label}] Device: {DEVICE}  '
              f'GPU: {props.name}  |  VRAM: {props.total_memory/1e9:.1f} GB')
    else:
        print(f'[{label}] Device: {DEVICE}  WARNING: CUDA is not available')
    return cfg, DEVICE

# =============================================================================
# Normalization stats (Welford streaming, crash-resumable)
# =============================================================================
def welford_update(count, mean, M2, vals):
    n = vals.size
    if n == 0:
        return count, mean, M2
    new_count = count + n
    delta = vals - mean
    mean = mean + delta.sum() / new_count
    delta2 = vals - mean
    M2 = M2 + float((delta * delta2).sum())
    return new_count, float(mean), float(M2)

def _save_partial(path, him_count, him_mean, him_M2,
                  imerg_count, imerg_mean, imerg_M2, months_done):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = path + '.tmp.npz'
    np.savez(tmp,
             him_count=him_count, him_mean=him_mean, him_M2=him_M2,
             imerg_count=np.array([imerg_count]),
             imerg_mean=np.array([imerg_mean]),
             imerg_M2=np.array([imerg_M2]),
             months_done=np.array(months_done, dtype=np.int32))
    os.replace(tmp, path)

def _load_partial(path, Cin):
    if not os.path.exists(path):
        return None
    try:
        z = np.load(path)
        return (z['him_count'].astype(np.float64),
                z['him_mean'].astype(np.float64),
                z['him_M2'].astype(np.float64),
                float(z['imerg_count'][0]),
                float(z['imerg_mean'][0]),
                float(z['imerg_M2'][0]),
                list(z['months_done']))
    except Exception as e:
        print(f'[_load_partial] corrupted file at {path}: {e}; starting fresh')
        try: os.remove(path)
        except: pass
        return None

def compute_stats(config):
    """Compute/load Welford normalization stats. Uses module-level STATS_PATH."""
    Path(STATS_PATH).parent.mkdir(parents=True, exist_ok=True)
    if os.path.exists(STATS_PATH):
        print('[stats] loading cached:', STATS_PATH)
        z = np.load(STATS_PATH)
        return {k: z[k] for k in z.files}

    Cin = config.CHANNELS_HIM
    train_months = sorted({m for ph in config.TRAIN_PHASES for m in ph})

    partial = None
    try:
        partial = _load_partial(PARTIAL_STATS_PATH, Cin)
    except Exception as e:
        print(f'[stats] warning: partial file corrupted ({e}), starting fresh')

    if partial is not None:
        him_count, him_mean, him_M2, imerg_count, imerg_mean, imerg_M2, months_done = partial
        remaining = [m for m in train_months if m not in months_done]
        print(f'[stats] resuming — already done: {months_done}, remaining: {remaining}')
    else:
        him_count = np.zeros(Cin, dtype=np.float64)
        him_mean  = np.zeros(Cin, dtype=np.float64)
        him_M2    = np.zeros(Cin, dtype=np.float64)
        imerg_count, imerg_mean, imerg_M2 = 0.0, 0.0, 0.0
        months_done = []
        remaining = train_months
        print('[stats] starting fresh — months:', remaining)

    for m in remaining:
        print(f'  [month {m:02d}] prepare true-mmap stats data ...')
        month_info = stage_data_to_scratch([m], config)[int(m)]
        md = open_monthly_mmap(month_info['him_prepared'], month_info['gpm_prepared'])
        try:
            print(f'  [month {m:02d}] Himawari ...')
            X = md['X_him']; mask = md['mask_him']
            valid_idx = np.where(mask.astype(bool))[0]
            step = max(1, len(valid_idx) // 150)
            for t in tqdm(valid_idx[::step], leave=False, desc=f'him {m:02d}'):
                frame = np.asarray(X[t], dtype=np.float32)
                for c in range(Cin):
                    vals = frame[..., c].ravel()
                    vals = vals[np.isfinite(vals)]
                    if vals.size == 0:
                        continue
                    him_count[c], him_mean[c], him_M2[c] = welford_update(
                        him_count[c], him_mean[c], him_M2[c], vals)

            print(f'  [month {m:02d}] GPM ...')
            Xg = md['X_gpm']; maskg = md['mask_gpm']
            valid_idx_g = np.where(maskg.astype(bool))[0]
            step_g = max(1, len(valid_idx_g) // 80)
            for t in tqdm(valid_idx_g[::step_g], leave=False, desc=f'gpm {m:02d}'):
                prec = np.asarray(Xg[t, ..., 0], dtype=np.float32)
                prec = prec[np.isfinite(prec)]
                prec = np.clip(prec, 0, None)
                prec = np.log1p(prec)
                imerg_count, imerg_mean, imerg_M2 = welford_update(
                    imerg_count, imerg_mean, imerg_M2, prec)
        finally:
            close_phase({int(m): md})

        months_done.append(m)
        _save_partial(PARTIAL_STATS_PATH,
                      him_count, him_mean, him_M2,
                      imerg_count, imerg_mean, imerg_M2,
                      months_done)
        print(f'  [month {m:02d}] saved ({len(months_done)}/{len(train_months)} done)')

    him_std   = np.sqrt(him_M2 / np.maximum(him_count - 1, 1))
    imerg_std = float(np.sqrt(imerg_M2 / max(imerg_count - 1, 1)))

    dem     = np.load(config.DEM_PATH)
    elev    = np.nan_to_num(dem['elevation'], nan=0.0).astype(np.float32)
    slope   = np.nan_to_num(dem['slope'],     nan=0.0).astype(np.float32)
    asp     = np.nan_to_num(dem['aspect'],    nan=0.0).astype(np.float32)
    dem_stack = np.stack([elev, slope, np.sin(asp), np.cos(asp)], axis=0)
    dem_mean  = dem_stack.reshape(4, -1).mean(axis=1)
    dem_std   = dem_stack.reshape(4, -1).std(axis=1) + 1e-6

    stats = dict(
        him_mean   = him_mean.astype(np.float32),
        him_std    = (him_std + 1e-6).astype(np.float32),
        imerg_mean = np.array([imerg_mean],       dtype=np.float32),
        imerg_std  = np.array([imerg_std + 1e-6], dtype=np.float32),
        dem_mean   = dem_mean.astype(np.float32),
        dem_std    = dem_std.astype(np.float32),
    )

    Path(STATS_PATH).parent.mkdir(parents=True, exist_ok=True)
    tmp = STATS_PATH + '.tmp.npz'
    np.savez(tmp, **stats)
    os.replace(tmp, STATS_PATH)
    print('[stats] final stats saved:', STATS_PATH)

    if os.path.exists(PARTIAL_STATS_PATH):
        os.remove(PARTIAL_STATS_PATH)
        print('[stats] partial file removed')

    return stats

# =============================================================================
# Dataset: phase-mmapped, patch-sampled, time-aligned
# =============================================================================
def prepare_npz_for_true_mmap(npz_path, prepared_dir, keys=('X', 'mask', 'time')):
    """Stream arrays out of an .npz zip into true .npy files for mmap.

    np.load(..., mmap_mode='r') cannot mmap arrays inside .npz archives. This
    helper extracts the internal .npy members without materializing them as
    arrays in RAM, then future loads can use real numpy.memmap objects.
    """
    npz_path = Path(npz_path)
    prepared_dir = Path(prepared_dir)
    prepared_dir.mkdir(parents=True, exist_ok=True)

    if not npz_path.exists():
        raise FileNotFoundError(f'[prepare] missing staged npz: {npz_path}')

    prepared = {}
    with zipfile.ZipFile(npz_path, 'r') as zf:
        names = set(zf.namelist())
        for key in keys:
            member = f'{key}.npy'
            if member not in names:
                raise KeyError(f'[prepare] {npz_path.name} has no {member}')

            info = zf.getinfo(member)
            dst = prepared_dir / member
            tmp = prepared_dir / (member + '.part')

            if dst.exists() and dst.stat().st_size == info.file_size:
                print(f'[prepare] reuse {dst}')
                prepared[key] = str(dst)
                continue

            if dst.exists():
                print(f'[prepare] remove stale {dst}')
                dst.unlink()
            if tmp.exists():
                tmp.unlink()

            print(f'[prepare] extract {npz_path.name}:{member} -> {dst}')
            with zf.open(info, 'r') as src, open(tmp, 'wb') as out:
                shutil.copyfileobj(src, out, length=16 * 1024 * 1024)

            tmp_size = tmp.stat().st_size
            if tmp_size != info.file_size:
                tmp.unlink(missing_ok=True)
                raise IOError(f'[prepare] extracted size mismatch for {dst}: '
                              f'expected={info.file_size}, got={tmp_size}')
            os.replace(str(tmp), str(dst))
            prepared[key] = str(dst)

    return prepared

def _prepared_month_dir(config, prefix, month):
    return (Path(config.SCRATCH_DIR) / getattr(config, 'PREPARED_SUBDIR', 'prepared')
            / f'{prefix}_{config.YEAR}_{int(month):02d}')

def _prepared_npy_ready(prepared_dir, keys=('X', 'mask', 'time')):
    prepared_dir = Path(prepared_dir)
    for key in keys:
        path = prepared_dir / f'{key}.npy'
        if not path.exists() or path.stat().st_size <= 0:
            return False
        arr = None
        try:
            arr = np.load(path, mmap_mode='r')
            if arr.shape is None:
                return False
        except Exception:
            return False
        finally:
            mmap_obj = getattr(arr, '_mmap', None)
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except Exception:
                    pass
    return True

def open_monthly_mmap(him_prepared_dir, gpm_prepared_dir):
    him_prepared_dir = Path(him_prepared_dir)
    gpm_prepared_dir = Path(gpm_prepared_dir)
    return {
        'X_him':     np.load(him_prepared_dir / 'X.npy', mmap_mode='r'),
        'mask_him':  np.load(him_prepared_dir / 'mask.npy', mmap_mode='r'),
        'time_him':  np.load(him_prepared_dir / 'time.npy', mmap_mode='r'),
        'X_gpm':     np.load(gpm_prepared_dir / 'X.npy', mmap_mode='r'),
        'mask_gpm':  np.load(gpm_prepared_dir / 'mask.npy', mmap_mode='r'),
        'time_gpm':  np.load(gpm_prepared_dir / 'time.npy', mmap_mode='r'),
        '_handles':  (),
        '_prepared_dirs': (str(him_prepared_dir), str(gpm_prepared_dir)),
    }

def stage_data_to_scratch(month_list, config):
    """Copy/reuse monthly NPZ files, then prepare true-NPY mmap files.

    Returns month -> paths for staged .npz files and prepared .npy directories.
    Existing staged .npz files with matching byte size are reused. Existing
    prepared .npy members with matching extracted size are reused.
    """
    scratch_dir = _resolve_scratch_dir(config)
    config.SCRATCH_DIR = str(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    staged = {}
    for m in month_list:
        him_src = Path(config.HIMAWARI_DIR) / f'Himawari_{config.YEAR}_{m:02d}.npz'
        gpm_src = Path(config.GPM_DIR) / f'GPM_{config.YEAR}_{m:02d}.npz'
        him_dst = scratch_dir / him_src.name
        gpm_dst = scratch_dir / gpm_src.name
        him_prepared = _prepared_month_dir(config, 'Himawari', m)
        gpm_prepared = _prepared_month_dir(config, 'GPM', m)
        staged[int(m)] = {
            'him_npz': str(him_dst),
            'gpm_npz': str(gpm_dst),
            'him_prepared': str(him_prepared),
            'gpm_prepared': str(gpm_prepared),
        }
        him_ready = _prepared_npy_ready(him_prepared)
        gpm_ready = _prepared_npy_ready(gpm_prepared)
        if him_ready and gpm_ready:
            print(f'[prepare] month {int(m):02d} already ready; skip npz staging')
            continue
        if not him_ready:
            jobs.append((him_src, him_dst))
        if not gpm_ready:
            jobs.append((gpm_src, gpm_dst))

    print(f'[scratch] staging {len(jobs)} files to {scratch_dir}')
    for src, dst in tqdm(jobs, desc='copy-to-scratch', leave=False):
        if dst.exists():
            if src.exists():
                src_size = src.stat().st_size
                if dst.stat().st_size == src_size:
                    print(f'[scratch] reuse {dst.name} ({src_size/1e9:.2f} GB)')
                    continue
            else:
                print(f'[scratch] reuse {dst.name} (source not checked)')
                continue
        if not src.exists():
            raise FileNotFoundError(f'[scratch] missing source file and no staged copy: {src}')
        src_size = src.stat().st_size
        if dst.exists():
            print(f'[scratch] remove stale/incomplete {dst.name}')
            dst.unlink()
        tmp = dst.with_suffix(dst.suffix + '.part')
        if tmp.exists():
            tmp.unlink()
        print(f'[scratch] copy {src.name} -> {dst}')
        shutil.copy(str(src), str(tmp))
        tmp_size = tmp.stat().st_size
        if tmp_size != src_size:
            tmp.unlink(missing_ok=True)
            raise IOError(f'[scratch] copy size mismatch for {src.name}: '
                          f'source={src_size}, copied={tmp_size}')
        os.replace(str(tmp), str(dst))

    print(f'[prepare] ensuring true mmap .npy files under '
          f'{scratch_dir / getattr(config, "PREPARED_SUBDIR", "prepared")}')
    for m in tqdm(list(month_list), desc='prepare-true-mmap', leave=False):
        info = staged[int(m)]
        if _prepared_npy_ready(info['him_prepared']):
            print(f'[prepare] reuse prepared Himawari month {int(m):02d}')
        else:
            prepare_npz_for_true_mmap(info['him_npz'], info['him_prepared'])
        if _prepared_npy_ready(info['gpm_prepared']):
            print(f'[prepare] reuse prepared GPM month {int(m):02d}')
        else:
            prepare_npz_for_true_mmap(info['gpm_npz'], info['gpm_prepared'])

        if getattr(config, 'DELETE_STAGED_NPZ_AFTER_PREPARE', False):
            for p in (info['him_npz'], info['gpm_npz']):
                path = Path(p)
                try:
                    if path.exists():
                        path.unlink()
                        print(f'[scratch] deleted staged npz after prepare: {path}')
                except Exception as e:
                    print(f'[scratch] warning: failed to delete {path}: {e}')

    return staged

def load_dem(config, stats):
    d = np.load(config.DEM_PATH)
    elev  = np.nan_to_num(d['elevation'], nan=0.0).astype(np.float32)
    slope = np.nan_to_num(d['slope'],     nan=0.0).astype(np.float32)
    asp   = np.nan_to_num(d['aspect'],    nan=0.0).astype(np.float32)
    stack = np.stack([elev, slope, np.sin(asp), np.cos(asp)], axis=0)
    mean  = stats['dem_mean'].reshape(4, 1, 1)
    std   = stats['dem_std'].reshape(4, 1, 1)
    return ((stack - mean) / std).astype(np.float32)

class SSLDataset(Dataset):
    def __init__(self, phase_data, dem, stats, config, training=True, deterministic_tiles=False):
        self.phase_data = phase_data
        self.dem = dem
        self.stats = stats
        self.cfg = config
        self.training = training
        self.deterministic_tiles = deterministic_tiles
        self.samples = self._build_index()
        self.H = self.W = 701
        self.tiles_y = (self.H - config.PATCH) // config.STRIDE + 1
        self.tiles_x = (self.W - config.PATCH) // config.STRIDE + 1

    def _build_index(self):
        config = self.cfg
        T = config.T
        samples = []
        for month, md in self.phase_data.items():
            tgpm = md['time_gpm'].astype('datetime64[m]')
            thim = md['time_him'].astype('datetime64[m]')
            mask_g = md['mask_gpm'].astype(bool)
            mask_h = md['mask_him'].astype(bool)
            for gi in range(len(tgpm)):
                if not mask_g[gi]:
                    continue
                t0 = tgpm[gi]
                want = np.array(
                    [t0 - np.timedelta64(10 * k, 'm') for k in range(T)][::-1]
                )
                idxs = np.searchsorted(thim, want)
                idxs = np.clip(idxs, 0, len(thim) - 1)
                dt = np.abs(thim[idxs] - want).astype('timedelta64[m]').astype(int)
                valid = (dt <= 1) & mask_h[idxs]
                if valid.sum() < T - 2:
                    continue
                samples.append((month, int(gi), tuple(int(i) for i in idxs),
                                tuple(bool(v) for v in valid)))
        print(f'[dataset] {len(samples)} valid GPM timestamps across '
              f'{len(self.phase_data)} months')
        return samples

    def __len__(self):
        if self.deterministic_tiles:
            return len(self.samples) * self.tiles_y * self.tiles_x
        return len(self.samples)

    def _get_origin(self, idx):
        config = self.cfg
        if self.deterministic_tiles:
            tiles_per = self.tiles_y * self.tiles_x
            sample_i = idx // tiles_per
            ti = idx % tiles_per
            ty, tx = ti // self.tiles_x, ti % self.tiles_x
            y = ty * config.STRIDE
            x = tx * config.STRIDE
        else:
            sample_i = idx
            y = np.random.randint(0, self.H - config.PATCH + 1)
            x = np.random.randint(0, self.W - config.PATCH + 1)
        return sample_i, y, x

    def __getitem__(self, idx):
        config = self.cfg
        P, T = config.PATCH, config.T
        sample_i, y, x = self._get_origin(idx)
        month, gi, him_idx, valid = self.samples[sample_i]
        md = self.phase_data[month]

        him_raw = np.zeros((T, P, P, config.CHANNELS_HIM), dtype=np.float32)
        for k, hi in enumerate(him_idx):
            if valid[k]:
                chunk = np.asarray(md['X_him'][hi, y:y+P, x:x+P, :], dtype=np.float32)
                him_raw[k] = np.nan_to_num(chunk, nan=0.0)
        hm = self.stats['him_mean'].reshape(1, 1, 1, -1)
        hs = self.stats['him_std'].reshape(1, 1, 1, -1)
        x_him = ((him_raw - hm) / hs).transpose(0, 3, 1, 2).astype(np.float32)

        imerg_raw = np.asarray(md['X_gpm'][gi, y:y+P, x:x+P, 0], dtype=np.float32)
        imerg_raw = np.nan_to_num(imerg_raw, nan=0.0)
        imerg_raw = np.clip(imerg_raw, 0, None)
        imerg_log = np.log1p(imerg_raw)
        x_imerg = ((imerg_log - self.stats['imerg_mean'][0])
                   / self.stats['imerg_std'][0])[None].astype(np.float32)

        x_dem = self.dem[:, y:y+P, x:x+P].copy()

        return {
            'x_him':    torch.from_numpy(x_him),
            'x_imerg':  torch.from_numpy(x_imerg),
            'x_dem':    torch.from_numpy(x_dem),
            'mask_him': torch.from_numpy(np.array(valid, dtype=np.bool_)),
        }

# =============================================================================
# Pretext task functions
# =============================================================================
def apply_spatial_inpainting(x_him, block=48):
    """Zero out a random square block across ALL time frames."""
    B, T, C, P, _ = x_him.shape
    masked = x_him.clone()
    block_mask = torch.zeros(B, 1, P, P, device=x_him.device, dtype=x_him.dtype)
    for b in range(B):
        y = int(torch.randint(0, P - block + 1, (1,)).item())
        x = int(torch.randint(0, P - block + 1, (1,)).item())
        masked[b, :, :, y:y+block, x:x+block] = 0.0
        block_mask[b, 0, y:y+block, x:x+block] = 1.0
    return masked, x_him, block_mask

def sample_pretext(inpaint_prob=0.6):
    return 'inpaint' if np.random.rand() < inpaint_prob else 'imerg'

# =============================================================================
# Losses and SSL forward dispatch
# =============================================================================
def masked_mse(pred, target, mask):
    diff = (pred - target) ** 2
    return (diff * mask).sum() / mask.sum().clamp(min=1.0)

def ssl_forward(model, batch, task, config):
    x_him   = batch['x_him'].to(DEVICE, non_blocking=True)
    x_imerg = batch['x_imerg'].to(DEVICE, non_blocking=True)
    x_dem   = batch['x_dem'].to(DEVICE, non_blocking=True)

    if task == 'inpaint':
        masked_him, target_him, block_mask = apply_spatial_inpainting(
            x_him, config.INPAINT_BLOCK)
        out = model(masked_him, x_dem)
        tgt = target_him[:, -1]
        pred = out['him']
        m = block_mask.expand_as(pred)
        return masked_mse(pred, tgt, m)

    out = model(x_him, x_dem)
    pred = out['imerg']
    m = torch.ones_like(x_imerg)
    return masked_mse(pred, x_imerg, m)

# =============================================================================
# Training utilities (checkpoint, resume, logging, epoch loop, phase loop)
# =============================================================================
def capture_rng():
    state = {
        'python': random.getstate(),
        'numpy':  np.random.get_state(),
        'torch':  torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state

def restore_rng(state):
    try:
        random.setstate(state['python'])
        np.random.set_state(state['numpy'])
        torch.set_rng_state(state['torch'])
        if 'cuda' in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state['cuda'])
    except Exception as e:
        print('[restore_rng] warning:', e)

def save_checkpoint(path, model, optimizer, scaler, scheduler, phase_idx,
                    phase_epoch, global_epoch, best_val, history, phase_done=False):
    ckpt = {
        'model':        model.state_dict(),
        'optimizer':    optimizer.state_dict(),
        'scaler':       scaler.state_dict(),
        'scheduler':    scheduler.state_dict() if scheduler is not None else None,
        'phase_idx':    phase_idx,
        'phase_epoch':  phase_epoch,
        'global_epoch': global_epoch,
        'best_val':     best_val,
        'history':      history,
        'rng':          capture_rng(),
        'phase_done':   phase_done,
    }
    tmp = path + '.tmp'
    torch.save(ckpt, tmp)
    os.replace(tmp, path)

def try_resume(path, model, optimizer, scaler):
    if not os.path.exists(path):
        print('[resume] no checkpoint, starting fresh')
        return None
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    scaler.load_state_dict(ckpt['scaler'])
    restore_rng(ckpt.get('rng', {}))
    print(f"[resume] phase={ckpt['phase_idx']} ep={ckpt['phase_epoch']} "
          f"best={ckpt['best_val']:.5f}")
    return ckpt

def append_log(path, row):
    with open(path, 'a', encoding='utf-8') as f:
        print(json.dumps(row, default=str), file=f)

def load_log(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows

def load_phase_eager(month_list, config):
    """Load monthly arrays fully into RAM — no mmap, no scratch staging.

    Reads directly from source NPZ files. Use when loading only a few months
    (e.g., the 4 eval months Jan/Jul/Apr/Oct) where eager loading is faster
    than the staging + mmap-prepare pipeline. Returns the same dict structure
    as load_phase() so SSLDataset and close_phase work unchanged.
    """
    data = {}
    for m in month_list:
        him_src = Path(config.HIMAWARI_DIR) / f'Himawari_{config.YEAR}_{int(m):02d}.npz'
        gpm_src = Path(config.GPM_DIR)      / f'GPM_{config.YEAR}_{int(m):02d}.npz'
        if not him_src.exists():
            raise FileNotFoundError(f'[load_eager] Himawari NPZ not found: {him_src}')
        if not gpm_src.exists():
            raise FileNotFoundError(f'[load_eager] GPM NPZ not found: {gpm_src}')
        print(f'[load_eager] month {int(m):02d}: loading into RAM ...')
        him = np.load(him_src)
        gpm = np.load(gpm_src)
        md = {
            'X_him':    np.array(him['X']),
            'mask_him': np.array(him['mask']),
            'time_him': np.array(him['time']),
            'X_gpm':    np.array(gpm['X']),
            'mask_gpm': np.array(gpm['mask']),
            'time_gpm': np.array(gpm['time']),
            '_handles':  (),
            '_prepared_dirs': (),
            '_delete_staged_npz_on_close': False,
            '_delete_prepared_mmap_on_close': False,
        }
        him.close(); gpm.close()
        print(f'[load_eager] month {int(m):02d}: '
              f'X_him={md["X_him"].shape}  X_gpm={md["X_gpm"].shape}')
        data[int(m)] = md
    return data


def load_phase(month_list, config):
    staged = stage_data_to_scratch(month_list, config)
    data = {}
    for m in month_list:
        info = staged[int(m)]
        print(f'[load_phase] true-mmap month {int(m):02d} from prepared .npy')
        md = open_monthly_mmap(info['him_prepared'], info['gpm_prepared'])
        md['_scratch_files'] = (info['him_npz'], info['gpm_npz'])
        md['_scratch_dir'] = str(Path(config.SCRATCH_DIR).resolve())
        md['_delete_staged_npz_on_close'] = bool(
            getattr(config, 'DELETE_STAGED_NPZ_ON_CLOSE', False))
        md['_delete_prepared_mmap_on_close'] = bool(
            getattr(config, 'DELETE_PREPARED_MMAP_ON_CLOSE', False))
        data[int(m)] = md
    return data

def close_phase(phase_data):
    scratch_files = {}
    prepared_dirs = {}
    scratch_dirs = set()
    for md in phase_data.values():
        for key in ('X_him', 'mask_him', 'time_him',
                    'X_gpm', 'mask_gpm', 'time_gpm'):
            arr = md.get(key)
            mmap_obj = getattr(arr, '_mmap', None)
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except Exception as e:
                    print(f'[close_phase] warning: failed to close mmap: {e}')
            md[key] = None
        for h in md.get('_handles', ()):
            try:
                h.close()
            except Exception as e:
                print(f'[close_phase] warning: failed to close handle: {e}')
        for p in md.get('_scratch_files', ()):
            scratch_files[p] = bool(md.get('_delete_staged_npz_on_close', False))
        for p in md.get('_prepared_dirs', ()):
            prepared_dirs[p] = bool(md.get('_delete_prepared_mmap_on_close', False))
        if md.get('_scratch_dir'):
            scratch_dirs.add(str(Path(md['_scratch_dir']).resolve()))

    gc.collect()

    for p in sorted(scratch_files):
        if not scratch_files[p]:
            if Path(p).exists():
                print(f'[scratch] keep staged npz for reuse: {p}')
            continue
        path = Path(p).resolve()
        allowed = any(Path(sd) == path.parent or Path(sd) in path.parents
                      for sd in scratch_dirs)
        if not allowed:
            print(f'[scratch] skip delete outside scratch dir: {path}')
            continue
        try:
            if path.exists():
                os.remove(path)
                print(f'[scratch] deleted {path}')
        except Exception as e:
            print(f'[scratch] warning: failed to delete {path}: {e}')

    for p in sorted(prepared_dirs):
        if not prepared_dirs[p]:
            print(f'[prepare] keep prepared mmap files for reuse: {p}')
            continue
        path = Path(p).resolve()
        allowed = any(Path(sd) == path or Path(sd) in path.parents
                      for sd in scratch_dirs)
        if not allowed:
            print(f'[prepare] skip delete outside scratch dir: {path}')
            continue
        try:
            if path.exists():
                shutil.rmtree(path)
                print(f'[prepare] deleted prepared mmap dir {path}')
        except Exception as e:
            print(f'[prepare] warning: failed to delete {path}: {e}')

def run_one_epoch(model, loader, optimizer, scaler, config, train=True):
    model.train(train)
    total = 0.0; n = 0
    autocast = torch.cuda.amp.autocast(enabled=config.AMP, dtype=torch.float16)
    iterator = tqdm(loader, leave=False, desc='train' if train else 'eval')
    for batch in iterator:
        if train:
            optimizer.zero_grad(set_to_none=True)
        task = sample_pretext(config.INPAINT_PROB)
        with autocast:
            loss = ssl_forward(model, batch, task, config)
        if train:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total += loss.item(); n += 1
        iterator.set_postfix(task=task, loss=f'{loss.item():.4f}')
    return total / max(n, 1)

def train_phases(config, model, optimizer, scaler, heldout_loader, dem, stats):
    history = []
    best_val = float('inf'); global_ep = 0
    start_pi, start_ep = 0, 1

    ckpt = try_resume(LAST_CKPT, model, optimizer, scaler)
    if ckpt is None:
        history = load_log(TRAIN_LOG)
        if history:
            global_ep = history[-1].get('global_epoch', 0)
            best_val  = min((r.get('held_loss', float('inf')) for r in history),
                            default=float('inf'))
            print(f'[resume] no ckpt, but recovered {len(history)} rows from log')
    if ckpt is not None:
        start_pi  = ckpt['phase_idx']
        start_ep  = ckpt['phase_epoch'] + 1
        global_ep = ckpt['global_epoch']
        best_val  = ckpt['best_val']
        history   = ckpt['history']
        if ckpt.get('phase_done', False) or start_ep > config.EPOCHS_PER_PHASE:
            start_pi += 1
            start_ep = 1

    for pi in range(start_pi, len(config.TRAIN_PHASES)):
        months = list(config.TRAIN_PHASES[pi])
        print(f'\n=== Phase {pi+1}/{len(config.TRAIN_PHASES)}: months {months} ===')
        phase_data = load_phase(months, config)
        train_ds = SSLDataset(phase_data, dem, stats, config, training=True)
        train_loader = DataLoader(
            train_ds, batch_size=config.BATCH, shuffle=True,
            num_workers=config.NUM_WORKERS, pin_memory=True,
            persistent_workers=False, drop_last=True,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=2, min_lr=1e-6)

        bad = 0
        ep_start = start_ep if pi == start_pi else 1
        for ep in range(ep_start, config.EPOCHS_PER_PHASE + 1):
            t0 = time.time()
            train_loss = run_one_epoch(model, train_loader, optimizer, scaler, config, train=True)
            held_loss  = run_one_epoch(model, heldout_loader, None, None, config, train=False)
            scheduler.step(held_loss)
            global_ep += 1

            row = {
                'phase': pi, 'phase_epoch': ep, 'global_epoch': global_ep,
                'train_loss': train_loss, 'held_loss': held_loss,
                'lr': optimizer.param_groups[0]['lr'],
                'dt_sec': time.time() - t0,
                'wall_time': time.strftime('%Y-%m-%d %H:%M:%S'),
            }
            history.append(row)
            append_log(TRAIN_LOG, row)

            save_checkpoint(LAST_CKPT, model, optimizer, scaler, scheduler,
                            pi, ep, global_ep, best_val, history)

            is_best = held_loss < best_val - 1e-4
            if is_best:
                best_val = held_loss; bad = 0
                save_checkpoint(BEST_CKPT, model, optimizer, scaler, scheduler,
                                pi, ep, global_ep, best_val, history)
                tag = ' ** BEST **'
            else:
                bad += 1
                tag = f'  (bad={bad})'
            lr = optimizer.param_groups[0]['lr']
            if torch.cuda.is_available():
                _peak_gb = torch.cuda.max_memory_allocated() / 1e9
                torch.cuda.reset_peak_memory_stats()
                _mem_str = f'  peak={_peak_gb:.1f}GB'
            else:
                _mem_str = ''
            print(f'[phase {pi+1} ep {ep:02d}] '
                  f'train={train_loss:.5f}  held={held_loss:.5f}  '
                  f'lr={lr:.2e}  dt={history[-1]["dt_sec"]:.1f}s{_mem_str}{tag}')

            if bad >= config.EARLY_STOP_PATIENCE:
                print(f'[phase {pi+1}] early stop at ep {ep}')
                break

        save_checkpoint(LAST_CKPT, model, optimizer, scaler, scheduler,
                        pi, ep, global_ep, best_val, history, phase_done=True)

        del train_ds, train_loader
        close_phase(phase_data)
        del phase_data
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        start_ep = 1

    print(f'\nAll phases done. best held-out loss: {best_val:.5f}')
    return history

# =============================================================================
# Model architecture: ConvLSTM + ResUNet
# =============================================================================
class ConvLSTMCell(nn.Module):
    def __init__(self, in_ch, hidden_ch, k=3):
        super().__init__()
        pad = k // 2
        self.hidden_ch = hidden_ch
        self.conv = nn.Conv2d(in_ch + hidden_ch, 4 * hidden_ch, k, padding=pad)

    def forward(self, x, h, c):
        z = self.conv(torch.cat([x, h], dim=1))
        i, f, o, g = torch.chunk(z, 4, dim=1)
        i = torch.sigmoid(i); f = torch.sigmoid(f)
        o = torch.sigmoid(o); g = torch.tanh(g)
        c = f * c + i * g
        h = o * torch.tanh(c)
        return h, c

class ConvLSTMEncoder(nn.Module):
    """2-layer stacked ConvLSTM; returns last hidden state."""
    def __init__(self, in_ch=6, hidden=96, num_layers=2, k=3):
        super().__init__()
        self.hidden = hidden
        self.layers = nn.ModuleList()
        ch = in_ch
        for _ in range(num_layers):
            self.layers.append(ConvLSTMCell(ch, hidden, k))
            ch = hidden

    def forward(self, x):
        B, T, C, H, W = x.shape
        h = [torch.zeros(B, self.hidden, H, W, device=x.device, dtype=x.dtype)
             for _ in self.layers]
        c = [torch.zeros_like(hh) for hh in h]
        for t in range(T):
            inp = x[:, t]
            for li, cell in enumerate(self.layers):
                h[li], c[li] = cell(inp, h[li], c[li])
                inp = h[li]
        return h[-1]

class MeanPoolTemporal(nn.Module):
    """Ablation: replace ConvLSTM with mean over T + 1x1 projection."""
    def __init__(self, in_ch, hidden):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, hidden, 1)
    def forward(self, x):
        return self.proj(x.mean(dim=1))

class NoOpDEMGate(nn.Module):
    """Ablation: drop the DEM attention gate, pass skip through unchanged."""
    def __init__(self, skip_ch=None, dem_ch=None):
        super().__init__()
    def forward(self, skip, dem_feat):
        return skip

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, groups=8):
        super().__init__()
        g = min(groups, out_ch)
        while out_ch % g != 0:
            g -= 1
        self.c1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.n1 = nn.GroupNorm(g, out_ch)
        self.c2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.n2 = nn.GroupNorm(g, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x):
        s = self.skip(x)
        h = self.act(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        return self.act(h + s)

class DEMAttentionGate(nn.Module):
    """Additive attention on skip connections, conditioned on DEM features."""
    def __init__(self, skip_ch, dem_ch=4):
        super().__init__()
        self.w_skip = nn.Conv2d(skip_ch, skip_ch, 1)
        self.w_dem  = nn.Conv2d(dem_ch,  skip_ch, 1)
        self.gate   = nn.Conv2d(skip_ch, 1, 1)
        self.act    = nn.SiLU()

    def forward(self, skip, dem_feat):
        if dem_feat.shape[-2:] != skip.shape[-2:]:
            dem_feat = F.interpolate(dem_feat, size=skip.shape[-2:],
                                     mode='bilinear', align_corners=False)
        g = torch.sigmoid(self.gate(self.act(self.w_skip(skip) + self.w_dem(dem_feat))))
        return skip * g

class SSLRainNet(nn.Module):
    """ConvLSTM temporal encoder -> ResUNet decoder with DEM attention gates."""
    def __init__(self, config):
        super().__init__()
        h = config.CONVLSTM_HIDDEN
        b = config.RESUNET_BASE
        self.use_dem = config.USE_DEM
        if config.USE_CONVLSTM:
            self.temporal = ConvLSTMEncoder(config.CHANNELS_HIM, hidden=h, num_layers=2)
        else:
            self.temporal = MeanPoolTemporal(config.CHANNELS_HIM, hidden=h)
        self.in_proj  = nn.Conv2d(h, b, 1)

        self.enc1 = ResBlock(b,       b * 2)
        self.enc2 = ResBlock(b * 2,   b * 4)
        self.enc3 = ResBlock(b * 4,   b * 8)
        self.pool = nn.AvgPool2d(2)

        self.bottleneck = ResBlock(b * 8 + config.CHANNELS_DEM, b * 8)

        AttGate = DEMAttentionGate if config.USE_DEM_ATTENTION else NoOpDEMGate

        self.up3 = nn.ConvTranspose2d(b * 8, b * 4, 2, stride=2)
        self.att3 = AttGate(b * 8, config.CHANNELS_DEM)
        self.dec3 = ResBlock(b * 4 + b * 8, b * 4)

        self.up2 = nn.ConvTranspose2d(b * 4, b * 2, 2, stride=2)
        self.att2 = AttGate(b * 4, config.CHANNELS_DEM)
        self.dec2 = ResBlock(b * 2 + b * 4, b * 2)

        self.up1 = nn.ConvTranspose2d(b * 2, b, 2, stride=2)
        self.att1 = AttGate(b * 2, config.CHANNELS_DEM)
        self.dec1 = ResBlock(b + b * 2, b)

        self.head_him   = nn.Conv2d(b, config.CHANNELS_HIM, 1)
        self.head_imerg = nn.Conv2d(b, 1, 1)

    def forward(self, x_him, x_dem):
        if not self.use_dem:
            x_dem = torch.zeros_like(x_dem)
        feat = self.temporal(x_him)
        x = self.in_proj(feat)

        e1 = self.enc1(x);  p1 = self.pool(e1)
        e2 = self.enc2(p1); p2 = self.pool(e2)
        e3 = self.enc3(p2); p3 = self.pool(e3)

        dem_bn = F.interpolate(x_dem, size=p3.shape[-2:],
                               mode='bilinear', align_corners=False)
        bn = self.bottleneck(torch.cat([p3, dem_bn], dim=1))

        d3 = self.up3(bn);  s3 = self.att3(e3, x_dem); d3 = self.dec3(torch.cat([d3, s3], dim=1))
        d2 = self.up2(d3);  s2 = self.att2(e2, x_dem); d2 = self.dec2(torch.cat([d2, s2], dim=1))
        d1 = self.up1(d2);  s1 = self.att1(e1, x_dem); d1 = self.dec1(torch.cat([d1, s1], dim=1))

        return {'him': self.head_him(d1), 'imerg': self.head_imerg(d1)}

def count_parameters(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

# =============================================================================
# Shared evaluation helpers (used by pilot and Section 8 evaluation)
# =============================================================================
from sklearn.metrics import f1_score, confusion_matrix

IMERG_CLASS_NAMES  = ['none (<0.1)', 'light (0.1-2)', 'moderate (2-10)', 'heavy (>10)']
IMERG_CLASS_COLORS = ['#d4e6f1', '#2196f3', '#4caf50', '#f44336']

def imerg_category(mm_per_hr):
    arr  = np.asarray(mm_per_hr)
    cats = np.zeros(arr.shape, dtype=np.int64)
    cats[arr >= 0.1]  = 1
    cats[arr >= 2.0]  = 2
    cats[arr >= 10.0] = 3
    return cats

def denorm_imerg(x_norm_np, stats):
    """(B,1,H,W) or (B,H,W) normalised -> mm/hr; undoes log1p + z-score."""
    mu  = float(stats['imerg_mean'][0])
    std = float(stats['imerg_std'][0])
    arr = np.asarray(x_norm_np, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[:, 0]
    return np.expm1(arr * std + mu).clip(0)

@torch.no_grad()
def extract_features(model, batch, config, device=None):
    """Return GAP of bottleneck (B, BOT_DIM) for one batch."""
    if device is None:
        device = DEVICE
    model.eval()
    x_him  = batch['x_him'].to(device, dtype=torch.float32)
    x_dem  = batch['x_dem'].to(device, dtype=torch.float32)
    x_dem_in = x_dem if model.use_dem else torch.zeros_like(x_dem)
    with torch.cuda.amp.autocast(enabled=config.AMP, dtype=torch.float16):
        feat = model.temporal(x_him)
        x    = model.in_proj(feat)
        e1   = model.enc1(x);   p1 = model.pool(e1)
        e2   = model.enc2(p1);  p2 = model.pool(e2)
        e3   = model.enc3(p2);  p3 = model.pool(e3)
        dem_bn = F.interpolate(x_dem_in, size=p3.shape[-2:],
                               mode='bilinear', align_corners=False)
        bn   = model.bottleneck(torch.cat([p3, dem_bn], dim=1))
        gap  = bn.float().mean(dim=[-2, -1])
    return gap.cpu()

def train_linear_probe(feat, labels, n_epochs=200, lr=0.01, wd=1e-4, seed=42):
    """Train nn.Linear(D,4) probe. Returns (acc, macro_f1, confusion_matrix)."""
    torch.manual_seed(seed); np.random.seed(seed)
    X = torch.from_numpy(np.asarray(feat, dtype=np.float32))
    y = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    n = len(X); idx = np.random.permutation(n)
    ntr = int(0.8 * n)
    tr, te = idx[:ntr], idx[ntr:]
    Xtr, ytr = X[tr].to(DEVICE), y[tr].to(DEVICE)
    Xte, yte = X[te].to(DEVICE), y[te].to(DEVICE)
    probe = nn.Linear(X.shape[1], 4).to(DEVICE)
    opt = torch.optim.SGD(probe.parameters(), lr=lr, weight_decay=wd, momentum=0.9)
    for _ in range(n_epochs):
        probe.train()
        logits = probe(Xtr)
        loss = F.cross_entropy(logits, ytr)
        opt.zero_grad(); loss.backward(); opt.step()
    probe.eval()
    with torch.no_grad():
        pred = probe(Xte).argmax(-1).cpu().numpy()
    yte_np = yte.cpu().numpy()
    acc = float((pred == yte_np).mean())
    f1  = float(f1_score(yte_np, pred, average='macro', zero_division=0))
    cm  = confusion_matrix(yte_np, pred, labels=[0, 1, 2, 3])
    return acc, f1, cm

def metrics(t, p):
    """Pearson r, RMSE, bias for two arrays."""
    if len(t) < 2:
        return (np.nan, np.nan, np.nan)
    r = float(np.corrcoef(t, p)[0, 1]) if np.std(t) > 0 and np.std(p) > 0 else np.nan
    rmse = float(np.sqrt(np.mean((t - p) ** 2)))
    bias = float(np.mean(p - t))
    return r, rmse, bias

# =============================================================================
# Independent supervised neural baselines
# =============================================================================
MODEL_BASELINE_TRAIN_MONTHS = (2, 3, 5, 6, 8, 9, 11, 12)
MODEL_BASELINE_VAL_MONTHS = (1, 7)
MODEL_BASELINE_TEST_MONTHS = (4, 10)
MODEL_BASELINE_NAMES = ('plain_unet', 'attention_unet', 'cnn_encoder_decoder')
MODEL_BASELINE_THRESHOLDS = (0.1, 1.0, 5.0)

def _model_baseline_in_channels(config):
    ch = int(config.T) * int(config.CHANNELS_HIM)
    if bool(getattr(config, 'MODEL_BASELINE_INCLUDE_DEM', True)):
        ch += int(config.CHANNELS_DEM)
    return ch

def _model_baseline_inputs(batch, config, device=None):
    if device is None:
        device = DEVICE
    x_him = batch['x_him'].to(device, dtype=torch.float32, non_blocking=True)
    b, t, c, h, w = x_him.shape
    parts = [x_him.reshape(b, t * c, h, w)]
    if bool(getattr(config, 'MODEL_BASELINE_INCLUDE_DEM', True)):
        parts.append(batch['x_dem'].to(device, dtype=torch.float32, non_blocking=True))
    return torch.cat(parts, dim=1)

def _gn_groups(ch, max_groups=8):
    g = min(int(max_groups), int(ch))
    while g > 1 and int(ch) % g != 0:
        g -= 1
    return max(g, 1)

class BaselineConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(out_ch), out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(out_ch), out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)

class BaselineAttentionGate(nn.Module):
    """Standard Attention U-Net skip gate."""
    def __init__(self, gate_ch, skip_ch, inter_ch=None):
        super().__init__()
        if inter_ch is None:
            inter_ch = max(1, skip_ch // 2)
        self.gate_proj = nn.Conv2d(gate_ch, inter_ch, 1, bias=False)
        self.skip_proj = nn.Conv2d(skip_ch, inter_ch, 1, bias=False)
        self.psi = nn.Conv2d(inter_ch, 1, 1)
        self.act = nn.SiLU(inplace=True)

    def forward(self, gate, skip):
        if gate.shape[-2:] != skip.shape[-2:]:
            gate = F.interpolate(gate, size=skip.shape[-2:],
                                 mode='bilinear', align_corners=False)
        alpha = torch.sigmoid(self.psi(self.act(self.gate_proj(gate) + self.skip_proj(skip))))
        return skip * alpha

class _UNetBaselineCore(nn.Module):
    def __init__(self, config, use_attention=False):
        super().__init__()
        b = int(getattr(config, 'MODEL_BASELINE_BASE', 48))
        in_ch = _model_baseline_in_channels(config)
        self.pool = nn.MaxPool2d(2)
        self.enc1 = BaselineConvBlock(in_ch, b)
        self.enc2 = BaselineConvBlock(b, b * 2)
        self.enc3 = BaselineConvBlock(b * 2, b * 4)
        self.enc4 = BaselineConvBlock(b * 4, b * 8)
        self.bottleneck = BaselineConvBlock(b * 8, b * 16)

        self.up4 = nn.ConvTranspose2d(b * 16, b * 8, 2, stride=2)
        self.up3 = nn.ConvTranspose2d(b * 8, b * 4, 2, stride=2)
        self.up2 = nn.ConvTranspose2d(b * 4, b * 2, 2, stride=2)
        self.up1 = nn.ConvTranspose2d(b * 2, b, 2, stride=2)

        self.use_attention = bool(use_attention)
        if self.use_attention:
            self.att4 = BaselineAttentionGate(b * 8, b * 8)
            self.att3 = BaselineAttentionGate(b * 4, b * 4)
            self.att2 = BaselineAttentionGate(b * 2, b * 2)
            self.att1 = BaselineAttentionGate(b, b)

        self.dec4 = BaselineConvBlock(b * 16, b * 8)
        self.dec3 = BaselineConvBlock(b * 8, b * 4)
        self.dec2 = BaselineConvBlock(b * 4, b * 2)
        self.dec1 = BaselineConvBlock(b * 2, b)
        self.out = nn.Conv2d(b, 1, 1)

    def _cat_skip(self, x, skip, att=None):
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:],
                              mode='bilinear', align_corners=False)
        if att is not None:
            skip = att(x, skip)
        return torch.cat([x, skip], dim=1)

    def forward(self, x):
        out_size = x.shape[-2:]
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        z = self.bottleneck(self.pool(e4))

        d4 = self.up4(z)
        d4 = self.dec4(self._cat_skip(d4, e4, self.att4 if self.use_attention else None))
        d3 = self.up3(d4)
        d3 = self.dec3(self._cat_skip(d3, e3, self.att3 if self.use_attention else None))
        d2 = self.up2(d3)
        d2 = self.dec2(self._cat_skip(d2, e2, self.att2 if self.use_attention else None))
        d1 = self.up1(d2)
        d1 = self.dec1(self._cat_skip(d1, e1, self.att1 if self.use_attention else None))
        y = self.out(d1)
        if y.shape[-2:] != out_size:
            y = F.interpolate(y, size=out_size, mode='bilinear', align_corners=False)
        return y

class PlainUNetBaseline(nn.Module):
    """Plain supervised U-Net baseline; no SSL pretraining or RainNet heads."""
    def __init__(self, config):
        super().__init__()
        self.net = _UNetBaselineCore(config, use_attention=False)

    def forward(self, x):
        return self.net(x)

class AttentionUNetBaseline(nn.Module):
    """Supervised Attention U-Net baseline with gated skip connections."""
    def __init__(self, config):
        super().__init__()
        self.net = _UNetBaselineCore(config, use_attention=True)

    def forward(self, x):
        return self.net(x)

class CNNEncoderDecoderBaseline(nn.Module):
    """Lightweight CNN encoder-decoder baseline without U-Net skip paths."""
    def __init__(self, config):
        super().__init__()
        b = int(getattr(config, 'MODEL_BASELINE_BASE', 48))
        in_ch = _model_baseline_in_channels(config)
        self.stem = BaselineConvBlock(in_ch, b)
        self.down1 = nn.Sequential(
            nn.Conv2d(b, b * 2, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(b * 2), b * 2),
            nn.SiLU(inplace=True),
            BaselineConvBlock(b * 2, b * 2),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(b * 2, b * 4, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(b * 4), b * 4),
            nn.SiLU(inplace=True),
            BaselineConvBlock(b * 4, b * 4),
        )
        self.down3 = nn.Sequential(
            nn.Conv2d(b * 4, b * 8, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(b * 8), b * 8),
            nn.SiLU(inplace=True),
            BaselineConvBlock(b * 8, b * 8),
        )
        self.up3 = BaselineConvBlock(b * 8, b * 4)
        self.up2 = BaselineConvBlock(b * 4, b * 2)
        self.up1 = BaselineConvBlock(b * 2, b)
        self.out = nn.Conv2d(b, 1, 1)

    def forward(self, x):
        out_size = x.shape[-2:]
        z = self.down3(self.down2(self.down1(self.stem(x))))
        z = F.interpolate(z, scale_factor=2, mode='bilinear', align_corners=False)
        z = self.up3(z)
        z = F.interpolate(z, scale_factor=2, mode='bilinear', align_corners=False)
        z = self.up2(z)
        z = F.interpolate(z, scale_factor=2, mode='bilinear', align_corners=False)
        z = self.up1(z)
        y = self.out(z)
        if y.shape[-2:] != out_size:
            y = F.interpolate(y, size=out_size, mode='bilinear', align_corners=False)
        return y

def build_model_baseline(name, config):
    factories = {
        'plain_unet': PlainUNetBaseline,
        'attention_unet': AttentionUNetBaseline,
        'cnn_encoder_decoder': CNNEncoderDecoderBaseline,
    }
    if name not in factories:
        raise ValueError(f'Unknown model baseline {name!r}. Available: {sorted(factories)}')
    return factories[name](config)

def _baseline_subset(dataset, max_items, seed):
    max_items = int(max_items or 0)
    if max_items <= 0 or len(dataset) <= max_items:
        return dataset
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(dataset), size=max_items, replace=False))
    return Subset(dataset, idx.tolist())

def _baseline_loader(dataset, batch_size, shuffle, config, drop_last=False):
    return DataLoader(
        dataset, batch_size=int(batch_size), shuffle=bool(shuffle),
        num_workers=int(config.NUM_WORKERS), pin_memory=torch.cuda.is_available(),
        persistent_workers=False, drop_last=bool(drop_last),
    )

def _save_model_baseline_checkpoint(path, model_name, model, optimizer, scaler,
                                    epoch, best_val, history, config,
                                    train_months=None, val_months=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        'model_name': model_name,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict() if optimizer is not None else None,
        'scaler': scaler.state_dict() if scaler is not None else None,
        'epoch': int(epoch),
        'best_val_loss': float(best_val),
        'history': history,
        'config': asdict(config),
        'train_months': [int(m) for m in (train_months or MODEL_BASELINE_TRAIN_MONTHS)],
        'val_months': [int(m) for m in (val_months or MODEL_BASELINE_VAL_MONTHS)],
    }
    tmp = str(path) + '.tmp'
    torch.save(ckpt, tmp)
    os.replace(tmp, path)

def _load_model_baseline_checkpoint(path, model, optimizer=None, scaler=None):
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model'])
    if optimizer is not None and ckpt.get('optimizer') is not None:
        optimizer.load_state_dict(ckpt['optimizer'])
    if scaler is not None and ckpt.get('scaler') is not None:
        scaler.load_state_dict(ckpt['scaler'])
    return ckpt

def _run_model_baseline_epoch(model, loader, optimizer, scaler, config, train=True):
    model.train(bool(train))
    total = 0.0
    n = 0
    max_batches = int(getattr(config, 'MODEL_BASELINE_MAX_TRAIN_BATCHES', 0) or 0)
    use_amp = bool(getattr(config, 'AMP', True)) and torch.cuda.is_available()
    desc = 'baseline-train' if train else 'baseline-val'
    iterator = tqdm(loader, leave=False, desc=desc)
    for bi, batch in enumerate(iterator):
        if train and max_batches > 0 and bi >= max_batches:
            break
        x = _model_baseline_inputs(batch, config)
        y = batch['x_imerg'].to(DEVICE, dtype=torch.float32, non_blocking=True)
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(bool(train)):
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
                pred = model(x)
                loss = F.mse_loss(pred, y)
        if train:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total += float(loss.item())
        n += 1
        iterator.set_postfix(loss=f'{loss.item():.4f}')
    return total / max(n, 1)

def train_neural_model_baseline(model_name, config, stats_obj, dem,
                                output_dir='Result/model_baselines',
                                train_months=MODEL_BASELINE_TRAIN_MONTHS,
                                val_months=MODEL_BASELINE_VAL_MONTHS,
                                resume=False):
    config.SCRATCH_DIR = str(_resolve_scratch_dir(config))
    config.DELETE_STAGED_NPZ_AFTER_PREPARE = True
    config.DELETE_PREPARED_MMAP_ON_CLOSE = True
    print(f'[model-baseline:{model_name}] scratch dir: {config.SCRATCH_DIR}')
    print(f'[model-baseline:{model_name}] lazy data path: true-mmap .npy via load_phase()')

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = build_model_baseline(model_name, config).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(getattr(config, 'MODEL_BASELINE_LR', 1e-4)),
        weight_decay=float(getattr(config, 'MODEL_BASELINE_WEIGHT_DECAY', 1e-5)),
    )
    scaler = torch.cuda.amp.GradScaler(
        enabled=bool(getattr(config, 'AMP', True)) and torch.cuda.is_available())
    best_path = out_dir / f'{model_name}_best.ckpt'
    last_path = out_dir / f'{model_name}_last.ckpt'
    history = []
    best_val = float('inf')
    global_epoch = 0
    if resume and last_path.exists():
        ckpt = _load_model_baseline_checkpoint(last_path, model, optimizer, scaler)
        history = list(ckpt.get('history', []))
        best_val = float(ckpt.get('best_val_loss', best_val))
        global_epoch = int(ckpt.get('epoch', 0))
        print(f'[model-baseline:{model_name}] resumed from {last_path}')

    val_phase = None
    val_loader = None
    val_ds = None
    train_phase = None
    try:
        print(f'\n[model-baseline:{model_name}] train months {list(train_months)}')
        train_phase = load_phase(list(train_months), config)
        train_ds = SSLDataset(train_phase, dem, stats_obj, config,
                              training=True, deterministic_tiles=False)
        train_loader = _baseline_loader(
            train_ds, int(getattr(config, 'MODEL_BASELINE_BATCH', 32)),
            True, config, drop_last=True)

        print(f'[model-baseline:{model_name}] validation months {list(val_months)}')
        val_phase = load_phase(list(val_months), config)
        val_ds = SSLDataset(val_phase, dem, stats_obj, config,
                            training=False, deterministic_tiles=True)
        val_ds = _baseline_subset(
            val_ds, int(getattr(config, 'MODEL_BASELINE_VAL_PATCHES', 768)),
            seed=101)
        val_loader = _baseline_loader(
            val_ds, int(getattr(config, 'MODEL_BASELINE_EVAL_BATCH', 64)),
            False, config)

        bad = 0
        n_epochs = int(getattr(
            config, 'MODEL_BASELINE_EPOCHS',
            getattr(config, 'MODEL_BASELINE_EPOCHS_PER_PHASE', 6)))
        for epoch in range(1, n_epochs + 1):
            t0 = time.time()
            train_loss = _run_model_baseline_epoch(
                model, train_loader, optimizer, scaler, config, train=True)
            with torch.no_grad():
                val_loss = _run_model_baseline_epoch(
                    model, val_loader, None, None, config, train=False)
            global_epoch += 1
            row = {
                'model': model_name,
                'train_months': list(train_months),
                'epoch': int(epoch),
                'global_epoch': int(global_epoch),
                'train_loss': float(train_loss),
                'val_loss': float(val_loss),
                'lr': float(optimizer.param_groups[0]['lr']),
                'dt_sec': float(time.time() - t0),
                'wall_time': time.strftime('%Y-%m-%d %H:%M:%S'),
            }
            history.append(row)
            _save_model_baseline_checkpoint(
                last_path, model_name, model, optimizer, scaler,
                global_epoch, best_val, history, config,
                train_months=train_months, val_months=val_months)
            if val_loss < best_val - 1e-4:
                best_val = float(val_loss)
                bad = 0
                _save_model_baseline_checkpoint(
                    best_path, model_name, model, optimizer, scaler,
                    global_epoch, best_val, history, config,
                    train_months=train_months, val_months=val_months)
                tag = ' ** BEST **'
            else:
                bad += 1
                tag = f' (bad={bad})'
            print(f'[model-baseline:{model_name} ep {global_epoch:03d}] '
                  f'train={train_loss:.5f} val={val_loss:.5f}{tag}')
            if bad >= int(getattr(config, 'MODEL_BASELINE_PATIENCE', 3)):
                print(f'[model-baseline:{model_name}] early stop at epoch {epoch}')
                break
    finally:
        try:
            del train_loader, train_ds, val_loader, val_ds
        except Exception:
            pass
        if train_phase is not None:
            close_phase(train_phase)
        if val_phase is not None:
            close_phase(val_phase)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if best_path.exists():
        _load_model_baseline_checkpoint(best_path, model)
        print(f'[model-baseline:{model_name}] loaded best checkpoint: {best_path}')
    return {
        'model_name': model_name,
        'model': model,
        'history': history,
        'best_val_loss': float(best_val),
        'best_path': str(best_path),
        'last_path': str(last_path),
        'parameters': int(count_parameters(model)),
    }

def _empty_metric_acc(thresholds=MODEL_BASELINE_THRESHOLDS):
    return {
        'n': 0,
        'sum_t': 0.0,
        'sum_p': 0.0,
        'sum_t2': 0.0,
        'sum_p2': 0.0,
        'sum_tp': 0.0,
        'sum_abs_err': 0.0,
        'sum_sq_err': 0.0,
        'sum_err': 0.0,
        'thresholds': {
            str(float(thr)): {'hits': 0, 'misses': 0, 'false_alarms': 0}
            for thr in thresholds
        },
    }

def _update_metric_acc(acc, true_mm, pred_mm, thresholds=MODEL_BASELINE_THRESHOLDS):
    t = np.asarray(true_mm, dtype=np.float64).ravel()
    p = np.asarray(pred_mm, dtype=np.float64).ravel()
    valid = np.isfinite(t) & np.isfinite(p)
    if not np.any(valid):
        return acc
    t = t[valid]
    p = p[valid]
    err = p - t
    acc['n'] += int(t.size)
    acc['sum_t'] += float(t.sum())
    acc['sum_p'] += float(p.sum())
    acc['sum_t2'] += float((t * t).sum())
    acc['sum_p2'] += float((p * p).sum())
    acc['sum_tp'] += float((t * p).sum())
    acc['sum_abs_err'] += float(np.abs(err).sum())
    acc['sum_sq_err'] += float((err * err).sum())
    acc['sum_err'] += float(err.sum())
    for thr in thresholds:
        key = str(float(thr))
        obs = t >= float(thr)
        fcst = p >= float(thr)
        acc['thresholds'][key]['hits'] += int(np.logical_and(fcst, obs).sum())
        acc['thresholds'][key]['misses'] += int(np.logical_and(~fcst, obs).sum())
        acc['thresholds'][key]['false_alarms'] += int(np.logical_and(fcst, ~obs).sum())
    return acc

def _finalize_metric_acc(acc):
    n = int(acc['n'])
    if n <= 0:
        return {'n': 0, 'pearson_r': np.nan, 'rmse': np.nan,
                'mae': np.nan, 'bias': np.nan, 'detection': {}}
    cov = acc['sum_tp'] - (acc['sum_t'] * acc['sum_p'] / n)
    var_t = acc['sum_t2'] - (acc['sum_t'] * acc['sum_t'] / n)
    var_p = acc['sum_p2'] - (acc['sum_p'] * acc['sum_p'] / n)
    r = float(cov / math.sqrt(var_t * var_p)) if var_t > 0 and var_p > 0 else np.nan
    detection = {}
    for key, vals in acc['thresholds'].items():
        h = int(vals['hits'])
        m = int(vals['misses'])
        f = int(vals['false_alarms'])
        detection[key] = {
            'hits': h,
            'misses': m,
            'false_alarms': f,
            'csi': float(h / (h + m + f)) if (h + m + f) > 0 else np.nan,
            'pod': float(h / (h + m)) if (h + m) > 0 else np.nan,
            'far': float(f / (h + f)) if (h + f) > 0 else np.nan,
        }
    return {
        'n': n,
        'pearson_r': r,
        'rmse': float(math.sqrt(acc['sum_sq_err'] / n)),
        'mae': float(acc['sum_abs_err'] / n),
        'bias': float(acc['sum_err'] / n),
        'mean_true': float(acc['sum_t'] / n),
        'mean_pred': float(acc['sum_p'] / n),
        'detection': detection,
    }

def _aggregate_patches_mean(arr, factor):
    factor = int(factor)
    if factor <= 1:
        return arr
    arr = np.asarray(arr, dtype=np.float32)
    h = (arr.shape[-2] // factor) * factor
    w = (arr.shape[-1] // factor) * factor
    arr = arr[..., :h, :w]
    new_shape = arr.shape[:-2] + (h // factor, factor, w // factor, factor)
    return arr.reshape(new_shape).mean(axis=(-3, -1))

@torch.no_grad()
def evaluate_neural_model_baseline(model, model_name, phase_data, dem, stats_obj,
                                   config, months, split_name,
                                   max_patches=None):
    model.eval()
    ds = SSLDataset(phase_data, dem, stats_obj, config,
                    training=False, deterministic_tiles=True)
    if max_patches is None:
        max_patches = int(getattr(config, 'MODEL_BASELINE_TEST_PATCHES', 2048))
    ds = _baseline_subset(ds, int(max_patches), seed=202)
    loader = _baseline_loader(
        ds, int(getattr(config, 'MODEL_BASELINE_EVAL_BATCH', 64)),
        False, config)
    native_acc = _empty_metric_acc()
    agg_acc = _empty_metric_acc()
    agg_factor = int(getattr(config, 'MODEL_BASELINE_AGG_FACTOR', 5))
    use_amp = bool(getattr(config, 'AMP', True)) and torch.cuda.is_available()
    for batch in tqdm(loader, desc=f'eval-{model_name}-{split_name}', leave=False):
        x = _model_baseline_inputs(batch, config)
        with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
            pred_norm = model(x)
        pred_np = pred_norm.detach().float().cpu().numpy()
        pred_np = np.nan_to_num(pred_np, nan=0.0, posinf=20.0, neginf=-20.0)
        true_np = batch['x_imerg'].numpy()
        pred_mm = denorm_imerg(pred_np, stats_obj)
        true_mm = denorm_imerg(true_np, stats_obj)
        _update_metric_acc(native_acc, true_mm, pred_mm)
        _update_metric_acc(
            agg_acc,
            _aggregate_patches_mean(true_mm, agg_factor),
            _aggregate_patches_mean(pred_mm, agg_factor),
        )
    native = _finalize_metric_acc(native_acc)
    agg = _finalize_metric_acc(agg_acc)
    native['grid'] = 'native_0p02'
    agg['grid'] = f'mean_pool_factor_{agg_factor}'
    return {
        'model': model_name,
        'split': split_name,
        'months': [int(m) for m in months],
        'eval_patches': int(len(ds)),
        'parameters': int(count_parameters(model)),
        'pixel': agg,
        'native_0p02': native,
        'agg_0p1': agg,
    }

def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj

def _write_model_baseline_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(_json_safe(payload), f, indent=2)

def _fmt_metric(x):
    return 'nan' if x is None or not np.isfinite(float(x)) else f'{float(x):.3f}'

def _write_model_baseline_summary(output_dir, val_results, test_results):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / 'model_baseline_summary.md'
    lines = [
        '# Neural Model Baseline Summary',
        '',
        f'Generated: {time.strftime("%Y-%m-%d %H:%M:%S")}',
        '',
        'These supervised neural baselines are trained from scratch on the common '
        'Himawari-to-IMERG Late setup. They do not use SSL-RainNet v42 checkpoints, '
        'losses, heads, gates, CDF matching, or metrics artifacts.',
        '',
        '| Split | Model | r | RMSE | MAE | bias | CSI@0.1 | CSI@1 | CSI@5 | POD@5 | FAR@5 |',
        '|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|',
    ]

    def add_rows(split, results):
        for name in MODEL_BASELINE_NAMES:
            if name not in results:
                continue
            pix = results[name]['pixel']
            det = pix.get('detection', {})
            d01 = det.get('0.1', {})
            d1 = det.get('1.0', {})
            d5 = det.get('5.0', {})
            lines.append(
                f"| {split} | {name} | {_fmt_metric(pix.get('pearson_r'))} | "
                f"{_fmt_metric(pix.get('rmse'))} | {_fmt_metric(pix.get('mae'))} | "
                f"{_fmt_metric(pix.get('bias'))} | {_fmt_metric(d01.get('csi'))} | "
                f"{_fmt_metric(d1.get('csi'))} | {_fmt_metric(d5.get('csi'))} | "
                f"{_fmt_metric(d5.get('pod'))} | {_fmt_metric(d5.get('far'))} |"
            )

    add_rows('Validation Jan+Jul', val_results)
    add_rows('Test Apr+Oct', test_results)
    lines.extend([
        '',
        'Main rows use mean pooling by `MODEL_BASELINE_AGG_FACTOR` before metric '
        'calculation; native 0.02-degree metrics are retained in the JSON files.',
    ])
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    return str(path)

def run_neural_model_baselines(config=None, stats_obj=None,
                               baseline_names=MODEL_BASELINE_NAMES,
                               train_months=MODEL_BASELINE_TRAIN_MONTHS,
                               val_months=MODEL_BASELINE_VAL_MONTHS,
                               test_months=MODEL_BASELINE_TEST_MONTHS,
                               output_dir='Result/model_baselines',
                               resume=False):
    if config is None:
        config = cfg
    if stats_obj is None:
        stats_obj = compute_stats(config)
    train_set, val_set, test_set = set(train_months), set(val_months), set(test_months)
    assert train_set.isdisjoint(val_set), 'model baseline train/val month overlap'
    assert train_set.isdisjoint(test_set), 'model baseline train/test month overlap'
    assert val_set.isdisjoint(test_set), 'model baseline val/test month overlap'

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dem = load_dem(config, stats_obj)
    val_results = {}
    test_results = {}

    for model_name in baseline_names:
        print(f'\n=== Neural model baseline: {model_name} ===')
        trained = train_neural_model_baseline(
            model_name, config, stats_obj, dem, out_dir,
            train_months=train_months, val_months=val_months,
            resume=resume)
        model = trained['model']

        for split_name, months, max_patches, store in (
            ('val', val_months,
             int(getattr(config, 'MODEL_BASELINE_VAL_PATCHES', 768)), val_results),
            ('test', test_months,
             int(getattr(config, 'MODEL_BASELINE_TEST_PATCHES', 2048)), test_results),
        ):
            phase = load_phase(list(months), config)
            try:
                store[model_name] = evaluate_neural_model_baseline(
                    model, model_name, phase, dem, stats_obj, config,
                    months, split_name, max_patches=max_patches)
            finally:
                close_phase(phase)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        _write_model_baseline_json(
            out_dir / 'model_baseline_metrics_val_Jan_Jul.json', val_results)
        _write_model_baseline_json(
            out_dir / 'model_baseline_metrics_test_Apr_Oct.json', test_results)

        try:
            del model, trained
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary_path = _write_model_baseline_summary(out_dir, val_results, test_results)
    print(f'[model-baseline] summary -> {summary_path}')
    return {'val': val_results, 'test': test_results, 'summary_path': summary_path}

# =============================================================================
# v42 full-run adapter
# =============================================================================
FULL_V42_TAG = 'full_pilot02_v42_cdf_match'
FULL_V42_TRAIN_MONTHS = (2, 3, 5, 6, 8, 9, 11, 12)
FULL_V42_VAL_MONTHS = (1, 7)
FULL_V42_TEST_MONTHS = (4, 10)

def _resolve_v42_checkpoint_path(ckpt_path, config=None, output_dir=None,
                                 label='v42-ckpt'):
    """Resolve full-run checkpoints across the notebook's historical folders."""
    requested = Path(ckpt_path)
    if requested.exists():
        return requested

    name = requested.name or 'full_last.ckpt'
    dirs = []

    def _add_dir(path):
        if path is None:
            return
        p = Path(path)
        if str(p) and p not in dirs:
            dirs.append(p)

    if requested.parent != Path('.'):
        _add_dir(requested.parent)
    if config is not None:
        ckpt_dir = Path(getattr(config, 'CHECKPOINT_DIR', ''))
        _add_dir(ckpt_dir)
        _add_dir(ckpt_dir.parent / 'Result' / 'checkpoints')
        _add_dir(ckpt_dir.parent / 'Result' / 'full_run')
    if output_dir is not None:
        out_dir = Path(output_dir)
        _add_dir(out_dir)
        _add_dir(out_dir.parent / 'checkpoints')

    checked = [d / name for d in dirs]
    for candidate in checked:
        if candidate.exists():
            print(f'[{label}] checkpoint resolved: {requested} -> {candidate}')
            return candidate

    checked_msg = '\n  '.join(str(p) for p in checked) or str(requested)
    raise FileNotFoundError(
        f'Checkpoint not found: {requested}\nChecked:\n  {checked_msg}'
    )

def _v42_pilot_notebook_path():
    here = Path(__file__).resolve().parent
    candidates = [
        here / '04_pilot_training.ipynb',
        Path.cwd() / 'colab' / '04_pilot_training.ipynb',
        Path.cwd() / '04_pilot_training.ipynb',
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError('Could not locate 04_pilot_training.ipynb for v42 source')

def _load_v42_pilot_cell_source():
    with open(_v42_pilot_notebook_path(), 'r', encoding='utf-8') as f:
        nb = json.load(f)
    for cell in nb.get('cells', []):
        src = ''.join(cell.get('source', []))
        if "PILOT_TAG      = 'pilot02_v42_cdf_match'" in src:
            return src
    raise RuntimeError('Could not find v42 pilot cell source')

def _save_v42_training_checkpoint(path, tag, model, heads, ema_state,
                                  train_months, val_months, test_months,
                                  stage_schedule, stage, epoch, best_score,
                                  bad_epochs, history, optimizer=None,
                                  scaler=None, extra=None):
    ckpt = {
        'tag': tag,
        'model': model.state_dict(),
        'heads': heads.state_dict(),
        'ema_state': {
            k: v.detach().cpu() for k, v in (ema_state or {}).items()
        },
        'optimizer': optimizer.state_dict() if optimizer is not None else None,
        'scaler': scaler.state_dict() if scaler is not None else None,
        'train_months': list(train_months),
        'val_months': list(val_months),
        'test_months': list(test_months),
        'stage_schedule': dict(stage_schedule),
        'stage': stage,
        'epoch': int(epoch),
        'best_score': float(best_score),
        'bad_epochs': int(bad_epochs),
        'history': list(history),
        'rng': capture_rng(),
        'wall_time': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    if extra:
        ckpt.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(ckpt, tmp)
    os.replace(str(tmp), str(path))

def _prepare_v42_full_source(src):
    """Patch the v42 pilot cell so it trains exact v42 on the full split.

    On the 8-month full split, the heavy-rain pixel density per batch is
    diluted by winter/dry months (Aug, Sep, Nov, Dec). The pilot recipe
    can optimise the val_score early in MSE phase while later ASYM epochs push
    harder on extremes. We keep both `full_best.ckpt` and `full_last.ckpt` so
    final evaluation can choose the validation-balanced or extreme-rain
    operating point. Balanced Stage B patches address the full-run
    distribution shift: (1) phase-aware val_score so ASYM gain can win selection,
    (2) lower CDF_MATCH_W with moderate heavy_rain_mae, (3) false-rain
    regularisation, and (4) more aggressive wet-patch upsampling.
    """
    src = src.replace(
        "PILOT_TAG      = 'pilot02_v42_cdf_match'",
        "PILOT_TAG      = V42_TRAIN_TAG",
    )
    src = src.replace(
        "    CDF_MATCH_W  = 0.30   # [v42-A] CDF distribution-matching weight",
        "    CDF_MATCH_W  = float(V42_BALANCED_CDF_MATCH_W)  # [full-run] balanced: extremes without runaway FAR",
    )
    src = src.replace(
        "    NIGHT_FP_W = 0.50   # [v29-3] weight for night dry BCE term in gate_only_loss",
        "    NIGHT_FP_W = float(V42_GATE_NIGHT_FP_W)  # [full-run] stronger dry/night gate calibration",
    )
    src = src.replace(
        "        pos_w = torch.tensor(max(1.0, (1.0 - pos_frac) / max(pos_frac, 1e-3)),\n"
        "                             device=gate_logit.device, dtype=gate_logit.dtype)",
        "        _raw_pos_w = (1.0 - pos_frac) / max(pos_frac, 1e-3)\n"
        "        pos_w = torch.tensor(max(1.0, min(float(V42_GATE_POS_WEIGHT_CAP), _raw_pos_w)),\n"
        "                             device=gate_logit.device, dtype=gate_logit.dtype)",
    )
    src = src.replace(
        "        return bce + 0.5 * nonrain_loss + 2.0 * heavy_extra + NIGHT_FP_W * night_fp_loss",
        "        return (bce\n"
        "                + float(V42_GATE_NONRAIN_W) * nonrain_loss\n"
        "                + float(V42_GATE_HEAVY_W) * heavy_extra\n"
        "                + NIGHT_FP_W * night_fp_loss)",
    )
    src = src.replace(
        "                   + 1.50 * heavy_rain_mae(pred_for_loss, res_target)",
        "                   + V42_BALANCED_HEAVY_RAIN_W * heavy_rain_mae(pred_for_loss, res_target)  # [full-run] balanced heavy-rain push",
    )
    src = src.replace(
        "    # [v24-3] confidence-weighted false-heavy penalty\n",
        "    FALSE_RAIN_THR_NORM = (math.log1p(1.0) - _IM_MU) / _IM_STD\n"
        "    FALSE_RAIN_TARGET_THR_NORM = (math.log1p(0.5) - _IM_MU) / _IM_STD\n"
        "\n"
        "    def false_rain_penalty(pred, target):\n"
        "        \"\"\"Penalise >1 mm/hr predictions where IMERG is dry/light (<0.5).\"\"\"\n"
        "        with torch.no_grad(), _amp_autocast(enabled=False):\n"
        "            dry_light = (target.float() < FALSE_RAIN_TARGET_THR_NORM).float()\n"
        "        with _amp_autocast(enabled=False):\n"
        "            excess = torch.relu(pred.float() - FALSE_RAIN_THR_NORM)\n"
        "            return (excess.pow(2) * dry_light).sum() / dry_light.sum().clamp(min=1.0)\n"
        "\n"
        "    # [v24-3] confidence-weighted false-heavy penalty\n",
    )
    src = src.replace(
        "                    + 0.25 * false_heavy_penalty(pred_refined, target)\n",
        "                    + 0.25 * false_heavy_penalty(pred_refined, target)\n"
        "                    + V42_BALANCED_FALSE_RAIN_W * false_rain_penalty(pred_refined, target)\n",
    )
    src = src.replace(
        "    _wet_thr_mm = 0.5\n"
        "    _wet_ratio  = 3.0",
        "    _wet_thr_mm = 1.0   # [full-run] 0.5 -> 1.0 (only patches with peak >= 1 mm/hr count as wet)\n"
        "    _wet_ratio  = 4.0   # [full-run] 3.0 -> 4.0 (stronger upsampling on diluted distribution)",
    )
    src = src.replace(
        "    GATE_PASS_THR = 0.50",
        "    GATE_PASS_THR = float(V42_REG_GATE_PASS_THR)  # [full-run] reduce low-confidence false-rain training mask",
    )
    src = src.replace(
        "    GATE_GAMMA         = 1.0    # [v41-D] 2.0 -> 1.0: linear gate weighting (was squared) -- recovers magnitude",
        "    GATE_GAMMA         = float(V42_INFER_GATE_GAMMA)  # [full-run] stronger attenuation of mid-confidence rain",
    )
    src = src.replace(
        "                    soft_mask  = gate_prob.squeeze(1).clamp(0.0, 1.0) ** GATE_GAMMA",
        "                    gate2_eval = gate_prob.squeeze(1).clamp(0.0, 1.0)\n"
        "                    gate_thr_eval = torch.where(\n"
        "                        batch['cos_sza'].view(-1, 1, 1).to(DEVICE, dtype=torch.float32) < NIGHT_COS_THR,\n"
        "                        torch.tensor(V42_INFER_GATE_MIN_NIGHT, device=gate2_eval.device, dtype=gate2_eval.dtype),\n"
        "                        torch.tensor(V42_INFER_GATE_MIN_DAY, device=gate2_eval.device, dtype=gate2_eval.dtype))\n"
        "                    soft_mask  = (gate2_eval ** GATE_GAMMA) * (gate2_eval >= gate_thr_eval).float()",
    )
    src = src.replace(
        "            soft_mask  = gate_prob.squeeze(1).clamp(0.0, 1.0) ** GATE_GAMMA",
        "            gate2_s = gate_prob.squeeze(1).clamp(0.0, 1.0)\n"
        "            gate_thr_s = torch.tensor(\n"
        "                V42_INFER_GATE_MIN_NIGHT if _sza_val < NIGHT_COS_THR else V42_INFER_GATE_MIN_DAY,\n"
        "                device=gate2_s.device, dtype=gate2_s.dtype)\n"
        "            soft_mask  = (gate2_s ** GATE_GAMMA) * (gate2_s >= gate_thr_s).float()",
    )
    src = src.replace(
        "PILOT_LOG_PATH = str(Path(cfg.CHECKPOINT_DIR) / f'pilot_log_{PILOT_TAG}.jsonl')",
        "PILOT_LOG_PATH = str(Path(V42_OUTPUT_DIR) / 'full_train_log.jsonl')",
    )
    src = src.replace(
        "PILOT_METRICS_PATH = str(Path(cfg.CHECKPOINT_DIR) / f'pilot_metrics_{PILOT_TAG}.json')",
        "PILOT_METRICS_PATH = str(Path(V42_OUTPUT_DIR) / 'full_metrics_train.json')",
    )
    src = src.replace(
        "PILOT_MONTHS   = [2, 3, 4, 5]    # Feb-May 2025 (4 months for diversity)",
        "PILOT_MONTHS   = list(V42_TRAIN_MONTHS)    # full-run train months",
    )
    src = src.replace(
        "pilot_phase = _load_phase_safe(PILOT_MONTHS, pilot_cfg)",
        "pilot_phase = load_phase(PILOT_MONTHS, pilot_cfg)",
    )
    src = src.replace(
        "    print(f\"[pilot] train tiles/epoch={len(train_ds)}  \"\n"
        "          f\"eval tiles strat={len(eval_sub)} nat={len(eval_sub_nat)}\")",
        "    print(f\"[pilot] train tiles/epoch={len(train_ds)}  \"\n"
        "          f\"eval tiles strat={len(eval_sub)} nat={len(eval_sub_nat)}\")\n"
        "\n"
        "    _v42_val_phase = load_phase(list(V42_VAL_MONTHS), pilot_cfg)\n"
        "    _v42_val_ds = PilotDataset(_v42_val_phase, dem, stats, pilot_cfg,\n"
        "                               training=False, deterministic_tiles=True)\n"
        "    _v42_val_n_all = len(_v42_val_ds)\n"
        "    _v42_val_tiles_per = _v42_val_ds.tiles_y * _v42_val_ds.tiles_x\n"
        "    _v42_val_tile_cls = np.zeros(_v42_val_n_all, dtype=np.int64)\n"
        "    print(f'[full-run] pre-labelling {_v42_val_n_all} validation tiles...')\n"
        "    for _ti in range(_v42_val_n_all):\n"
        "        _sample_i = _ti // _v42_val_tiles_per\n"
        "        _lti = _ti % _v42_val_tiles_per\n"
        "        _ty, _tx = _lti // _v42_val_ds.tiles_x, _lti % _v42_val_ds.tiles_x\n"
        "        _yy = _ty * pilot_cfg.STRIDE; _xx = _tx * pilot_cfg.STRIDE\n"
        "        _month, _gi, *_ = _v42_val_ds.samples[_sample_i]\n"
        "        _md = _v42_val_ds.phase_data[_month]\n"
        "        _p = np.asarray(_md['X_gpm'][_gi, _yy:_yy+pilot_cfg.PATCH,\n"
        "                                      _xx:_xx+pilot_cfg.PATCH, 0], dtype=np.float32)\n"
        "        _p = np.nan_to_num(_p, nan=0.0).clip(min=0)\n"
        "        _v42_val_tile_cls[_ti] = int(imerg_category(float(_p.max())))\n"
        "    _v42_eval_n = min(int(V42_VAL_EVAL_N), _v42_val_n_all)\n"
        "    _v42_per_cls = max(1, _v42_eval_n // 4)\n"
        "    _v42_rng = np.random.default_rng(0)\n"
        "    _v42_keep = []\n"
        "    for _c in range(4):\n"
        "        _idx_c = np.where(_v42_val_tile_cls == _c)[0]\n"
        "        if len(_idx_c):\n"
        "            _v42_keep.extend(_v42_rng.choice(\n"
        "                _idx_c, size=min(_v42_per_cls, len(_idx_c)), replace=False).tolist())\n"
        "    _v42_keep = sorted(_v42_keep)[:_v42_eval_n]\n"
        "    _v42_val_sub = Subset(_v42_val_ds, _v42_keep)\n"
        "    _v42_val_loader = DataLoader(_v42_val_sub, batch_size=pilot_cfg.BATCH,\n"
        "                                shuffle=False, num_workers=2, pin_memory=True)\n"
        "    print(f'[full-run] Stage-B validation tiles={len(_v42_val_sub)} '\n"
        "          f'class counts={np.bincount(_v42_val_tile_cls[_v42_keep], minlength=4).tolist()}')",
    )
    src = src.replace(
        "    history = []\n"
        "    t_start = time.time()",
        "    history = []\n"
        "    _v42_full_history = []\n"
        "    _v42_best_score = float('inf')\n"
        "    _v42_bad_epochs = 0\n"
        "    t_start = time.time()",
    )
    src = src.replace(
        "        print(f\"  ep{epoch:02d}  {parts}  lr={_scheduler.get_last_lr()[0]:.1e}\")",
        "        _v42_full_history.append(dict(_row, stage='ssl'))\n"
        "        _save_v42_training_checkpoint(\n"
        "            Path(V42_OUTPUT_DIR) / 'full_last.ckpt', V42_FULL_TAG,\n"
        "            pilot_v2, pilot_heads, {}, V42_TRAIN_MONTHS, V42_VAL_MONTHS,\n"
        "            V42_TEST_MONTHS, V42_STAGE_SCHEDULE, 'ssl', epoch,\n"
        "            _v42_best_score, _v42_bad_epochs, _v42_full_history,\n"
        "            optimizer=optimizer, scaler=scaler)\n"
        "        print(f\"  ep{epoch:02d}  {parts}  lr={_scheduler.get_last_lr()[0]:.1e}\")",
    )
    src = src.replace(
        "    print(f\"[pilot] Stage A done: gate FROZEN  (final dry_prec={_gate_dry_prec:.3f})\")",
        "    print(f\"[pilot] Stage A done: gate FROZEN  (final dry_prec={_gate_dry_prec:.3f})\")\n"
        "    _v42_full_history.append({\n"
        "        'tag': PILOT_TAG, 'stage': 'stage_a', 'epoch': STAGE_A_EPOCHS,\n"
        "        'gate_loss': float(np.mean(_g_losses)) if len(_g_losses) else None,\n"
        "        'gate_dry_precision': float(_gate_dry_prec),\n"
        "        'wall_time': time.strftime('%Y-%m-%d %H:%M:%S'),\n"
        "    })\n"
        "    _save_v42_training_checkpoint(\n"
        "        Path(V42_OUTPUT_DIR) / 'full_last.ckpt', V42_FULL_TAG,\n"
        "        pilot_v2, pilot_heads, {}, V42_TRAIN_MONTHS, V42_VAL_MONTHS,\n"
        "        V42_TEST_MONTHS, V42_STAGE_SCHEDULE, 'stage_a', STAGE_A_EPOCHS,\n"
        "        _v42_best_score, _v42_bad_epochs, _v42_full_history,\n"
        "        optimizer=_gate_opt, scaler=None)",
    )
    src = src.replace(
        "        print(f\"  gate ep{_e:02d}  L={np.mean(_g_losses):.4f}  \"\n"
        "              f\"dry_prec={_gate_dry_prec:.3f}  wet_prec={_gate_wet_prec:.3f}  \"\n"
        "              f\"wet_rec={_gate_wet_rec:.3f}\")",
        "        _row = {\n"
        "            'tag': PILOT_TAG, 'stage': 'stage_a', 'epoch': int(_e),\n"
        "            'gate_loss': float(np.mean(_g_losses)),\n"
        "            'gate_dry_precision': float(_gate_dry_prec),\n"
        "            'gate_wet_precision': float(_gate_wet_prec),\n"
        "            'gate_wet_recall': float(_gate_wet_rec),\n"
        "            'wall_time': time.strftime('%Y-%m-%d %H:%M:%S'),\n"
        "        }\n"
        "        _v42_full_history.append(_row)\n"
        "        with open(PILOT_LOG_PATH, 'a', encoding='utf-8') as _f:\n"
        "            print(json.dumps(_row, default=str), file=_f)\n"
        "        _save_v42_training_checkpoint(\n"
        "            Path(V42_OUTPUT_DIR) / 'full_last.ckpt', V42_FULL_TAG,\n"
        "            pilot_v2, pilot_heads, {}, V42_TRAIN_MONTHS, V42_VAL_MONTHS,\n"
        "            V42_TEST_MONTHS, V42_STAGE_SCHEDULE, 'stage_a', _e,\n"
        "            _v42_best_score, _v42_bad_epochs, _v42_full_history,\n"
        "            optimizer=_gate_opt, scaler=_gate_scaler)\n"
        "        print(f\"  gate ep{_e:02d}  L={np.mean(_g_losses):.4f}  \"\n"
        "              f\"dry_prec={_gate_dry_prec:.3f}  wet_prec={_gate_wet_prec:.3f}  \"\n"
        "              f\"wet_rec={_gate_wet_rec:.3f}\")",
    )
    src = src.replace(
        "    DECODER_FT_EPOCHS = 16   # [v35] 12 -> 16: decoder learns dual DEM/no-DEM mode; 4 warmup + 12 asym",
        "    DECODER_FT_EPOCHS = int(V42_STAGE_B_MAX_EPOCHS)   # exact v42 full-run Stage B",
    )
    src = src.replace(
        "    _dec_scaler = _amp_grad_scaler(enabled=pilot_cfg.AMP)\n"
        "    for _e in range(1, DECODER_FT_EPOCHS + 1):",
        "    _dec_scaler = _amp_grad_scaler(enabled=pilot_cfg.AMP)\n"
        "\n"
        "    def _v42_denorm_tensor(_x):\n"
        "        return torch.expm1(_x.float() * _IM_STD + _IM_MU).clamp(min=0.0)\n"
        "\n"
        "    def _v42_inference_physics_mask(_x_him, _gate_prob, _cos_sza):\n"
        "        _b13_last = _x_him[:, -1, 4]\n"
        "        _d_split = _x_him[:, -1, 6]\n"
        "        _g2 = _gate_prob.squeeze(1)\n"
        "        _is_night = (_cos_sza.view(-1, 1, 1) < NIGHT_COS_THR)\n"
        "        _warm_thr = torch.where(\n"
        "            _is_night,\n"
        "            torch.tensor(B13_NIGHT_WARM_NORM, device=_b13_last.device, dtype=_b13_last.dtype),\n"
        "            torch.tensor(B13_WARM_NORM, device=_b13_last.device, dtype=_b13_last.dtype))\n"
        "        _keep_thr = torch.where(\n"
        "            _is_night,\n"
        "            torch.tensor(GATE_HARD_KEEP_THR_NIGHT, device=_g2.device, dtype=_g2.dtype),\n"
        "            torch.tensor(0.55, device=_g2.device, dtype=_g2.dtype))\n"
        "        _fp_mask = (_b13_last > _warm_thr) & (_d_split.abs() < BTD_UNIFORM_NORM) & (_g2 < _keep_thr)\n"
        "        _keep_t = torch.tensor(1.0, device=_g2.device, dtype=_g2.dtype)\n"
        "        _warm = torch.where(_fp_mask,\n"
        "                            torch.tensor(PHYS_SHIELD_SOFT_FLOOR, device=_g2.device, dtype=_g2.dtype),\n"
        "                            _keep_t)\n"
        "        _night_cold = (_is_night & (_b13_last < B13_NIGHT_COLD_NORM) & (_g2 < NIGHT_COLD_KEEP_THR))\n"
        "        _cold = torch.where(_night_cold,\n"
        "                            torch.tensor(NIGHT_COLD_FLOOR, device=_g2.device, dtype=_g2.dtype),\n"
        "                            _keep_t)\n"
        "        return _warm * _cold\n"
        "\n"
        "    @torch.no_grad()\n"
        "    def _v42_stage_b_validate(_epoch):\n"
        "        pilot_v2.eval()\n"
        "        for _hname in ('dem_sft', 'int_cls', 'pixel_wet'):\n"
        "            pilot_heads[_hname].eval()\n"
        "        _true_chunks, _pred_chunks = [], []\n"
        "        for _vb in tqdm(_v42_val_loader, leave=False, desc=f'val stage-b ep{_epoch:02d}'):\n"
        "            _x_him = _vb['x_him'].to(DEVICE, non_blocking=True)\n"
        "            _x_imerg = _vb['x_imerg'].to(DEVICE, non_blocking=True)\n"
        "            _x_dem = _vb['x_dem'].to(DEVICE, non_blocking=True)\n"
        "            _cos_sza_vec = _vb['cos_sza'].to(DEVICE, dtype=torch.float32)\n"
        "            _cos_sza_t = _cos_sza_vec.view(-1, 1, 1, 1)\n"
        "            _dem_w = DEM_NIGHT_FLOOR + (1.0 - DEM_NIGHT_FLOOR) * _cos_sza_t.clamp(0.0, 1.0)\n"
        "            _x_dem_enc = _x_dem * _dem_w\n"
        "            with _amp_autocast(enabled=pilot_cfg.AMP, dtype=torch.float16):\n"
        "                _out = pilot_v2(_x_him, _x_dem_enc)\n"
        "                _pr_raw = _out['imerg']\n"
        "                _b01_last = _x_him[:, -1, 0:1]\n"
        "                _pr_refined = pilot_heads['dem_sft'](_pr_raw, _x_dem,\n"
        "                                                     cos_sza=_cos_sza_t,\n"
        "                                                     b01_last=_b01_last)\n"
        "                _gate_in = build_pixel_gate_input(_x_him, _x_dem)\n"
        "                _gate_prob = torch.sigmoid(pilot_heads['pixel_wet'](_gate_in).float())\n"
        "                _b13_last = _x_him[:, -1, 4:5]\n"
        "                _baseline = b13_baseline_norm(_b13_last)\n"
        "                _cold_thr_norm = (B13_RAIN_THRESH_K - _B13_MU) / _B13_STD\n"
        "                _cold_cloud = (_b13_last < _cold_thr_norm).float()\n"
        "                _high_conf = (_gate_prob > INFER_BASELINE_GATE_THR).float()\n"
        "                _is_day = (_cos_sza_vec.view(-1, 1, 1, 1) >= NIGHT_COS_THR).float()\n"
        "                _add_mask = _cold_cloud * _high_conf * _is_day if INFER_BASELINE_DAYTIME_ONLY else _cold_cloud * _high_conf\n"
        "                _pr_refined = _pr_refined + _baseline * _add_mask\n"
        "            _pred_mm = _v42_denorm_tensor(_pr_refined)\n"
        "            _gate2 = _gate_prob.squeeze(1).clamp(0.0, 1.0)\n"
        "            _gate_thr = torch.where(\n"
        "                _cos_sza_vec.view(-1, 1, 1) < NIGHT_COS_THR,\n"
        "                torch.tensor(V42_INFER_GATE_MIN_NIGHT, device=_gate2.device, dtype=_gate2.dtype),\n"
        "                torch.tensor(V42_INFER_GATE_MIN_DAY, device=_gate2.device, dtype=_gate2.dtype))\n"
        "            _soft_gate = (_gate2 ** float(V42_INFER_GATE_GAMMA)) * (_gate2 >= _gate_thr).float()\n"
        "            _pred_mm = _pred_mm.squeeze(1) * _soft_gate * _v42_inference_physics_mask(_x_him, _gate_prob, _cos_sza_vec)\n"
        "            _true_mm = _v42_denorm_tensor(_x_imerg).squeeze(1)\n"
        "            _t = _true_mm.detach().float().cpu().numpy().reshape(-1)\n"
        "            _p = _pred_mm.detach().float().cpu().numpy().reshape(-1)\n"
        "            if _t.size > int(V42_VAL_PIXELS_PER_BATCH):\n"
        "                _idx = np.linspace(0, _t.size - 1, int(V42_VAL_PIXELS_PER_BATCH), dtype=np.int64)\n"
        "                _t = _t[_idx]; _p = _p[_idx]\n"
        "            _true_chunks.append(_t); _pred_chunks.append(_p)\n"
        "        _true = np.concatenate(_true_chunks).astype(np.float64)\n"
        "        _pred = np.concatenate(_pred_chunks).astype(np.float64)\n"
        "        _r, _rmse, _bias = metrics(_true, _pred)\n"
        "        _csi1 = _safe_csi(_true, _pred, 1.0)\n"
        "        _csi5 = _safe_csi(_true, _pred, 5.0)\n"
        "        _event1 = _event_scores(_true, _pred, 1.0)\n"
        "        _pod1 = float(_event1['pod'])\n"
        "        _far1 = float(_event1['far'])\n"
        "        _csi1_s = float(np.nan_to_num(_csi1, nan=0.0))\n"
        "        _csi5_s = float(np.nan_to_num(_csi5, nan=0.0))\n"
        "        _far1_s = float(np.nan_to_num(_far1, nan=1.0))\n"
        "        _bias_over = max(0.0, float(_bias) - float(V42_VAL_BIAS_SOFT_LIMIT))\n"
        "        _phase_for_score = globals().get('_phase', 'MSE')\n"
        "        if _phase_for_score == 'MSE':\n"
        "            _score = float(_rmse + abs(_bias) + (1.0 - _csi1_s) + 1.5 * (1.0 - _csi5_s) + 0.75 * V42_VAL_FAR1_W * _far1_s)\n"
        "        else:\n"
        "            _score = float(_rmse + 0.8 * abs(_bias) + (1.0 - _csi1_s) + 2.0 * (1.0 - _csi5_s) + V42_VAL_FAR1_W * _far1_s + V42_VAL_BIAS_OVER_W * _bias_over)\n"
        "        return {\n"
        "            'val_r_all': float(_r), 'val_rmse': float(_rmse),\n"
        "            'val_bias': float(_bias), 'val_csi_1': float(_csi1),\n"
        "            'val_csi_5': float(_csi5), 'val_score': _score,\n"
        "            'val_pod_1': float(_pod1), 'val_far_1': float(_far1),\n"
        "            'val_n_pixels': int(len(_true)),\n"
        "        }\n"
        "\n"
        "    for _e in range(1, DECODER_FT_EPOCHS + 1):",
    )
    src = src.replace(
        "        print(f\"  stage-b ep{_e:02d} [{_phase}]  L_reg={np.mean(_losses):.4f}  \"\n"
        "              f\"mean_train_mask_frac={np.mean(_mask_frac):.3f}\")",
        "        print(f\"  stage-b ep{_e:02d} [{_phase}]  L_reg={np.mean(_losses):.4f}  \"\n"
        "              f\"mean_train_mask_frac={np.mean(_mask_frac):.3f}\")\n"
        "        with _ema_swap():\n"
        "            _v42_val = _v42_stage_b_validate(_e)\n"
        "        _v42_stage_b_last_epoch = int(_e)\n"
        "        if _phase == 'ASYM' and not globals().get('_v42_asym_score_active', False):\n"
        "            _v42_best_score = float('inf')\n"
        "            _v42_bad_epochs = 0\n"
        "            _v42_asym_score_active = True\n"
        "            print('[full-run] reset best-score tracking at ASYM transition')\n"
        "        _is_best = _v42_val['val_score'] < (_v42_best_score - float(V42_STAGE_B_MIN_DELTA))\n"
        "        if _is_best:\n"
        "            _v42_best_score = _v42_val['val_score']\n"
        "            _v42_bad_epochs = 0\n"
        "        else:\n"
        "            _v42_bad_epochs += 1\n"
        "        _row = {\n"
        "            'tag': PILOT_TAG, 'stage': 'stage_b', 'epoch': int(_e),\n"
        "            'phase': _phase, 'train_loss': float(np.mean(_losses)),\n"
        "            'mean_train_mask_frac': float(np.mean(_mask_frac)),\n"
        "            'is_best': bool(_is_best), 'best_score': float(_v42_best_score),\n"
        "            'bad_epochs': int(_v42_bad_epochs),\n"
        "            'wall_time': time.strftime('%Y-%m-%d %H:%M:%S'),\n"
        "        }\n"
        "        _row.update(_v42_val)\n"
        "        _v42_full_history.append(_row)\n"
        "        with open(PILOT_LOG_PATH, 'a', encoding='utf-8') as _f:\n"
        "            print(json.dumps(_row, default=str), file=_f)\n"
        "        _save_v42_training_checkpoint(\n"
        "            Path(V42_OUTPUT_DIR) / 'full_last.ckpt', V42_FULL_TAG,\n"
        "            pilot_v2, pilot_heads, _ema_state, V42_TRAIN_MONTHS, V42_VAL_MONTHS,\n"
        "            V42_TEST_MONTHS, V42_STAGE_SCHEDULE, 'stage_b', _e,\n"
        "            _v42_best_score, _v42_bad_epochs, _v42_full_history,\n"
        "            optimizer=_dec_opt, scaler=_dec_scaler, extra={'last_val': _v42_val})\n"
        "        if _is_best:\n"
        "            _save_v42_training_checkpoint(\n"
        "                Path(V42_OUTPUT_DIR) / 'full_best.ckpt', V42_FULL_TAG,\n"
        "                pilot_v2, pilot_heads, _ema_state, V42_TRAIN_MONTHS, V42_VAL_MONTHS,\n"
        "                V42_TEST_MONTHS, V42_STAGE_SCHEDULE, 'stage_b', _e,\n"
        "                _v42_best_score, _v42_bad_epochs, _v42_full_history,\n"
        "                optimizer=_dec_opt, scaler=_dec_scaler, extra={'best_val': _v42_val})\n"
        "        _tag = ' ** BEST **' if _is_best else f'  (bad={_v42_bad_epochs})'\n"
        "        print(f\"  val ep{_e:02d} score={_v42_val['val_score']:.4f} \"\n"
        "              f\"rmse={_v42_val['val_rmse']:.3f} bias={_v42_val['val_bias']:+.3f} \"\n"
        "              f\"csi1={_v42_val['val_csi_1']:.3f} csi5={_v42_val['val_csi_5']:.3f} \"\n"
        "              f\"pod1={_v42_val['val_pod_1']:.3f} far1={_v42_val['val_far_1']:.3f}{_tag}\")",
    )
    src = src.replace(
        "    close_phase(pilot_phase)\n"
        "    del pilot_phase",
        "    close_phase(pilot_phase)\n"
        "    close_phase(_v42_val_phase)\n"
        "    del pilot_phase, _v42_val_phase",
    )
    src = src.replace(
        "from google.colab import runtime as _colab_runtime",
        "raise ImportError('full-run adapter keeps runtime attached')\n        from google.colab import runtime as _colab_runtime",
    )
    # Increase all hardcoded num_workers=2 in the pilot cell source (train loader,
    # shuffle fallback, eval loaders) and the injected val loader to 8.
    # The A100 instance has 167 GB RAM and 12+ CPUs; 2 workers starves the GPU.
    src = src.replace("num_workers=2,", "num_workers=8,")
    return src

def _safe_csi(t, p, thr):
    a = ((p >= thr) & (t >= thr)).sum()
    b = ((p >= thr) & (t <  thr)).sum()
    c = ((p <  thr) & (t >= thr)).sum()
    den = a + b + c
    return float(a / den) if den > 0 else float('nan')

def _event_scores(t, p, thr):
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    valid = np.isfinite(t) & np.isfinite(p)
    t = t[valid]
    p = p[valid]
    if t.size == 0:
        return {'hits': 0, 'misses': 0, 'false_alarms': 0,
                'pod': float('nan'), 'far': float('nan'), 'csi': float('nan')}
    obs = t >= float(thr)
    fcst = p >= float(thr)
    hits = int(np.logical_and(fcst, obs).sum())
    misses = int(np.logical_and(~fcst, obs).sum())
    false_alarms = int(np.logical_and(fcst, ~obs).sum())
    pod = hits / (hits + misses) if (hits + misses) > 0 else float('nan')
    far = false_alarms / (hits + false_alarms) if (hits + false_alarms) > 0 else float('nan')
    csi = hits / (hits + misses + false_alarms) if (hits + misses + false_alarms) > 0 else float('nan')
    return {'hits': hits, 'misses': misses, 'false_alarms': false_alarms,
            'pod': float(pod), 'far': float(far), 'csi': float(csi)}

def _unified_table_metrics(t, p):
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    valid = np.isfinite(t) & np.isfinite(p)
    t = t[valid]
    p = p[valid]
    if t.size == 0:
        return {k: float('nan') for k in
                ('RMSE', 'MAE', 'CC', 'POD@1', 'FAR@1', 'CSI@5', 'P-95')}
    cc, rmse, _ = metrics(t, p)
    mae = float(np.mean(np.abs(p - t)))
    event_1 = _event_scores(t, p, 1.0)
    event_5 = _event_scores(t, p, 5.0)
    wet_pred = p[t >= 0.1]
    p95 = float(np.percentile(wet_pred, 95)) if wet_pred.size else float('nan')
    return {
        'RMSE': float(rmse),
        'MAE': mae,
        'CC': float(cc),
        'POD@1': event_1['pod'],
        'FAR@1': event_1['far'],
        'CSI@5': event_5['csi'],
        'P-95': p95,
    }

def print_full_run_test_metric_table(metrics_out, method_name='SSL-RainNet (proposed)'):
    """Print a Table-1-style row from full-run Apr+Oct test metrics."""
    if not metrics_out:
        print('[full-run] no test metrics available for Table 1-style printout')
        return
    table = None
    if isinstance(metrics_out, dict):
        table = (metrics_out.get('natural_eval', {}).get('unified_table1')
                 or metrics_out.get('unified_table1'))
    if not table:
        print('[full-run] test metrics do not include unified_table1 values')
        return

    cols = ['RMSE', 'MAE', 'CC', 'POD@1', 'FAR@1', 'CSI@5', 'P-95']
    months = metrics_out.get('months', [4, 10]) if isinstance(metrics_out, dict) else [4, 10]
    month_names = {
        1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'May', 6: 'Jun',
        7: 'Jul', 8: 'Aug', 9: 'Sep', 10: 'Oct', 11: 'Nov', 12: 'Dec',
    }
    month_label = '+'.join(month_names.get(int(m), f'{int(m):02d}') for m in months)
    year = getattr(cfg, 'YEAR', None)
    if year is not None:
        month_label = f'{month_label} {int(year)}'
    print(f'\n=== Table 1: Unified Quantitative Comparison (test set: {month_label}) ===')
    hdr = f'{"Method":<28s} | ' + ' | '.join(f'{c:>9s}' for c in cols)
    sep = '-' * len(hdr)
    print(sep)
    print(hdr)
    print(sep)
    cells = []
    for col in cols:
        v = float(table.get(col, float('nan')))
        cells.append(f'{v:9.3f}' if np.isfinite(v) else '      nan')
    print(f'{method_name:<28s} | ' + ' | '.join(cells))
    print(sep)
    print('* full-run printout uses the natural sampled Apr+Oct test subset; '
          '06_evaluation.ipynb remains the final all-method/all-tile table.')

FULL_RUN_SSL_INFERENCE_VERSION = 'v42_full_heads_v2_gate_control'
_FULL_RUN_NIGHT_COS_THR = 0.10


def _full_run_eval_cache_default_dir(config):
    """Default to the same FinalResult/figures/cache folder used by 06_evaluation."""
    him_root = Path(getattr(config, 'HIMAWARI_DIR', '')).expanduser()
    try:
        # /.../RainfallEstimation/Dataset/Himawari -> /.../RainfallEstimation
        if him_root.name.lower() == 'himawari' and him_root.parent.name.lower() == 'dataset':
            project_root = him_root.parent.parent
        else:
            project_root = Path(getattr(config, 'CHECKPOINT_DIR', '.')).expanduser().parent
    except Exception:
        project_root = Path(getattr(config, 'CHECKPOINT_DIR', '.')).expanduser().parent
    return project_root / 'FinalResult' / 'figures' / 'cache'


def _full_run_eval_ckpt_cache_key(path):
    p = Path(path)
    if not p.exists():
        return ''
    st = p.stat()
    return f'{p.resolve()}|{st.st_size}|{int(st.st_mtime)}|infer={FULL_RUN_SSL_INFERENCE_VERSION}'


def _full_run_ssl_ckpt_input_channels(path, hidden=None):
    if hidden is None:
        hidden = int(getattr(cfg, 'CONVLSTM_HIDDEN', 96))
    ck = torch.load(str(path), map_location='cpu', weights_only=False)
    try:
        state = ck.get('model', ck)
        w = state.get('temporal.layers.0.conv.weight')
        if w is None:
            for k, v in state.items():
                if str(k).endswith('temporal.layers.0.conv.weight'):
                    w = v
                    break
        if w is None:
            raise KeyError('temporal.layers.0.conv.weight')
        return int(w.shape[1]) - int(hidden)
    finally:
        del ck


def _full_run_npz_member_shape(path, member):
    """Read a .npy member header from a .npz without loading the array body."""
    member_name = f'{member}.npy'
    with zipfile.ZipFile(path, 'r') as zf:
        if member_name not in zf.namelist():
            return None
        with zf.open(member_name, 'r') as fh:
            version = np.lib.format.read_magic(fh)
            if version == (1, 0):
                shape, _, _ = np.lib.format.read_array_header_1_0(fh)
            else:
                shape, _, _ = np.lib.format.read_array_header_2_0(fh)
            return tuple(int(v) for v in shape)


def _full_run_existing_ssl_cache_matches(cache_path, expected_shape, channels, checkpoint_key):
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return False
    try:
        pred_shape = _full_run_npz_member_shape(cache_path, 'pred')
        true_shape = _full_run_npz_member_shape(cache_path, 'true')
        if pred_shape != tuple(expected_shape) or true_shape != tuple(expected_shape):
            print(f'[full-run-cache] stale ssl cache shape: pred={pred_shape}, '
                  f'true={true_shape}, expected={tuple(expected_shape)}')
            return False
        with np.load(cache_path, allow_pickle=False) as z:
            cached_channels = int(z['input_channels']) if 'input_channels' in z.files else None
            cached_key = str(z['checkpoint_key']) if 'checkpoint_key' in z.files else None
            cached_pipe = str(z['inference_pipeline']) if 'inference_pipeline' in z.files else None
        if cached_channels != int(channels):
            print(f'[full-run-cache] stale ssl cache channels={cached_channels}, expected={channels}')
            return False
        if cached_key != checkpoint_key:
            print('[full-run-cache] stale ssl cache checkpoint key; regenerating')
            return False
        if cached_pipe != FULL_RUN_SSL_INFERENCE_VERSION:
            print(f'[full-run-cache] stale ssl cache pipeline={cached_pipe}; regenerating')
            return False
        return True
    except Exception as e:
        print(f'[full-run-cache] ignoring unreadable ssl cache: {type(e).__name__}: {e}')
        return False


def _full_run_savez_atomic(path, **arrays):
    """Stream arrays into a compressed .npz without materializing memmaps in RAM."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    if tmp.exists():
        tmp.unlink()
    zip_kwargs = dict(mode='w', compression=zipfile.ZIP_DEFLATED, allowZip64=True)
    try:
        with zipfile.ZipFile(tmp, compresslevel=1, **zip_kwargs) as zf:
            for name, arr in arrays.items():
                with zf.open(f'{name}.npy', 'w', force_zip64=True) as fh:
                    np.lib.format.write_array(
                        fh, np.asanyarray(arr), allow_pickle=False)
    except TypeError:
        with zipfile.ZipFile(tmp, **zip_kwargs) as zf:
            for name, arr in arrays.items():
                with zf.open(f'{name}.npy', 'w', force_zip64=True) as fh:
                    np.lib.format.write_array(
                        fh, np.asanyarray(arr), allow_pickle=False)
    os.replace(str(tmp), str(path))


def _full_run_cos_sza_eval(dt64):
    """Exact v42 pilot solar-zenith helper: Auckland centroid, UTC timestamp."""
    ts = (np.datetime64(dt64) - np.datetime64('2000-01-01T12:00:00')) / np.timedelta64(1, 's')
    n = float(ts) / 86400.0
    L = (280.460 + 0.9856474 * n) % 360.0
    g = math.radians((357.528 + 0.9856003 * n) % 360.0)
    lam = math.radians(L + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g))
    eps = math.radians(23.439 - 4e-7 * n)
    decl = math.asin(math.sin(eps) * math.sin(lam))
    gmst = (18.697374558 + 24.06570982441908 * n) % 24.0
    ra_h = (math.degrees(math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam))) / 15.0) % 24.0
    lst = (gmst + 174.75 / 15.0) % 24.0
    H = math.radians(((lst - ra_h) * 15.0))
    lat = math.radians(-36.85)
    return math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(H)


class FullRunV42ChannelAttention(nn.Module):
    def __init__(self, in_ch, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        mid = max(1, int(in_ch) // int(reduction))
        self.fc = nn.Sequential(
            nn.Linear(in_ch, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, in_ch, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class FullRunV42PixelWetHead(nn.Module):
    def __init__(self, in_ch=5):
        super().__init__()
        self.ca = FullRunV42ChannelAttention(in_ch)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, x):
        return self.net(self.ca(x))


class FullRunV42DEMSFTRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.dem_ctx = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
        )
        self.gamma = nn.Conv2d(32, 1, 1)
        self.beta = nn.Conv2d(32, 1, 1)
        nn.init.zeros_(self.gamma.weight); nn.init.zeros_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight); nn.init.zeros_(self.beta.bias)

    def forward(self, pred, dem, cos_sza=None, b01_last=None):
        ctx = self.dem_ctx(dem[:, 0:1])
        g = torch.tanh(self.gamma(ctx))
        b = self.beta(ctx)
        if cos_sza is not None:
            sza_scale = cos_sza.clamp(min=0.0, max=1.0)
        else:
            sza_scale = torch.ones(1, device=pred.device, dtype=pred.dtype)
        if b01_last is not None:
            b01_mean = b01_last.mean(dim=(2, 3), keepdim=True)
            b01_pres = b01_mean.clamp(min=0.0, max=1.0)
        else:
            b01_pres = torch.ones_like(sza_scale)
        day_scale = sza_scale * b01_pres
        return pred * (1.0 + 0.2 * g * day_scale) + 0.1 * b * day_scale


def _full_run_v42_make_heads():
    return nn.ModuleDict({
        'pixel_wet': FullRunV42PixelWetHead(in_ch=5),
        'dem_sft': FullRunV42DEMSFTRefiner(),
    })


class FullRunV42InferenceModel(nn.Module):
    def __init__(self, backbone, heads, stats_obj, config=None):
        super().__init__()
        self.backbone = backbone
        self.heads = heads
        self.im_mu = float(stats_obj['imerg_mean'][0])
        self.im_std = float(stats_obj['imerg_std'][0])
        self.b11_mu = float(stats_obj['him_mean'][3])
        self.b11_std = float(stats_obj['him_std'][3])
        self.b13_mu = float(stats_obj['him_mean'][4])
        self.b13_std = float(stats_obj['him_std'][4])
        self.b13_rain_thresh_k = 225.0
        self.b13_rain_slope = 0.10
        self.infer_baseline_gate_thr = 0.85
        self.infer_baseline_daytime_only = True
        self.gate_gamma = float(getattr(config, 'V42_INFER_GATE_GAMMA', 1.70))
        self.infer_gate_min_day = float(getattr(config, 'V42_INFER_GATE_MIN_DAY', 0.58))
        self.infer_gate_min_night = float(getattr(config, 'V42_INFER_GATE_MIN_NIGHT', 0.68))
        self.gate_hard_keep_thr = 0.55
        self.gate_hard_keep_thr_night = 0.85
        self.phys_shield_soft_floor = 0.40
        self.night_cold_keep_thr = 0.92
        self.night_cold_floor = 0.55
        self.peak_alpha = 1.0
        self.peak_ref_mm = 2.5
        self.b13_warm_norm = (265.0 - self.b13_mu) / self.b13_std
        self.b13_night_warm_norm = (270.0 - self.b13_mu) / self.b13_std
        self.btd_uniform_norm = 1.0 / (0.5 * (self.b11_std + self.b13_std))
        self.b13_night_cold_norm = (258.0 - self.b13_mu) / self.b13_std
        self.b13_rain_thresh_norm = (self.b13_rain_thresh_k - self.b13_mu) / self.b13_std

    def _denorm_imerg_tensor(self, x_norm):
        return torch.expm1(x_norm.float() * self.im_std + self.im_mu).clamp(min=0.0)

    def _b13_baseline_norm(self, b13_last_norm):
        b13_k = b13_last_norm.float() * self.b13_std + self.b13_mu
        rain = ((self.b13_rain_thresh_k - b13_k) * self.b13_rain_slope).clamp(min=0.0)
        return (torch.log1p(rain) - self.im_mu) / self.im_std

    def _build_pixel_gate_input(self, x_him, x_dem):
        b13_last = x_him[:, -1, 4:5]
        d_split_last = x_him[:, -1, 6:7]
        d_wv_last = x_him[:, -1, 7:8]
        b05_last = x_him[:, -1, 1:2]
        dem_elev = x_dem[:, 0:1]
        return torch.cat([b13_last, dem_elev, d_split_last, d_wv_last, b05_last], dim=1)

    def _inference_physics_mask(self, x_him, gate_prob, cos_sza):
        b13_last = x_him[:, -1, 4]
        d_split = x_him[:, -1, 6]
        g2 = gate_prob.squeeze(1)
        is_night = (cos_sza.view(-1, 1, 1) < _FULL_RUN_NIGHT_COS_THR)
        warm_thr = torch.where(
            is_night,
            torch.tensor(self.b13_night_warm_norm, device=b13_last.device, dtype=b13_last.dtype),
            torch.tensor(self.b13_warm_norm, device=b13_last.device, dtype=b13_last.dtype),
        )
        keep_thr = torch.where(
            is_night,
            torch.tensor(self.gate_hard_keep_thr_night, device=g2.device, dtype=g2.dtype),
            torch.tensor(self.gate_hard_keep_thr, device=g2.device, dtype=g2.dtype),
        )
        fp_mask = (b13_last > warm_thr) & (d_split.abs() < self.btd_uniform_norm) & (g2 < keep_thr)
        floor_t = torch.tensor(self.phys_shield_soft_floor, device=g2.device, dtype=g2.dtype)
        keep_t = torch.tensor(1.0, device=g2.device, dtype=g2.dtype)
        warm_mask = torch.where(fp_mask, floor_t, keep_t)

        cold_thr = torch.tensor(self.b13_night_cold_norm, device=b13_last.device, dtype=b13_last.dtype)
        night_keep_thr = torch.tensor(self.night_cold_keep_thr, device=g2.device, dtype=g2.dtype)
        night_cold_fire = is_night & (b13_last < cold_thr) & (g2 < night_keep_thr)
        night_floor_t = torch.tensor(self.night_cold_floor, device=g2.device, dtype=g2.dtype)
        night_cold_mask = torch.where(night_cold_fire, night_floor_t, keep_t)
        return warm_mask * night_cold_mask

    def _peak_sharpen_tensor(self, pred_mm):
        if self.peak_alpha == 1.0:
            return pred_mm
        p = torch.nan_to_num(pred_mm.float(), nan=0.0).clamp(min=0.0)
        ratio = (p / max(self.peak_ref_mm, 1e-6)).clamp(0.0, 10.0)
        return p * (ratio ** (self.peak_alpha - 1.0))

    def forward(self, x_him, x_dem):
        return self.backbone(x_him, x_dem)

    def predict_mm(self, x_him, x_dem, cos_sza):
        cos_sza = cos_sza.to(x_him.device, dtype=torch.float32).view(-1)
        cos_sza_t = cos_sza.view(-1, 1, 1, 1)
        x_dem_enc = x_dem

        pr_raw = self.backbone(x_him, x_dem_enc)['imerg'].float()
        b01_last = x_him[:, -1, 0:1]
        pr_refined = self.heads['dem_sft'](
            pr_raw, x_dem, cos_sza=cos_sza_t, b01_last=b01_last)

        gate_in = self._build_pixel_gate_input(x_him, x_dem)
        gate_prob = torch.sigmoid(self.heads['pixel_wet'](gate_in).float())

        b13_last = x_him[:, -1, 4:5]
        baseline = self._b13_baseline_norm(b13_last)
        cold_cloud = (b13_last < self.b13_rain_thresh_norm).float()
        high_conf = (gate_prob > self.infer_baseline_gate_thr).float()
        if self.infer_baseline_daytime_only:
            add_mask = cold_cloud * high_conf * (cos_sza_t >= _FULL_RUN_NIGHT_COS_THR).float()
        else:
            add_mask = cold_cloud * high_conf
        pr_refined = pr_refined + baseline * add_mask

        pr_mm_phys = self._denorm_imerg_tensor(pr_refined).squeeze(1)
        gate2 = gate_prob.squeeze(1).clamp(0.0, 1.0)
        gate_thr = torch.where(
            cos_sza.view(-1, 1, 1) < _FULL_RUN_NIGHT_COS_THR,
            torch.tensor(self.infer_gate_min_night, device=gate2.device, dtype=gate2.dtype),
            torch.tensor(self.infer_gate_min_day, device=gate2.device, dtype=gate2.dtype),
        )
        soft_mask = (gate2 ** self.gate_gamma) * (gate2 >= gate_thr).float()
        phys_keep = self._inference_physics_mask(x_him, gate_prob, cos_sza)
        return self._peak_sharpen_tensor(pr_mm_phys * soft_mask * phys_keep)


class FullRunV42EvalDataset(SSLDataset):
    """Evaluation-time v42 input builder: 6 bands + split/WV diffs + SZA."""
    def __getitem__(self, idx):
        cfg_ = self.cfg
        P, T = int(cfg_.PATCH), int(cfg_.T)
        sample_i, y, x = self._get_origin(idx)
        month, gi, him_idx, valid = self.samples[sample_i]
        md = self.phase_data[month]

        him_raw = np.zeros((T, P, P, 6), dtype=np.float32)
        for k, hi in enumerate(him_idx):
            if valid[k]:
                chunk = np.asarray(md['X_him'][hi, y:y+P, x:x+P, :6], dtype=np.float32)
                him_raw[k] = np.nan_to_num(chunk, nan=0.0)
        hm = np.asarray(self.stats['him_mean'][:6], dtype=np.float32).reshape(1, 1, 1, 6)
        hs = np.asarray(self.stats['him_std'][:6], dtype=np.float32).reshape(1, 1, 1, 6)
        x_him6 = ((him_raw - hm) / hs).astype(np.float32)

        t0 = md['time_gpm'][gi]
        c_sza = float(_full_run_cos_sza_eval(t0))
        thermal_only = c_sza < _FULL_RUN_NIGHT_COS_THR
        if thermal_only:
            x_him6[..., 0] = 0.0
            x_him6[..., 1] = 0.0

        d_split = x_him6[..., 3:4] - x_him6[..., 4:5]
        d_wv = x_him6[..., 2:3] - x_him6[..., 3:4]
        sza_plane = np.full((T, P, P, 1), 0.0 if thermal_only else c_sza, dtype=np.float32)
        x_him9 = np.concatenate([x_him6, d_split, d_wv, sza_plane], axis=-1)

        imerg_raw = np.asarray(md['X_gpm'][gi, y:y+P, x:x+P, 0], dtype=np.float32)
        imerg_raw = np.nan_to_num(imerg_raw, nan=0.0).clip(0, None)
        imerg_raw = np.where(imerg_raw < 0.1, 0.0, imerg_raw)
        imerg_log = np.log1p(imerg_raw)
        x_imerg = ((imerg_log - self.stats['imerg_mean'][0])
                   / self.stats['imerg_std'][0])[None].astype(np.float32)
        x_dem = self.dem[:, y:y+P, x:x+P].copy()

        return {
            'x_him': torch.from_numpy(x_him9.transpose(0, 3, 1, 2).astype(np.float32)),
            'x_imerg': torch.from_numpy(x_imerg),
            'x_dem': torch.from_numpy(x_dem),
            'mask_him': torch.from_numpy(np.array(valid, dtype=np.bool_)),
            'cos_sza': torch.tensor(c_sza, dtype=torch.float32),
        }


def _full_run_edge_origins_1d(size, patch, stride):
    size = int(size); patch = int(patch); stride = int(stride)
    if patch >= size:
        return (0,)
    last = size - patch
    origins = list(range(0, last + 1, stride))
    if origins[-1] != last:
        origins.append(last)
    return tuple(int(v) for v in origins)


class FullRunEdgeCoverTilesMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tile_y_origins = _full_run_edge_origins_1d(
            self.H, self.cfg.PATCH, self.cfg.STRIDE)
        self.tile_x_origins = _full_run_edge_origins_1d(
            self.W, self.cfg.PATCH, self.cfg.STRIDE)
        self.tiles_y = len(self.tile_y_origins)
        self.tiles_x = len(self.tile_x_origins)

    def _get_origin(self, idx):
        if not self.deterministic_tiles:
            return super()._get_origin(idx)
        tiles_per = self.tiles_y * self.tiles_x
        sample_i = int(idx) // tiles_per
        ti = int(idx) % tiles_per
        ty, tx = ti // self.tiles_x, ti % self.tiles_x
        return sample_i, self.tile_y_origins[ty], self.tile_x_origins[tx]


class FullRunEdgeCoverV42EvalDataset(FullRunEdgeCoverTilesMixin, FullRunV42EvalDataset):
    pass


def _load_full_run_v42_eval_model(ckpt_path, config, stats_obj):
    ckpt_path = Path(ckpt_path)
    ck_channels = _full_run_ssl_ckpt_input_channels(
        ckpt_path, hidden=int(getattr(config, 'CONVLSTM_HIDDEN', 96)))
    eval_cfg = copy.deepcopy(config)
    eval_cfg.CHANNELS_HIM = int(ck_channels)
    if ck_channels != 9:
        raise RuntimeError(
            f'full-run evaluation cache expects the v42 9-channel checkpoint, '
            f'but {ckpt_path} has channels={ck_channels}')

    ck = torch.load(str(ckpt_path), map_location=DEVICE, weights_only=False)
    try:
        if 'heads' not in ck or not ck['heads']:
            raise RuntimeError(
                "full-run evaluation cache requires a v42 checkpoint with ckpt['heads']")
        backbone = SSLRainNet(eval_cfg).to(DEVICE)
        state = dict(ck['model'])
        ema_state = ck.get('ema_state') or {}
        ema_model_applied = 0
        for k, v in ema_state.items():
            if not str(k).startswith('pilot_v2.'):
                continue
            mk = str(k)[len('pilot_v2.'):]
            if mk in state and tuple(state[mk].shape) == tuple(v.shape):
                state[mk] = v.to(DEVICE)
                ema_model_applied += 1
        backbone.load_state_dict(state, strict=False)

        heads = _full_run_v42_make_heads().to(DEVICE)
        head_state = dict(ck['heads'])
        ema_heads_applied = 0
        for k, v in ema_state.items():
            if not str(k).startswith('heads.'):
                continue
            hk = str(k)[len('heads.'):]
            if hk in head_state and tuple(head_state[hk].shape) == tuple(v.shape):
                head_state[hk] = v.to(DEVICE)
                ema_heads_applied += 1
        wanted = heads.state_dict()
        filtered = {
            k: v.to(DEVICE) for k, v in head_state.items()
            if k in wanted and tuple(v.shape) == tuple(wanted[k].shape)
        }
        missing = [p for p in ('pixel_wet.', 'dem_sft.')
                   if not any(str(k).startswith(p) for k in filtered)]
        if missing:
            raise RuntimeError(f'full-run v42 checkpoint heads are missing prefixes: {missing}')
        heads.load_state_dict(filtered, strict=False)
        print(f'[full-run-cache] using SSL inference pipeline: {FULL_RUN_SSL_INFERENCE_VERSION}')
        print(f'[full-run-cache] applied EMA tensors: '
              f'backbone={ema_model_applied}, heads={ema_heads_applied}')
        model = FullRunV42InferenceModel(backbone, heads, stats_obj, config=eval_cfg).to(DEVICE).eval()
        return model, int(ck_channels), eval_cfg
    finally:
        del ck


@torch.no_grad()
def write_full_run_ssl_eval_cache(ckpt_path, config=None, stats_obj=None,
                                  test_months=FULL_V42_TEST_MONTHS,
                                  cache_dir=None, batch_size=None,
                                  num_workers=None, overwrite=False):
    """Generate the proposed-model-only cache consumed by 06_evaluation.ipynb."""
    if config is None:
        config = cfg
    _sync_runtime_globals(config, label='full-run-cache')
    if stats_obj is None:
        stats_obj = compute_stats(config)

    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f'full-run SSL checkpoint not found: {ckpt_path}')
    cache_dir = Path(cache_dir) if cache_dir is not None else _full_run_eval_cache_default_dir(config)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / 'ssl_rainnet_test_arrays.npz'

    ck_channels = _full_run_ssl_ckpt_input_channels(
        ckpt_path, hidden=int(getattr(config, 'CONVLSTM_HIDDEN', 96)))
    checkpoint_key = _full_run_eval_ckpt_cache_key(ckpt_path)

    phase = None
    pred_mmap = true_mmap = None
    tmp_pred = cache_dir / 'ssl_rainnet_test_arrays.pred.tmp.npy'
    tmp_true = cache_dir / 'ssl_rainnet_test_arrays.true.tmp.npy'
    try:
        phase = load_phase(list(test_months), config)
        dem_arr = load_dem(config, stats_obj)
        eval_cfg = copy.deepcopy(config)
        eval_cfg.CHANNELS_HIM = int(ck_channels)
        dataset = FullRunEdgeCoverV42EvalDataset(
            phase, dem_arr, stats_obj, eval_cfg,
            training=False, deterministic_tiles=True)
        expected_shape = (len(dataset), int(config.PATCH), int(config.PATCH))
        print(f'[full-run-cache] SSL test dataset: {len(dataset)} tiles, '
              f'channels={ck_channels}, cache={cache_path}')
        print(f'[full-run-cache] edge-cover tile origins '
              f'y={dataset.tile_y_origins} x={dataset.tile_x_origins}')

        if (not overwrite and _full_run_existing_ssl_cache_matches(
                cache_path, expected_shape, ck_channels, checkpoint_key)):
            print(f'[full-run-cache] reuse existing ssl_rainnet cache: {cache_path}')
            return {
                'cache_path': str(cache_path),
                'shape': tuple(int(v) for v in expected_shape),
                'checkpoint_key': checkpoint_key,
                'reused': True,
            }

        for tmp in (tmp_pred, tmp_true):
            if tmp.exists():
                tmp.unlink()
        pred_mmap = np.lib.format.open_memmap(
            tmp_pred, mode='w+', dtype=np.float32, shape=expected_shape)
        true_mmap = np.lib.format.open_memmap(
            tmp_true, mode='w+', dtype=np.float32, shape=expected_shape)

        model, _, _ = _load_full_run_v42_eval_model(ckpt_path, config, stats_obj)
        batch_size = int(batch_size or getattr(config, 'FULL_RUN_EVAL_CACHE_BATCH', 80))
        num_workers = int(num_workers if num_workers is not None
                          else getattr(config, 'FULL_RUN_EVAL_CACHE_NUM_WORKERS', 1))
        pin = bool(torch.cuda.is_available() and num_workers > 0)
        loader_kwargs = dict(batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin)
        if num_workers > 0:
            loader_kwargs['persistent_workers'] = True
            loader_kwargs['prefetch_factor'] = 1
        print(f'[full-run-cache] running proposed-model tile inference: '
              f'batch={batch_size} workers={num_workers} pin_memory={pin}')
        loader = DataLoader(dataset, **loader_kwargs)
        offset = 0
        amp_enabled = bool(getattr(config, 'AMP', True) and torch.cuda.is_available())
        for batch in tqdm(loader, desc='full-run-cache-ssl', leave=False):
            x_him = batch['x_him'].to(DEVICE, dtype=torch.float32, non_blocking=True)
            x_dem = batch['x_dem'].to(DEVICE, dtype=torch.float32, non_blocking=True)
            cos_sza = batch['cos_sza'].to(DEVICE, dtype=torch.float32, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=amp_enabled, dtype=torch.float16):
                pred_mm = model.predict_mm(x_him, x_dem, cos_sza)
            pred_np = pred_mm.float().cpu().numpy()
            true_np = denorm_imerg(batch['x_imerg'].numpy(), stats_obj)
            n = int(pred_np.shape[0])
            pred_mmap[offset:offset+n] = pred_np.astype(np.float32, copy=False)
            true_mmap[offset:offset+n] = true_np.astype(np.float32, copy=False)
            offset += n
        pred_mmap.flush()
        true_mmap.flush()
        if offset != expected_shape[0]:
            raise RuntimeError(f'cache inference wrote {offset} tiles, expected {expected_shape[0]}')

        sidx = np.arange(expected_shape[0], dtype=np.int64)
        _full_run_savez_atomic(
            cache_path,
            pred=pred_mmap,
            true=true_mmap,
            sidx=sidx,
            input_channels=np.asarray(int(ck_channels), dtype=np.int64),
            checkpoint_key=np.asarray(str(checkpoint_key)),
            checkpoint_path=np.asarray(str(ckpt_path)),
            inference_pipeline=np.asarray(FULL_RUN_SSL_INFERENCE_VERSION),
        )
        print(f'[full-run-cache] saved ssl_rainnet cache: {cache_path}')
        return {
            'cache_path': str(cache_path),
            'shape': tuple(int(v) for v in expected_shape),
            'checkpoint_key': checkpoint_key,
            'reused': False,
        }
    finally:
        try:
            del pred_mmap, true_mmap
        except Exception:
            pass
        for tmp in (tmp_pred, tmp_true):
            try:
                if tmp.exists():
                    tmp.unlink()
            except Exception as e:
                print(f'[full-run-cache] warning: failed to delete temp {tmp}: {e}')
        if phase is not None:
            close_phase(phase)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _write_v42_split_plots(prefix, out_dir, arrays, env, eval_sub):
    import matplotlib.pyplot as plt
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    y_true = arrays['patch_true']
    y_pred = arrays['patch_pred']
    pix_true = arrays['pix_true']
    pix_pred = arrays['pix_pred']
    sza = arrays['sza']
    dem = arrays['dem']
    b13 = arrays['b13']
    labels = arrays['labels']
    night_thr = env['NIGHT_COS_THR']
    day = sza >= night_thr
    night = ~day
    wet = y_true > 0.1
    csi = {thr: _safe_csi(pix_true, pix_pred, thr) for thr in (0.1, 1.0, 5.0)}
    r_all, rmse_all, bias_all = metrics(pix_true, pix_pred)
    r_wet, _, _ = metrics(pix_true[wet[:len(pix_true)]] if len(wet) == len(pix_true) else pix_true[pix_true > 0.1],
                          pix_pred[wet[:len(pix_pred)]] if len(wet) == len(pix_pred) else pix_pred[pix_true > 0.1])
    if not np.isfinite(r_wet):
        wet_pix = pix_true > 0.1
        r_wet, _, _ = metrics(pix_true[wet_pix], pix_pred[wet_pix])

    fig = plt.figure(figsize=(15, 10))
    for idx, (mask, title) in enumerate([(day, 'DAY'), (night, 'NIGHT')], start=1):
        ax = fig.add_subplot(2, 3, idx)
        if mask.sum() > 0:
            ax.hexbin(y_true[mask], y_pred[mask], gridsize=25, cmap='YlOrRd', mincnt=1)
        lim = max(6.0, float(np.nanmax(y_true)) + 0.5 if len(y_true) else 6.0)
        ax.plot([0, lim], [0, lim], 'k--', lw=1)
        r, rmse, _ = metrics(y_true[mask], y_pred[mask]) if mask.sum() else (np.nan, np.nan, np.nan)
        ax.set_title(f'{title}  r={r:.3f}  RMSE={rmse:.2f}')
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_xlabel('IMERG true'); ax.set_ylabel('SSL-RainNet pred')

    ax = fig.add_subplot(2, 3, 3)
    hmax = max(1.0, float(np.nanmax([np.nanmax(y_true), np.nanmax(y_pred)])) + 0.5)
    ax.hist(np.nan_to_num(y_true), bins=40, range=(0, hmax), alpha=0.55, label='IMERG true')
    ax.hist(np.nan_to_num(y_pred), bins=40, range=(0, hmax), alpha=0.55, label='pred')
    ax.axvline(float(np.percentile(y_pred, 95)), color='red', ls='--', lw=1)
    ax.set_title('predicted-range histogram'); ax.legend(fontsize=8)

    ax = fig.add_subplot(2, 3, 4)
    ax.bar(['0.1', '1', '5'], [csi[0.1], csi[1.0], csi[5.0]], color='#2196f3')
    ax.set_ylim(0, max(0.5, np.nanmax(list(csi.values())) + 0.1))
    ax.set_title('CSI thresholds'); ax.set_ylabel('CSI')

    ax = fig.add_subplot(2, 3, 5)
    counts = np.bincount(labels.astype(np.int64), minlength=4)
    ax.bar(['none', 'light', 'mod', 'heavy'], counts, color=['#d4e6f1', '#2196f3', '#4caf50', '#f44336'])
    ax.set_title('stratified class counts')

    ax = fig.add_subplot(2, 3, 6)
    text = (
        f'pixel r={r_all:.3f}\n'
        f'pixel r_wet={r_wet:.3f}\n'
        f'RMSE={rmse_all:.3f} mm/hr\n'
        f'bias={bias_all:+.3f} mm/hr\n'
        f'p95={np.percentile(y_pred, 95):.3f} mm/hr'
    )
    ax.text(0.05, 0.95, text, va='top', ha='left', fontsize=12)
    ax.axis('off')
    fig.tight_layout()
    p = out_dir / f'{prefix}_summary.png'
    fig.savefig(p, dpi=150, bbox_inches='tight'); plt.close(fig)

    plim = max(6.0, float(np.nanpercentile(pix_true, 99.5)) + 0.5)
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    ax.hexbin(pix_true, pix_pred, gridsize=55, cmap='YlOrRd', bins='log',
              extent=[0, plim, 0, plim])
    ax.plot([0, plim], [0, plim], 'k--', lw=1)
    ax.set_xlabel('IMERG true pixel (mm/hr)')
    ax.set_ylabel('SSL-RainNet pred pixel (mm/hr)')
    ax.set_title(f'Pixel ALL  r={r_all:.3f}  RMSE={rmse_all:.3f}  bias={bias_all:+.3f}')
    fig.tight_layout()
    p = out_dir / f'{prefix}_pixel_scatter.png'
    fig.savefig(p, dpi=150, bbox_inches='tight'); plt.close(fig)

    err = y_pred - y_true
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].scatter(dem, err, s=6, alpha=0.35)
    axes[0, 0].set_title('patch error vs DEM'); axes[0, 0].set_xlabel('DEM elev norm'); axes[0, 0].set_ylabel('pred-true')
    axes[0, 1].scatter(b13, err, s=6, alpha=0.35)
    axes[0, 1].set_title('patch error vs B13'); axes[0, 1].set_xlabel('B13 norm')
    axes[1, 0].scatter(sza, err, s=6, alpha=0.35)
    axes[1, 0].set_title('patch error vs cos(SZA)'); axes[1, 0].set_xlabel('cos(SZA)')
    axes[1, 1].bar(['CSI@0.1', 'CSI@1', 'CSI@5'], [csi[0.1], csi[1.0], csi[5.0]])
    axes[1, 1].set_title('CSI diagnostics')
    fig.tight_layout()
    p = out_dir / f'{prefix}_diagnostics.png'
    fig.savefig(p, dpi=150, bbox_inches='tight'); plt.close(fig)

    _write_v42_triptych(prefix, out_dir, env, eval_sub, arrays, night_only=False)
    _write_v42_triptych(prefix, out_dir, env, eval_sub, arrays, night_only=True)

def _write_v42_triptych(prefix, out_dir, env, eval_sub, arrays, night_only=False):
    import matplotlib.pyplot as plt
    sza = arrays['sza']
    y_true = arrays['patch_true']
    night_thr = env['NIGHT_COS_THR']
    if night_only:
        pool = np.where(sza < night_thr)[0]
        fname = f'{prefix}_night_random5.png'
        if len(pool) == 0:
            fig, ax = plt.subplots(figsize=(8, 2))
            ax.text(0.5, 0.5, 'No night samples in split subset', ha='center', va='center')
            ax.axis('off')
            fig.savefig(Path(out_dir) / fname, dpi=150, bbox_inches='tight'); plt.close(fig)
            return
        rng = np.random.default_rng(42)
        pick = np.sort(rng.choice(pool, size=min(5, len(pool)), replace=False))
    else:
        day = np.where(sza >= night_thr)[0]
        night = np.where(sza < night_thr)[0]
        pick = []
        if len(day):
            pick.append(int(day[np.argmax(y_true[day])]))
        if len(night):
            pick.append(int(night[np.argmax(y_true[night])]))
        if len(day) and len(pick) < 3:
            pick.append(int(day[len(day) // 2]))
        pick = np.array(pick, dtype=int)
        fname = f'{prefix}_triptychs.png'
    if len(pick) == 0:
        return
    fig, axes = plt.subplots(len(pick), 3, figsize=(10, 3.2 * len(pick)))
    if len(pick) == 1:
        axes = axes[None]
    with env['_ema_swap']():
        for row, idx in enumerate(pick):
            b = eval_sub[int(idx)]
            pred = env['pred_single'](env['pilot_v2'], b)
            b01 = b['x_him'].numpy()[-1, 0]
            true = env['denorm_imerg'](b['x_imerg'].unsqueeze(0).numpy(), env['stats'])[0]
            axes[row, 0].imshow(np.nan_to_num(b01), cmap='gray')
            axes[row, 0].set_title(f'idx={int(idx)} B01', fontsize=9)
            axes[row, 1].imshow(np.nan_to_num(true), cmap='Blues',
                                vmin=0, vmax=max(1.0, float(np.nanmax(true))))
            axes[row, 1].set_title(f'IMERG true mean={np.nanmean(true):.2f} max={np.nanmax(true):.2f}', fontsize=8)
            axes[row, 2].imshow(np.nan_to_num(pred), cmap='Blues',
                                vmin=0, vmax=max(1.0, float(np.nanmax(pred))))
            axes[row, 2].set_title(f'pred mean={np.nanmean(pred):.2f} max={np.nanmax(pred):.2f}', fontsize=8)
            for ax in axes[row]:
                ax.axis('off')
    fig.tight_layout()
    fig.savefig(Path(out_dir) / fname, dpi=150, bbox_inches='tight'); plt.close(fig)

def evaluate_v42_months(env, config, stats_obj, months, split_name,
                        output_dir='Result/full_run', tag=FULL_V42_TAG):
    """Evaluate the trained v42 model on a month split and save pilot-style outputs."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f'{tag}_{split_name}'
    phase = load_phase(list(months), config)
    try:
        PilotDataset = env['PilotDataset']
        pilot_cfg = env['pilot_cfg']
        eval_ds = PilotDataset(phase, env['dem'], stats_obj, pilot_cfg,
                               training=False, deterministic_tiles=True)
        n_all = len(eval_ds)
        tiles_per = eval_ds.tiles_y * eval_ds.tiles_x
        tile_cls = np.zeros(n_all, dtype=np.int64)
        for ti in tqdm(range(n_all), desc=f'label-{split_name}', leave=False):
            sample_i = ti // tiles_per
            lti = ti % tiles_per
            ty, tx = lti // eval_ds.tiles_x, lti % eval_ds.tiles_x
            yy = ty * pilot_cfg.STRIDE; xx = tx * pilot_cfg.STRIDE
            month, gi, *_ = eval_ds.samples[sample_i]
            md = eval_ds.phase_data[month]
            patch = np.asarray(md['X_gpm'][gi, yy:yy+pilot_cfg.PATCH,
                                           xx:xx+pilot_cfg.PATCH, 0], dtype=np.float32)
            patch = np.nan_to_num(patch, nan=0.0).clip(min=0)
            tile_cls[ti] = int(env['imerg_category'](float(patch.max())))

        eval_n = min(1024, n_all)
        per_cls = max(1, eval_n // 4)
        rng = np.random.default_rng(0)
        keep = []
        for c in range(4):
            idx_c = np.where(tile_cls == c)[0]
            if len(idx_c):
                keep.extend(rng.choice(idx_c, size=min(per_cls, len(idx_c)),
                                       replace=False).tolist())
        keep = sorted(keep)[:eval_n]
        eval_sub = Subset(eval_ds, keep)
        rng_nat = np.random.default_rng(1)
        nat_idx = np.sort(rng_nat.choice(n_all, size=min(1024, n_all), replace=False))
        eval_sub_nat = Subset(eval_ds, nat_idx.tolist())
        loader = DataLoader(eval_sub, batch_size=pilot_cfg.BATCH, shuffle=False,
                            num_workers=pilot_cfg.NUM_WORKERS, pin_memory=True)
        loader_nat = DataLoader(eval_sub_nat, batch_size=pilot_cfg.BATCH, shuffle=False,
                                num_workers=pilot_cfg.NUM_WORKERS, pin_memory=True)
        with env['_ema_swap']():
            vals = env['collect_pilot'](env['pilot_v2'], use_v5_heads=True,
                                        eval_loader_inst=loader,
                                        desc=f'collect-{split_name}')
            vals_nat = env['collect_pilot'](env['pilot_v2'], use_v5_heads=True,
                                            eval_loader_inst=loader_nat,
                                            desc=f'collect-{split_name}-nat')
        arrays = {
            'features': vals[0], 'labels': vals[1],
            'patch_true': vals[2], 'patch_pred': vals[3],
            'dem': vals[4], 'b13': vals[5], 'sza': vals[6],
            'pix_true': vals[7], 'pix_pred': vals[8],
            'fp_mask_fraction': vals[9],
        }
        pix_true = arrays['pix_true'].astype(np.float64)
        pix_pred = arrays['pix_pred'].astype(np.float64)
        wet_pix = pix_true > 0.1
        r_all, rmse_px, bias_px = metrics(pix_true, pix_pred)
        r_wet, _, _ = metrics(pix_true[wet_pix], pix_pred[wet_pix])
        csi = {thr: _safe_csi(pix_true, pix_pred, thr) for thr in (0.1, 1.0, 5.0)}
        nat_true = vals_nat[7].astype(np.float64)
        nat_pred = vals_nat[8].astype(np.float64)
        nat_wet = nat_true > 0.1
        nat_csi = {thr: _safe_csi(nat_true, nat_pred, thr) for thr in (0.1, 1.0, 5.0)}
        nat_r_all, nat_rmse, nat_bias = metrics(nat_true, nat_pred)
        nat_r_wet, _, _ = metrics(nat_true[nat_wet], nat_pred[nat_wet])
        unified_balanced = _unified_table_metrics(pix_true, pix_pred)
        unified_natural = _unified_table_metrics(nat_true, nat_pred)
        metrics_out = {
            'tag': tag,
            'split': split_name,
            'months': list(months),
            'eval_n': int(len(eval_sub)),
            'class_counts_patch': np.bincount(arrays['labels'].astype(np.int64), minlength=4).tolist(),
            'pixel': {
                'n': int(len(pix_true)), 'r_all': float(r_all),
                'r_wet': float(r_wet), 'rmse': float(rmse_px),
                'bias': float(bias_px),
                'csi_0.1': float(csi[0.1]), 'csi_1': float(csi[1.0]),
                'csi_5': float(csi[5.0]),
            },
            'unified_table1': unified_balanced,
            'pred_range': {
                'p50': float(np.percentile(arrays['patch_pred'], 50)),
                'p95': float(np.percentile(arrays['patch_pred'], 95)),
                'p99': float(np.percentile(arrays['patch_pred'], 99)),
                'max': float(np.max(arrays['patch_pred'])),
            },
            'natural_eval': {
                'n_patches': int(len(eval_sub_nat)),
                'pixel': {
                    'n': int(len(nat_true)), 'r_all': float(nat_r_all),
                    'r_wet': float(nat_r_wet), 'rmse': float(nat_rmse),
                    'bias': float(nat_bias),
                    'csi_0.1': float(nat_csi[0.1]), 'csi_1': float(nat_csi[1.0]),
                    'csi_5': float(nat_csi[5.0]),
                },
                'unified_table1': unified_natural,
            },
            'wall_time': time.strftime('%Y-%m-%d %H:%M:%S'),
        }
        metrics_path = out_dir / (
            'full_metrics_val_Jan_Jul.json' if split_name == 'val'
            else 'full_metrics_test_Apr_Oct.json'
        )
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics_out, f, indent=2)
        _write_v42_split_plots(prefix, out_dir, arrays, env, eval_sub)
        if split_name == 'test':
            print_full_run_test_metric_table(metrics_out)
        return metrics_out
    finally:
        try:
            del loader, loader_nat, eval_sub, eval_sub_nat, eval_ds
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        close_phase(phase)

def plot_v42_training_diagnostics(output_dir, pilot_root='Result/pilot'):
    """Generate post-training diagnostic figures from full_train_log.jsonl.

    Saves six figures into ``<output_dir>/diagnostics/`` and prints verdicts on
    training health. Designed to be called immediately after Stage B finishes,
    before any evaluation, so unhealthy runs are caught early.

    The verdict heuristics check whether `is_best` fired during ASYM phase,
    whether the final CSI@5 regressed from peak, and whether ASYM made any
    real progress. Returns a dict with the parsed history and verdict list.
    """
    import matplotlib.pyplot as plt
    out_dir = Path(output_dir)
    pilot_dir = Path(pilot_root) if pilot_root else None
    fig_dir = out_dir / 'diagnostics'
    fig_dir.mkdir(parents=True, exist_ok=True)

    def _load_jsonl(path):
        p = Path(path)
        if not p.exists():
            return []
        rows = []
        with open(p, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return rows

    def _split_stages(rows):
        ssl_rows = [r for r in rows if 'stage' not in r and 'losses' in r]
        a_rows = [r for r in rows if r.get('stage') == 'stage_a']
        b_rows = [r for r in rows if r.get('stage') == 'stage_b']
        return ssl_rows, a_rows, b_rows

    full_rows = _load_jsonl(out_dir / 'full_train_log.jsonl')
    pilot_rows = []
    if pilot_dir and pilot_dir.exists():
        pilot_log = next(iter(pilot_dir.glob('pilot_log_pilot02_v42*.jsonl')), None)
        if pilot_log is not None:
            pilot_rows = _load_jsonl(pilot_log)
    ssl_f, sa_f, sb_f = _split_stages(full_rows)
    ssl_p, sa_p, sb_p = _split_stages(pilot_rows)

    print(f'[diag] full: SSL={len(ssl_f)}/12  stageA={len(sa_f)}/6  stageB={len(sb_f)}/16')
    print(f'[diag] pilot baseline: SSL={len(ssl_p)}  stageA={len(sa_p)}  stageB={len(sb_p)}')

    if ssl_f:
        keys = ['inpaint', 'infonce', 'wetdry', 'dcsp']
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
        for ax, k in zip(axes.flat, keys):
            ax.plot([r['epoch'] for r in ssl_f], [r['losses'][k] for r in ssl_f],
                    'o-', lw=2, color='C0', label='full')
            if ssl_p:
                ax.plot([r['epoch'] for r in ssl_p], [r['losses'][k] for r in ssl_p],
                        's--', lw=1.5, color='C1', alpha=0.7, label='pilot')
            ax.set_title(f'SSL: {k}')
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
            ax.set_xlabel('epoch')
            ax.set_ylabel('loss')
        fig.suptitle('SSL pretraining losses (full vs pilot)', y=1.02, fontsize=13)
        fig.tight_layout()
        fig.savefig(fig_dir / 'fig1_ssl_losses.png', dpi=130, bbox_inches='tight')
        plt.close(fig)

    if sa_f:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        ep = [r['epoch'] for r in sa_f]
        axes[0].plot(ep, [r['gate_loss'] for r in sa_f], 'o-', label='full')
        if sa_p:
            ep_p = [r['epoch'] for r in sa_p]
            axes[0].plot(ep_p, [r['gate_loss'] for r in sa_p], 's--', alpha=0.7, label='pilot')
        axes[0].set_title('Stage A: gate_loss')
        axes[0].set_xlabel('epoch')
        axes[0].grid(alpha=0.3)
        axes[0].legend()
        for k, lbl in [('gate_dry_precision', 'dry_prec'),
                       ('gate_wet_precision', 'wet_prec'),
                       ('gate_wet_recall', 'wet_recall')]:
            axes[1].plot(ep, [r[k] for r in sa_f], 'o-', label=f'full {lbl}')
            if sa_p:
                axes[1].plot(ep_p, [r[k] for r in sa_p], 's--', alpha=0.6, label=f'pilot {lbl}')
        axes[1].axhline(0.92, ls=':', color='red', label='dry_prec gate (0.92)')
        axes[1].set_title('Stage A: gate precision/recall')
        axes[1].set_xlabel('epoch')
        axes[1].set_ylim(0, 1.02)
        axes[1].grid(alpha=0.3)
        axes[1].legend(fontsize=8, loc='lower right')
        fig.tight_layout()
        fig.savefig(fig_dir / 'fig2_stage_a.png', dpi=130, bbox_inches='tight')
        plt.close(fig)

    asym_start = None
    if sb_f:
        ep = [r['epoch'] for r in sb_f]
        tl = [r['train_loss'] for r in sb_f]
        asym_start = next((r['epoch'] for r in sb_f if r['phase'] == 'ASYM'), None)
        bests = [(r['epoch'], r) for r in sb_f if r.get('is_best')]
        metrics = [('val_score', 'val_score (lower=better)'),
                   ('val_rmse', 'val RMSE (mm/hr)'),
                   ('val_bias', 'val bias (mm/hr)'),
                   ('val_csi_1', 'val CSI@1'),
                   ('val_csi_5', 'val CSI@5'),
                   ('val_far_1', 'val FAR@1 (lower=better)')]
        fig, axes = plt.subplots(3, 2, figsize=(14, 11))
        ax_iter = iter(axes.flat)
        ax = next(ax_iter)
        ax.plot(ep, tl, 'o-', lw=2, color='C0', label='full train_loss')
        if sb_p:
            ax.plot([r['epoch'] for r in sb_p], [r['train_loss'] for r in sb_p],
                    's--', alpha=0.7, color='C1', label='pilot train_loss')
        if asym_start is not None:
            ax.axvspan(asym_start - 0.5, max(ep) + 0.5, alpha=0.08, color='red',
                       label='ASYM phase')
        ax.set_title('Stage B: train_loss (jump at MSE->ASYM is expected; flat plateau = bad)')
        ax.set_xlabel('epoch')
        ax.set_ylabel('train loss')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        for ax, (k, title) in zip(ax_iter, metrics):
            v = [np.nan if r.get(k) is None else r.get(k) for r in sb_f]
            ax.plot(ep, v, 'o-', lw=2, color='C0', label='full')
            if sb_p:
                ax.plot([r['epoch'] for r in sb_p],
                        [np.nan if r.get(k) is None else r.get(k) for r in sb_p],
                        's--', alpha=0.7, color='C1', label='pilot')
            if k == 'val_csi_5':
                ax.axhline(0.10, ls=':', color='red', label='go/no-go 0.10')
            if k == 'val_rmse':
                ax.axhline(1.30, ls=':', color='red', label='go/no-go 1.30')
            if k == 'val_bias':
                ax.axhline(0.15, ls=':', color='red')
                ax.axhline(-0.05, ls=':', color='red')
            if k == 'val_far_1':
                ax.axhline(0.50, ls=':', color='red', label='watch 0.50')
            if asym_start is not None:
                ax.axvspan(asym_start - 0.5, max(ep) + 0.5, alpha=0.08, color='red')
            for be, br in bests:
                bv = br.get(k)
                if bv is None:
                    continue
                ax.scatter([be], [bv], s=140, marker='*', color='gold',
                           edgecolor='black', zorder=5,
                           label='is_best' if be == bests[0][0] else None)
            ax.set_title(f'Stage B: {title}')
            ax.set_xlabel('epoch')
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8, loc='best')
        fig.suptitle('Stage B Diagnostics - full vs pilot v42', y=1.00, fontsize=14)
        fig.tight_layout()
        fig.savefig(fig_dir / 'fig3_stage_b.png', dpi=130, bbox_inches='tight')
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        ax = axes[0]
        ax.plot(ep, [r.get('bad_epochs', 0) for r in sb_f], 'o-', color='crimson',
                label='bad_epochs')
        ax.axhline(4, ls=':', color='black', label='patience=4 (no break in code)')
        if asym_start is not None:
            ax.axvspan(asym_start - 0.5, max(ep) + 0.5, alpha=0.08, color='red')
        ax.set_title('bad_epochs (eval checkpoint is controlled by FULL_RUN_EVAL_CHECKPOINT)')
        ax.set_xlabel('epoch')
        ax.grid(alpha=0.3)
        ax.legend()
        ax = axes[1]
        csi5 = [r.get('val_csi_5', 0) for r in sb_f]
        rmse = [r.get('val_rmse', 0) for r in sb_f]
        bias = [abs(r.get('val_bias', 0)) for r in sb_f]
        far1 = [np.nan_to_num(r.get('val_far_1', 0.0), nan=0.0) for r in sb_f]
        ax.stackplot(ep,
                     [r + b for r, b in zip(rmse, bias)],
                     [2.0 * (1 - c) for c in csi5],
                     [float(getattr(cfg, 'V42_VAL_FAR1_W', 3.0)) * f for f in far1],
                     labels=['RMSE+|bias|', '2*(1-CSI@5)', 'FAR@1 penalty'], alpha=0.7)
        ax.set_title('val_score decomposition (balanced extremes vs false alarms)')
        ax.set_xlabel('epoch')
        ax.set_ylabel('contribution to val_score')
        ax.grid(alpha=0.3)
        ax.legend(loc='upper left', fontsize=9)
        if asym_start is not None:
            ax.axvspan(asym_start - 0.5, max(ep) + 0.5, alpha=0.08, color='red')
        fig.tight_layout()
        fig.savefig(fig_dir / 'fig4_score_decomp.png', dpi=130, bbox_inches='tight')
        plt.close(fig)

    def _load_metrics(p):
        p = Path(p)
        if not p.exists():
            return None
        with open(p, 'r', encoding='utf-8') as f:
            return json.load(f)

    mt = _load_metrics(out_dir / 'full_metrics_train.json')
    mv = _load_metrics(out_dir / 'full_metrics_val_Jan_Jul.json')
    ms = _load_metrics(out_dir / 'full_metrics_test_Apr_Oct.json')
    mp = None
    if pilot_dir is not None:
        mp = _load_metrics(pilot_dir / 'pilot_metrics_pilot02_v42_cdf_match.json')
    splits = [(n, m) for n, m in [('train', mt), ('val Jan+Jul', mv),
                                  ('test Apr+Oct', ms), ('pilot v42', mp)]
              if m and 'pred_range' in m]
    if splits:
        fig, ax = plt.subplots(figsize=(10, 5))
        quantiles = ['p50', 'p95', 'p99', 'max']
        x = np.arange(len(quantiles))
        width = 0.8 / len(splits)
        for i, (name, m) in enumerate(splits):
            ax.bar(x + i * width, [m['pred_range'].get(q, 0) for q in quantiles],
                   width, label=name)
        ax.set_xticks(x + width * (len(splits) - 1) / 2)
        ax.set_xticklabels(quantiles)
        ax.axhline(2.30, ls=':', color='red', label='p95 go/no-go (2.30)')
        ax.set_ylabel('mm/hr')
        ax.set_title('Prediction distribution: full vs pilot')
        ax.grid(alpha=0.3, axis='y')
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / 'fig5_pred_distribution.png', dpi=130, bbox_inches='tight')
        plt.close(fig)

    if any([mt, mv, ms]):
        rows_tbl = []
        for name, m in [('train', mt), ('val', mv), ('test', ms), ('pilot v42', mp)]:
            if not m:
                continue
            px = m.get('pixel', {})
            rows_tbl.append([name,
                             px.get('rmse', np.nan), px.get('bias', np.nan),
                             px.get('r_wet', np.nan), px.get('csi_0.1', np.nan),
                             px.get('csi_1', np.nan), px.get('csi_5', np.nan),
                             m.get('pred_range', {}).get('p95', np.nan)])
        cols = ['split', 'RMSE', 'bias', 'r_wet', 'CSI@0.1', 'CSI@1', 'CSI@5', 'pred p95']
        fig, ax = plt.subplots(figsize=(11, 0.7 + 0.45 * len(rows_tbl)))
        ax.axis('off')
        cell_text = [[r[0]] + [f'{v:.3f}' if isinstance(v, float) and np.isfinite(v) else '-'
                               for v in r[1:]] for r in rows_tbl]
        table = ax.table(cellText=cell_text, colLabels=cols, loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        ax.set_title('Final metrics summary', pad=10, fontsize=13)
        fig.tight_layout()
        fig.savefig(fig_dir / 'fig6_summary_table.png', dpi=130, bbox_inches='tight')
        plt.close(fig)

    verdict = []
    print('\n=== Training-health verdicts ===')
    if sb_f:
        csi5_seq = [r.get('val_csi_5', 0) for r in sb_f]
        rmse_seq = [r.get('val_rmse', 0) for r in sb_f]
        bad_seq = [r.get('bad_epochs', 0) for r in sb_f]
        n_run = len(sb_f)
        n_asym = sum(1 for r in sb_f if r['phase'] == 'ASYM')
        bests_ep = [r['epoch'] for r in sb_f if r.get('is_best')]
        last_best = max(bests_ep) if bests_ep else None
        print(f'  Stage B epochs run     : {n_run}/16  (ASYM: {n_asym}/12)')
        print(f'  is_best last fired at  : epoch {last_best}')
        print(f'  CSI@5 trajectory       : start={csi5_seq[0]:.3f}  '
              f'peak={max(csi5_seq):.3f}  final={csi5_seq[-1]:.3f}')
        print(f'  bad_epochs at end      : {bad_seq[-1]}')
        final_csi5 = csi5_seq[-1]
        peak_csi5 = max(csi5_seq)
        completed = (n_run >= 16 and n_asym >= 12)
        stale_global_best = last_best is not None and last_best <= 4
        if stale_global_best and completed and final_csi5 >= 0.10 and peak_csi5 - final_csi5 <= 0.02:
            print('  global best note       : full_best is from MSE; set '
                  'FULL_RUN_EVAL_CHECKPOINT=\"last\" only if you want the '
                  'extreme-rain operating point')
        elif stale_global_best:
            verdict.append('best ckpt selected during MSE phase and final ASYM '
                           'checkpoint did not pass heavy-rain checks')
        if max(csi5_seq) - csi5_seq[-1] > 0.02:
            verdict.append('CSI@5 was higher mid-run than at end - last ckpt regressed')
        if n_asym >= 8 and abs(rmse_seq[-1] - rmse_seq[3]) < 0.05 and max(csi5_seq) < 0.10:
            verdict.append('ASYM phase made no real progress - heavy-rain signal too '
                           'dilute (Fix 2: lower cdf_match_w, raise heavy_rain_mae, '
                           'reweight sampler)')
        if max(csi5_seq) < 0.10:
            verdict.append('CSI@5 never crossed 0.10 go/no-go threshold')
        if not verdict:
            print('  >>> Training looks healthy. Safe to proceed to evaluation.')
        else:
            print('  >>> TRAINING NEEDS ATTENTION:')
            for v in verdict:
                print(f'        - {v}')
    print(f'\n[diag] figures saved to {fig_dir}/')
    return {
        'history': {'ssl': ssl_f, 'stage_a': sa_f, 'stage_b': sb_f},
        'asym_start': asym_start,
        'verdict': verdict,
        'fig_dir': str(fig_dir),
    }


def _write_full_run_summary(output_dir, val_metrics, test_metrics, tag):
    out_dir = Path(output_dir)
    summary = out_dir / 'full_run_summary.md'
    def row(name, m):
        p = m['pixel']
        return (f"| {name} | {p['rmse']:.3f} | {p['bias']:+.3f} | "
                f"{p['r_wet']:.3f} | {p['csi_0.1']:.3f} | "
                f"{p['csi_1']:.3f} | {p['csi_5']:.3f} |")
    text = [
        f'# Full Run Summary - {tag}',
        '',
        f'Generated: {time.strftime("%Y-%m-%d %H:%M:%S")}',
        '',
        '| Split | RMSE | bias | r_wet | CSI@0.1 | CSI@1 | CSI@5 |',
        '|:--|--:|--:|--:|--:|--:|--:|',
        row('Validation Jan+Jul', val_metrics),
        row('Test Apr+Oct', test_metrics),
        '',
        'Outputs include summary, pixel scatter, diagnostics, triptychs, and night-random5 figures for validation and test splits.',
    ]
    with open(summary, 'w', encoding='utf-8') as f:
        f.write('\n'.join(text) + '\n')
    return str(summary)

def run_v42_full_training(config=None, stats_obj=None,
                          train_months=FULL_V42_TRAIN_MONTHS,
                          val_months=FULL_V42_VAL_MONTHS,
                          test_months=FULL_V42_TEST_MONTHS,
                          output_dir='Result/full_run',
                          tag=FULL_V42_TAG):
    """Run the exact frozen v42 pilot recipe on the full split.

    This adapter deliberately uses the v42 pilot notebook cell as source of truth
    and only patches months, paths, scratch loading, runtime-disconnect behavior,
    and monitoring. Final validation/test evaluation uses the validation-selected
    checkpoint by default; set ``config.FULL_RUN_EVAL_CHECKPOINT = 'last'`` to
    evaluate the completed 16-epoch Stage-B extreme-rain operating point.
    """
    global cfg
    if config is None:
        config = cfg
    _sync_runtime_globals(config, label='full-run')
    if stats_obj is None:
        stats_obj = compute_stats(config)
    train_set, val_set, test_set = set(train_months), set(val_months), set(test_months)
    assert train_set.isdisjoint(val_set), 'train/val month overlap'
    assert train_set.isdisjoint(test_set), 'train/test month overlap'
    assert val_set.isdisjoint(test_set), 'val/test month overlap'

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale_name in (
        'full_best.ckpt', 'full_last.ckpt', 'full_train_log.jsonl',
        'full_metrics_train.json', 'full_metrics_val_Jan_Jul.json',
        'full_metrics_test_Apr_Oct.json', 'full_run_summary.md',
    ):
        stale_path = out_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()
    for stale_pattern in (f'{tag}_val_*.png', f'{tag}_test_*.png'):
        for stale_path in out_dir.glob(stale_pattern):
            stale_path.unlink()
    old_ckpt_dir = config.CHECKPOINT_DIR
    config.CHECKPOINT_DIR = str(out_dir)
    cfg = config

    env = dict(globals())
    requested_stage_b = int(getattr(config, 'V42_STAGE_B_MAX_EPOCHS', 16))
    stage_b_max = 16
    if requested_stage_b != stage_b_max:
        print(f'[full-run] exact v42 replay overrides Stage B '
              f'{requested_stage_b} -> {stage_b_max} epochs')
    config.V42_STAGE_B_MAX_EPOCHS = stage_b_max
    stage_schedule = {'ssl': 12, 'stage_a': 6, 'stage_b': stage_b_max}
    env.update({
        'RUN_PILOT': True,
        'V42_TRAIN_TAG': f'{tag}_train',
        'V42_FULL_TAG': tag,
        'V42_TRAIN_MONTHS': tuple(train_months),
        'V42_VAL_MONTHS': tuple(val_months),
        'V42_TEST_MONTHS': tuple(test_months),
        'V42_OUTPUT_DIR': str(out_dir),
        'V42_STAGE_B_MAX_EPOCHS': stage_b_max,
        'V42_STAGE_B_PATIENCE': int(getattr(config, 'V42_STAGE_B_PATIENCE', 4)),
        'V42_STAGE_B_MIN_DELTA': float(getattr(config, 'V42_STAGE_B_MIN_DELTA', 0.002)),
        'V42_VAL_EVAL_N': int(getattr(config, 'V42_VAL_EVAL_N', 1024)),
        'V42_VAL_PIXELS_PER_BATCH': int(getattr(config, 'V42_VAL_PIXELS_PER_BATCH', 200000)),
        'V42_BALANCED_CDF_MATCH_W': float(getattr(config, 'V42_BALANCED_CDF_MATCH_W', 0.10)),
        'V42_BALANCED_HEAVY_RAIN_W': float(getattr(config, 'V42_BALANCED_HEAVY_RAIN_W', 1.70)),
        'V42_BALANCED_FALSE_RAIN_W': float(getattr(config, 'V42_BALANCED_FALSE_RAIN_W', 0.35)),
        'V42_VAL_FAR1_W': float(getattr(config, 'V42_VAL_FAR1_W', 3.00)),
        'V42_VAL_BIAS_OVER_W': float(getattr(config, 'V42_VAL_BIAS_OVER_W', 2.00)),
        'V42_VAL_BIAS_SOFT_LIMIT': float(getattr(config, 'V42_VAL_BIAS_SOFT_LIMIT', 0.10)),
        'V42_GATE_POS_WEIGHT_CAP': float(getattr(config, 'V42_GATE_POS_WEIGHT_CAP', 6.00)),
        'V42_GATE_NONRAIN_W': float(getattr(config, 'V42_GATE_NONRAIN_W', 1.20)),
        'V42_GATE_HEAVY_W': float(getattr(config, 'V42_GATE_HEAVY_W', 1.50)),
        'V42_GATE_NIGHT_FP_W': float(getattr(config, 'V42_GATE_NIGHT_FP_W', 1.20)),
        'V42_REG_GATE_PASS_THR': float(getattr(config, 'V42_REG_GATE_PASS_THR', 0.62)),
        'V42_INFER_GATE_GAMMA': float(getattr(config, 'V42_INFER_GATE_GAMMA', 1.70)),
        'V42_INFER_GATE_MIN_DAY': float(getattr(config, 'V42_INFER_GATE_MIN_DAY', 0.58)),
        'V42_INFER_GATE_MIN_NIGHT': float(getattr(config, 'V42_INFER_GATE_MIN_NIGHT', 0.68)),
        'V42_STAGE_SCHEDULE': stage_schedule,
        'cfg': config,
        'stats': stats_obj,
        'dem': load_dem(config, stats_obj),
    })
    source = _prepare_v42_full_source(_load_v42_pilot_cell_source())
    try:
        exec(compile(source, str(_v42_pilot_notebook_path()), 'exec'), env)
        completed_stage_b = int(env.get('_v42_stage_b_last_epoch', env.get('_e', 0)))
        if completed_stage_b < stage_b_max:
            if 'pilot_v2' in env and 'pilot_heads' in env:
                _save_v42_training_checkpoint(
                    out_dir / 'full_last.ckpt', tag, env['pilot_v2'],
                    env['pilot_heads'], env.get('_ema_state', {}), train_months,
                    val_months, test_months, stage_schedule, 'stage_b_incomplete',
                    completed_stage_b, float(env.get('_v42_best_score', float('inf'))),
                    int(env.get('_v42_bad_epochs', 0)),
                    env.get('_v42_full_history', []),
                    optimizer=env.get('_dec_opt'), scaler=env.get('_dec_scaler'),
                    extra={'finalized': False, 'incomplete': True})
            msg = (f'Stage B incomplete: expected {stage_b_max}, '
                   f'got {completed_stage_b}. Final metrics/plots were not written.')
            print(f'[full-run] {msg}')
            raise RuntimeError(msg)

        _save_v42_training_checkpoint(
            out_dir / 'full_last.ckpt', tag, env['pilot_v2'], env['pilot_heads'],
            env.get('_ema_state', {}), train_months, val_months, test_months,
            stage_schedule, 'final', completed_stage_b,
            float(env.get('_v42_best_score', float('inf'))),
            int(env.get('_v42_bad_epochs', 0)),
            env.get('_v42_full_history', []),
            optimizer=env.get('_dec_opt'), scaler=env.get('_dec_scaler'),
            extra={'finalized': True, 'exact_v42_replay': True})
        print(f'[full-run] saved {out_dir / "full_last.ckpt"}')

        try:
            plot_v42_training_diagnostics(out_dir, pilot_root='Result/pilot')
        except Exception as e:
            print(f'[full-run] diagnostics failed (non-fatal): {e}')

        best_path = out_dir / 'full_best.ckpt'
        if best_path.exists():
            print(f'[full-run] informational best checkpoint saved: {best_path}')
        else:
            print('[full-run] no informational full_best.ckpt was saved')

        eval_policy = str(getattr(config, 'FULL_RUN_EVAL_CHECKPOINT', 'best')).lower()
        eval_ckpt_path = None
        if eval_policy in ('best', 'full_best', 'validation_best'):
            if best_path.exists():
                eval_ckpt_path = best_path
            else:
                print('[full-run] requested best checkpoint for final eval, but full_best.ckpt is missing; using full_last')
                eval_ckpt_path = out_dir / 'full_last.ckpt'
        elif eval_policy in ('last', 'full_last', 'final'):
            eval_ckpt_path = out_dir / 'full_last.ckpt'
        else:
            print(f'[full-run] unknown FULL_RUN_EVAL_CHECKPOINT={eval_policy!r}; using full_best if available')
            eval_ckpt_path = best_path if best_path.exists() else (out_dir / 'full_last.ckpt')

        if eval_ckpt_path is not None and Path(eval_ckpt_path).exists():
            _eval_ckpt = torch.load(eval_ckpt_path, map_location=DEVICE, weights_only=False)
            env['pilot_v2'].load_state_dict(_eval_ckpt['model'])
            env['pilot_heads'].load_state_dict(_eval_ckpt['heads'])
            env['_ema_state'] = {
                k: v.to(DEVICE) for k, v in _eval_ckpt.get('ema_state', {}).items()
            }
            print(f'[full-run] final eval checkpoint: {eval_ckpt_path} '
                  f'(epoch={_eval_ckpt.get("epoch", "?")} stage={_eval_ckpt.get("stage", "?")})')
            del _eval_ckpt
        else:
            print('[full-run] final eval uses in-memory completed Stage-B state')

        val_metrics = evaluate_v42_months(env, config, stats_obj, val_months,
                                          'val', out_dir, tag)
        test_metrics = evaluate_v42_months(env, config, stats_obj, test_months,
                                           'test', out_dir, tag)
        eval_cache = None
        if bool(getattr(config, 'FULL_RUN_WRITE_EVAL_CACHE', True)):
            try:
                eval_cache = write_full_run_ssl_eval_cache(
                    eval_ckpt_path if eval_ckpt_path is not None else (out_dir / 'full_last.ckpt'),
                    config=config,
                    stats_obj=stats_obj,
                    test_months=test_months,
                    cache_dir=getattr(config, 'FULL_RUN_EVAL_CACHE_DIR', None),
                    batch_size=int(getattr(config, 'FULL_RUN_EVAL_CACHE_BATCH', 80)),
                    num_workers=int(getattr(config, 'FULL_RUN_EVAL_CACHE_NUM_WORKERS', 1)),
                    overwrite=bool(getattr(config, 'FULL_RUN_EVAL_CACHE_OVERWRITE', False)),
                )
            except Exception as e:
                print(f'[full-run] proposed-model eval cache failed (non-fatal): '
                      f'{type(e).__name__}: {e}')
        summary_path = _write_full_run_summary(out_dir, val_metrics, test_metrics, tag)
        print(f'[full-run] summary -> {summary_path}')
        return {'env': env, 'val': val_metrics, 'test': test_metrics,
                'summary_path': summary_path, 'eval_cache': eval_cache}
    finally:
        config.CHECKPOINT_DIR = old_ckpt_dir

# =============================================================================
# v42 eval-from-checkpoint and resume helpers
# =============================================================================

def _prepare_v42_eval_source(src):
    """Patch pilot cell to skip all training and load weights from V42_CKPT_PATH."""
    src = src.replace(
        "PILOT_TAG      = 'pilot02_v42_cdf_match'",
        "PILOT_TAG      = V42_TRAIN_TAG",
    )
    src = src.replace(
        "PILOT_LOG_PATH = str(Path(cfg.CHECKPOINT_DIR) / f'pilot_log_{PILOT_TAG}.jsonl')",
        "PILOT_LOG_PATH = str(Path(V42_OUTPUT_DIR) / 'full_train_log.jsonl')",
    )
    src = src.replace(
        "PILOT_METRICS_PATH = str(Path(cfg.CHECKPOINT_DIR) / f'pilot_metrics_{PILOT_TAG}.json')",
        "PILOT_METRICS_PATH = str(Path(V42_OUTPUT_DIR) / 'full_metrics_train.json')",
    )
    src = src.replace(
        "PILOT_MONTHS   = [2, 3, 4, 5]    # Feb-May 2025 (4 months for diversity)",
        "PILOT_MONTHS   = list(V42_TRAIN_MONTHS)    # eval-ckpt: minimal phase (val months)",
    )
    src = src.replace(
        "pilot_phase = _load_phase_safe(PILOT_MONTHS, pilot_cfg)",
        "pilot_phase = load_phase(PILOT_MONTHS, pilot_cfg)",
    )
    src = src.replace(
        "    DECODER_FT_EPOCHS = 16   # [v35] 12 -> 16: decoder learns dual DEM/no-DEM mode; 4 warmup + 12 asym",
        "    DECODER_FT_EPOCHS = int(V42_STAGE_B_MAX_EPOCHS)   # eval-ckpt (loop will be skipped)",
    )
    src = src.replace(
        "from google.colab import runtime as _colab_runtime",
        "raise ImportError('eval-from-ckpt keeps runtime attached')\n        from google.colab import runtime as _colab_runtime",
    )
    # Skip all three training loops
    src = src.replace(
        "for epoch in range(1, PILOT_EPOCHS + 1):",
        "for epoch in range(0):  # eval-ckpt: SSL training skipped",
    )
    src = src.replace(
        "for _e in range(1, STAGE_A_EPOCHS + 1):",
        "for _e in range(0):  # eval-ckpt: Stage A training skipped",
    )
    # Inject checkpoint loading after EMA state init, before _ema_swap is defined
    src = src.replace(
        "    _ema_state = {k: p.detach().clone() for k, p in _dec_pairs}\n"
        "    @contextmanager\n"
        "    def _ema_swap():",
        "    _ema_state = {k: p.detach().clone() for k, p in _dec_pairs}\n"
        "    _v42_ckpt = torch.load(V42_CKPT_PATH, map_location=DEVICE, weights_only=False)\n"
        "    pilot_v2.load_state_dict(_v42_ckpt['model'])\n"
        "    pilot_heads.load_state_dict(_v42_ckpt['heads'])\n"
        "    _ema_state = {k: v.to(DEVICE) for k, v in _v42_ckpt['ema_state'].items()}\n"
        "    print(f'[eval-ckpt] loaded epoch={_v42_ckpt[\"epoch\"]} "
        "stage={_v42_ckpt[\"stage\"]} from {V42_CKPT_PATH}')\n"
        "    del _v42_ckpt\n"
        "    @contextmanager\n"
        "    def _ema_swap():",
    )
    # Skip Stage B loop (match 2-line context to avoid ambiguity with Stage A)
    src = src.replace(
        "    _dec_scaler = _amp_grad_scaler(enabled=pilot_cfg.AMP)\n"
        "    for _e in range(1, DECODER_FT_EPOCHS + 1):",
        "    _dec_scaler = _amp_grad_scaler(enabled=pilot_cfg.AMP)\n"
        "    for _e in range(0):  # eval-ckpt: Stage B training skipped",
    )
    return src


def run_v42_eval_from_checkpoint(ckpt_path, config=None, stats_obj=None,
                                  val_months=FULL_V42_VAL_MONTHS,
                                  test_months=FULL_V42_TEST_MONTHS,
                                  output_dir='Result/full_run',
                                  tag=FULL_V42_TAG):
    """Evaluate a saved checkpoint without any training.

    Loads model + EMA state from ckpt_path, then runs evaluate_v42_months on
    val and test splits. Uses only the val months for the pilot_phase (to
    minimise memory) — training data is not loaded.
    """
    global cfg
    if config is None:
        config = cfg
    _sync_runtime_globals(config, label='eval-ckpt')
    if stats_obj is None:
        stats_obj = compute_stats(config)

    ckpt_path = _resolve_v42_checkpoint_path(
        ckpt_path, config=config, output_dir=output_dir, label='eval-ckpt')

    ckpt_meta = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    ckpt_epoch = ckpt_meta.get('epoch', '?')
    ckpt_stage = ckpt_meta.get('stage', '?')
    del ckpt_meta
    print(f'[eval-ckpt] checkpoint: epoch={ckpt_epoch} stage={ckpt_stage} '
          f'path={ckpt_path}')

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    old_ckpt_dir = config.CHECKPOINT_DIR
    config.CHECKPOINT_DIR = str(out_dir)
    cfg = config

    env = dict(globals())
    stage_b_max = 16
    env.update({
        'RUN_PILOT': True,
        'V42_TRAIN_TAG': f'{tag}_train',
        'V42_FULL_TAG': tag,
        'V42_TRAIN_MONTHS': tuple(val_months),   # minimal phase — no training data
        'V42_VAL_MONTHS': tuple(val_months),
        'V42_TEST_MONTHS': tuple(test_months),
        'V42_OUTPUT_DIR': str(out_dir),
        'V42_STAGE_B_MAX_EPOCHS': stage_b_max,
        'V42_STAGE_B_PATIENCE': int(getattr(config, 'V42_STAGE_B_PATIENCE', 4)),
        'V42_STAGE_B_MIN_DELTA': float(getattr(config, 'V42_STAGE_B_MIN_DELTA', 0.002)),
        'V42_VAL_EVAL_N': int(getattr(config, 'V42_VAL_EVAL_N', 1024)),
        'V42_VAL_PIXELS_PER_BATCH': int(getattr(config, 'V42_VAL_PIXELS_PER_BATCH', 200000)),
        'V42_STAGE_SCHEDULE': {'ssl': 12, 'stage_a': 6, 'stage_b': stage_b_max},
        'V42_CKPT_PATH': str(ckpt_path),
        'cfg': config,
        'stats': stats_obj,
        'dem': load_dem(config, stats_obj),
    })

    source = _prepare_v42_eval_source(_load_v42_pilot_cell_source())
    try:
        exec(compile(source, str(_v42_pilot_notebook_path()), 'exec'), env)
        val_metrics = evaluate_v42_months(env, config, stats_obj, val_months,
                                          'val', out_dir, tag)
        test_metrics = evaluate_v42_months(env, config, stats_obj, test_months,
                                           'test', out_dir, tag)
        eval_cache = None
        if bool(getattr(config, 'FULL_RUN_WRITE_EVAL_CACHE', True)):
            try:
                eval_cache = write_full_run_ssl_eval_cache(
                    ckpt_path,
                    config=config,
                    stats_obj=stats_obj,
                    test_months=test_months,
                    cache_dir=getattr(config, 'FULL_RUN_EVAL_CACHE_DIR', None),
                    batch_size=int(getattr(config, 'FULL_RUN_EVAL_CACHE_BATCH', 80)),
                    num_workers=int(getattr(config, 'FULL_RUN_EVAL_CACHE_NUM_WORKERS', 1)),
                    overwrite=bool(getattr(config, 'FULL_RUN_EVAL_CACHE_OVERWRITE', False)),
                )
            except Exception as e:
                print(f'[eval-ckpt] proposed-model eval cache failed (non-fatal): '
                      f'{type(e).__name__}: {e}')
        summary_path = _write_full_run_summary(out_dir, val_metrics, test_metrics, tag)
        print(f'[eval-ckpt] summary -> {summary_path}')
        return {'env': env, 'val': val_metrics, 'test': test_metrics,
                'summary_path': summary_path, 'eval_cache': eval_cache}
    finally:
        config.CHECKPOINT_DIR = old_ckpt_dir
        cfg = config


def _apply_v42_resume_patches(src):
    """Apply resume patches on top of already-full-run-patched source.

    Skips SSL and Stage A, loads checkpoint after optimizer/scaler init, and
    changes Stage B loop to start from V42_RESUME_FROM_EPOCH + 1.
    """
    # Skip SSL training loop
    src = src.replace(
        "for epoch in range(1, PILOT_EPOCHS + 1):",
        "for epoch in range(0):  # resume: SSL training skipped",
    )
    # Skip Stage A training loop
    src = src.replace(
        "for _e in range(1, STAGE_A_EPOCHS + 1):",
        "for _e in range(0):  # resume: Stage A training skipped",
    )
    # Inject checkpoint loading after _dec_scaler is created (optimizer is now available).
    # _prepare_v42_full_source injected _v42_denorm_tensor right after _dec_scaler.
    src = src.replace(
        "    _dec_scaler = _amp_grad_scaler(enabled=pilot_cfg.AMP)\n"
        "\n"
        "    def _v42_denorm_tensor(_x):\n",
        "    _dec_scaler = _amp_grad_scaler(enabled=pilot_cfg.AMP)\n"
        "    _v42_resume_ckpt = torch.load(V42_CKPT_PATH, map_location=DEVICE, weights_only=False)\n"
        "    pilot_v2.load_state_dict(_v42_resume_ckpt['model'])\n"
        "    pilot_heads.load_state_dict(_v42_resume_ckpt['heads'])\n"
        "    _ema_state = {k: v.to(DEVICE) for k, v in _v42_resume_ckpt['ema_state'].items()}\n"
        "    _v42_full_history = list(_v42_resume_ckpt.get('history', []))\n"
        "    _v42_best_score = float(_v42_resume_ckpt.get('best_score', float('inf')))\n"
        "    _v42_bad_epochs = int(_v42_resume_ckpt.get('bad_epochs', 0))\n"
        "    if _v42_resume_ckpt.get('optimizer') is not None:\n"
        "        _dec_opt.load_state_dict(_v42_resume_ckpt['optimizer'])\n"
        "    if _v42_resume_ckpt.get('scaler') is not None:\n"
        "        _dec_scaler.load_state_dict(_v42_resume_ckpt['scaler'])\n"
        "    print(f'[resume] loaded: epoch={_v42_resume_ckpt[\"epoch\"]} "
        "best={_v42_best_score:.4f} bad={_v42_bad_epochs}')\n"
        "    del _v42_resume_ckpt\n"
        "\n"
        "    def _v42_denorm_tensor(_x):\n",
    )
    # Change Stage B loop start to resume epoch + 1
    src = src.replace(
        "    for _e in range(1, DECODER_FT_EPOCHS + 1):\n"
        "        _use_asym = (_e > WARMUP_EPOCHS)",
        "    for _e in range(V42_RESUME_FROM_EPOCH + 1, DECODER_FT_EPOCHS + 1):\n"
        "        _use_asym = (_e > WARMUP_EPOCHS)",
    )
    return src


def run_v42_stage_b_resume(ckpt_path, config=None, stats_obj=None,
                            val_months=FULL_V42_VAL_MONTHS,
                            test_months=FULL_V42_TEST_MONTHS,
                            output_dir='Result/full_run',
                            tag=FULL_V42_TAG):
    """Resume Stage B training from a checkpoint and evaluate.

    Skips SSL and Stage A (weights loaded from checkpoint), then continues
    Stage B from ckpt epoch+1 to epoch 16 with full monitoring and checkpointing.
    Evaluates val and test on completion.
    """
    global cfg
    if config is None:
        config = cfg
    _sync_runtime_globals(config, label='resume')
    if stats_obj is None:
        stats_obj = compute_stats(config)

    ckpt_path = _resolve_v42_checkpoint_path(
        ckpt_path, config=config, output_dir=output_dir, label='resume')

    ckpt_meta = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    train_months = tuple(ckpt_meta.get('train_months', FULL_V42_TRAIN_MONTHS))
    resume_epoch = int(ckpt_meta.get('epoch', 0))
    del ckpt_meta

    stage_b_max = 16
    remaining = stage_b_max - resume_epoch
    if remaining <= 0:
        print(f'[resume] checkpoint already at epoch {resume_epoch}/{stage_b_max}, '
              f'running eval only')
        return run_v42_eval_from_checkpoint(
            ckpt_path, config=config, stats_obj=stats_obj,
            val_months=val_months, test_months=test_months,
            output_dir=output_dir, tag=tag)

    print(f'[resume] Stage B epoch {resume_epoch} -> {stage_b_max} '
          f'({remaining} epochs remaining), train_months={train_months}')

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    old_ckpt_dir = config.CHECKPOINT_DIR
    config.CHECKPOINT_DIR = str(out_dir)
    cfg = config

    env = dict(globals())
    stage_schedule = {'ssl': 12, 'stage_a': 6, 'stage_b': stage_b_max}
    env.update({
        'RUN_PILOT': True,
        'V42_TRAIN_TAG': f'{tag}_train',
        'V42_FULL_TAG': tag,
        'V42_TRAIN_MONTHS': tuple(train_months),
        'V42_VAL_MONTHS': tuple(val_months),
        'V42_TEST_MONTHS': tuple(test_months),
        'V42_OUTPUT_DIR': str(out_dir),
        'V42_STAGE_B_MAX_EPOCHS': stage_b_max,
        'V42_STAGE_B_PATIENCE': int(getattr(config, 'V42_STAGE_B_PATIENCE', 4)),
        'V42_STAGE_B_MIN_DELTA': float(getattr(config, 'V42_STAGE_B_MIN_DELTA', 0.002)),
        'V42_VAL_EVAL_N': int(getattr(config, 'V42_VAL_EVAL_N', 1024)),
        'V42_VAL_PIXELS_PER_BATCH': int(getattr(config, 'V42_VAL_PIXELS_PER_BATCH', 200000)),
        'V42_BALANCED_CDF_MATCH_W': float(getattr(config, 'V42_BALANCED_CDF_MATCH_W', 0.10)),
        'V42_BALANCED_HEAVY_RAIN_W': float(getattr(config, 'V42_BALANCED_HEAVY_RAIN_W', 1.70)),
        'V42_BALANCED_FALSE_RAIN_W': float(getattr(config, 'V42_BALANCED_FALSE_RAIN_W', 0.35)),
        'V42_VAL_FAR1_W': float(getattr(config, 'V42_VAL_FAR1_W', 3.00)),
        'V42_VAL_BIAS_OVER_W': float(getattr(config, 'V42_VAL_BIAS_OVER_W', 2.00)),
        'V42_VAL_BIAS_SOFT_LIMIT': float(getattr(config, 'V42_VAL_BIAS_SOFT_LIMIT', 0.10)),
        'V42_GATE_POS_WEIGHT_CAP': float(getattr(config, 'V42_GATE_POS_WEIGHT_CAP', 6.00)),
        'V42_GATE_NONRAIN_W': float(getattr(config, 'V42_GATE_NONRAIN_W', 1.20)),
        'V42_GATE_HEAVY_W': float(getattr(config, 'V42_GATE_HEAVY_W', 1.50)),
        'V42_GATE_NIGHT_FP_W': float(getattr(config, 'V42_GATE_NIGHT_FP_W', 1.20)),
        'V42_REG_GATE_PASS_THR': float(getattr(config, 'V42_REG_GATE_PASS_THR', 0.62)),
        'V42_INFER_GATE_GAMMA': float(getattr(config, 'V42_INFER_GATE_GAMMA', 1.70)),
        'V42_INFER_GATE_MIN_DAY': float(getattr(config, 'V42_INFER_GATE_MIN_DAY', 0.58)),
        'V42_INFER_GATE_MIN_NIGHT': float(getattr(config, 'V42_INFER_GATE_MIN_NIGHT', 0.68)),
        'V42_STAGE_SCHEDULE': stage_schedule,
        'V42_CKPT_PATH': str(ckpt_path),
        'V42_RESUME_FROM_EPOCH': resume_epoch,
        'cfg': config,
        'stats': stats_obj,
        'dem': load_dem(config, stats_obj),
    })

    source = _prepare_v42_full_source(_load_v42_pilot_cell_source())
    source = _apply_v42_resume_patches(source)

    try:
        exec(compile(source, str(_v42_pilot_notebook_path()), 'exec'), env)
        completed = int(env.get('_v42_stage_b_last_epoch', resume_epoch))
        if completed < stage_b_max:
            msg = (f'Stage B incomplete after resume: expected {stage_b_max}, '
                   f'got {completed}. Metrics/plots not written.')
            print(f'[resume] {msg}')
            raise RuntimeError(msg)

        val_metrics = evaluate_v42_months(env, config, stats_obj, val_months,
                                          'val', out_dir, tag)
        test_metrics = evaluate_v42_months(env, config, stats_obj, test_months,
                                           'test', out_dir, tag)
        summary_path = _write_full_run_summary(out_dir, val_metrics, test_metrics, tag)
        print(f'[resume] summary -> {summary_path}')
        return {'env': env, 'val': val_metrics, 'test': test_metrics,
                'summary_path': summary_path}
    finally:
        config.CHECKPOINT_DIR = old_ckpt_dir
        cfg = config


# =============================================================================
# Runtime setup on import
# =============================================================================
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except AttributeError:
    pass  # Colab OutStream does not support reconfigure; encoding is already UTF-8
print('[ssl_rainnet_lib] loaded — call init(cfg) to configure runtime globals')
