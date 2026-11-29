"""Shared utilities for SSL-RainNet-G paper figures."""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# ── Module-level constants ────────────────────────────────────────────────────
_KM_PER_DEG_LAT = 111.0          # latitude spacing is ~constant
_KM_PER_DEG_LON = 89.8           # 111 * cos(36°S); longitude spacing in NZ

# ── Colour palette (colour-blind safe, tab10 subset) ──────────────────────────
PALETTE = {
    "GPM LR":       "#E69F00",   # orange
    "IDW":          "#999999",   # grey
    "SSIN":         "#56B4E9",   # sky blue
    "Moraux CNN":   "#009E73",   # green
    "GeoFNA":       "#F0E442",   # yellow
    "Ordinary Kriging": "#984EA3",  # purple
    "SSL-RainNet-G":"#0072B2",   # blue
}
LINE_STYLES = {
    "GPM LR":       "--",
    "IDW":          ":",
    "SSIN":         "-",
    "Moraux CNN":   "-",
    "GeoFNA":       "-",
    "Ordinary Kriging": ":",
    "SSL-RainNet-G":"-",
}

def set_paper_style():
    """Apply journal-quality matplotlib defaults."""
    mpl.rcParams.update({
        "font.family":       "sans-serif",
        "font.size":         13,
        "axes.titlesize":    15,
        "axes.labelsize":    14,
        "xtick.labelsize":   12,
        "ytick.labelsize":   12,
        "legend.fontsize":   12,
        "figure.dpi":        150,
        "savefig.dpi":       300,
        "savefig.bbox":      "tight",
        "pdf.fonttype":      42,
        "ps.fonttype":       42,
    })


def compute_metrics(preds: np.ndarray, targets: np.ndarray, thr: float = 0.1) -> dict:
    """Compute R², CC, RMSE, MAE, POD, FAR, CSI.

    Args:
        preds:   predicted rainfall (mm/hr), any shape, will be flattened
        targets: observed rainfall (mm/hr), same shape
        thr:     rain/no-rain threshold (default 0.1 mm/hr)
    Returns:
        dict with keys: r2, cc, rmse, mae, pod, far, csi
    """
    p = np.asarray(preds, dtype=np.float64).ravel()
    t = np.asarray(targets, dtype=np.float64).ravel()
    mask = np.isfinite(p) & np.isfinite(t)
    p, t = p[mask], t[mask]
    if len(p) < 2:
        nan = float("nan")
        return dict(r2=nan, cc=nan, rmse=nan, mae=nan, pod=nan, far=nan, csi=nan)

    rmse = float(np.sqrt(np.mean((p - t) ** 2)))
    mae  = float(np.mean(np.abs(p - t)))
    cc   = float(np.corrcoef(p, t)[0, 1])
    ss_res = float(np.sum((p - t) ** 2))
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    tp = float(np.sum((p >= thr) & (t >= thr)))
    fp = float(np.sum((p >= thr) & (t < thr)))
    fn = float(np.sum((p < thr) & (t >= thr)))
    pod = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    far = fp / (fp + tp) if (fp + tp) > 0 else float("nan")
    csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else float("nan")

    return dict(r2=r2, cc=cc, rmse=rmse, mae=mae, pod=pod, far=far, csi=csi)


def idw_interpolate(values: np.ndarray, src_latlon: np.ndarray,
                    grid_lat: np.ndarray, grid_lon: np.ndarray,
                    power: float = 2.0) -> np.ndarray:
    """IDW-interpolate scalar station values to a 2-D grid.

    Args:
        values:     (N,) station values
        src_latlon: (N, 2) station [lat, lon] in degrees
        grid_lat:   (nrows,) latitude array, descending (N→S)
        grid_lon:   (ncols,) longitude array, ascending (W→E)
        power:      IDW power parameter (default 2)
    Returns:
        (nrows, ncols) float32 array. Returns all-NaN if all input values are NaN.
    """
    # Filter out NaN values from the input
    values = np.asarray(values, dtype=np.float64)
    src_latlon = np.asarray(src_latlon, dtype=np.float64)

    valid_mask = np.isfinite(values)
    if not np.any(valid_mask):
        # All values are NaN; return all-NaN grid
        return np.full((len(grid_lat), len(grid_lon)), np.nan, dtype=np.float32)

    values_valid = values[valid_mask]
    src_latlon_valid = src_latlon[valid_mask]

    src_y = src_latlon_valid[:, 0] * _KM_PER_DEG_LAT
    src_x = src_latlon_valid[:, 1] * _KM_PER_DEG_LON

    LAT, LON = np.meshgrid(grid_lat, grid_lon, indexing="ij")
    grid_y = (LAT * _KM_PER_DEG_LAT).ravel()
    grid_x = (LON * _KM_PER_DEG_LON).ravel()

    dy = grid_y[:, np.newaxis] - src_y[np.newaxis, :]
    dx = grid_x[:, np.newaxis] - src_x[np.newaxis, :]
    dist = np.sqrt(dy**2 + dx**2)
    dist = np.maximum(dist, 1e-3)

    w = 1.0 / dist**power
    out = (w * values_valid[np.newaxis, :]).sum(axis=1) / w.sum(axis=1)
    return out.reshape(len(grid_lat), len(grid_lon)).astype(np.float32)


def dist_km_to_nearest(holdout_latlon: np.ndarray,
                       supplied_latlon: np.ndarray) -> float:
    """Return Euclidean km from a single holdout gauge to its nearest supplied gauge.

    Returns np.nan if supplied_latlon is empty.
    """
    supplied_latlon = np.asarray(supplied_latlon, dtype=np.float64)
    if len(supplied_latlon) == 0:
        return np.nan

    dy = (holdout_latlon[0] - supplied_latlon[:, 0]) * _KM_PER_DEG_LAT
    dx = (holdout_latlon[1] - supplied_latlon[:, 1]) * _KM_PER_DEG_LON
    return float(np.min(np.sqrt(dy**2 + dx**2)))


def assign_distance_bin(dist: float) -> str:
    """Assign a distance (km) to a named bin."""
    if dist < 5:
        return "0–5"
    elif dist < 10:
        return "5–10"
    elif dist < 15:
        return "10–15"
    elif dist < 25:
        return "15–25"
    else:
        return ">25"

DISTANCE_BIN_ORDER = ["0–5", "5–10", "10–15", "15–25", ">25"]
INTENSITY_BIN_ORDER = ["No rain", "Light\n0.1–1", "Moderate\n1–5",
                        "Heavy\n5–10", "Extreme\n>10"]

def assign_intensity_bin(obs_mm: np.ndarray) -> np.ndarray:
    """Assign each observation to a rainfall intensity bin (string label)."""
    bins = np.full(len(obs_mm), "No rain", dtype=object)
    bins[(obs_mm >= 0.1) & (obs_mm < 1.0)] = "Light\n0.1–1"
    bins[(obs_mm >= 1.0) & (obs_mm < 5.0)] = "Moderate\n1–5"
    bins[(obs_mm >= 5.0) & (obs_mm < 10.0)] = "Heavy\n5–10"
    bins[obs_mm >= 10.0] = "Extreme\n>10"
    return bins
