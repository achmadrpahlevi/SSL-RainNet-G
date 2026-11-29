"""Helpers for cropping and hourly aggregation of Auckland GPM NPZ files."""

from __future__ import annotations

import numpy as np


LAT_KEYS = {"lat", "latitude"}
LON_KEYS = {"lon", "longitude"}
TIME_KEYS = {"time", "times", "timestamp", "time_utc", "time_str"}

# NZ-wide 701x701 grid bounds (0.02 deg, EPSG:4326)
NZ_LAT_NORTH = -34.0
NZ_LAT_SOUTH = -48.0
NZ_LON_WEST = 165.0
NZ_SPACING = 0.02

# Southern Alps orographic fingerprint: the windward West Coast box is several
# times wetter than the Canterbury rain-shadow box in every month under the
# prevailing westerlies. Mirroring the latitude axis destroys this contrast,
# so the ratio identifies whether row 0 is the northern or southern edge.
_ALPS_WET_BOX = (-43.0, -44.0, 168.8, 170.0)   # (lat_n, lat_s, lon_w, lon_e)
_SHADOW_DRY_BOX = (-43.5, -44.5, 171.0, 172.5)


def _nz_box_mean(mean_map: np.ndarray, lat_n: float, lat_s: float,
                 lon_w: float, lon_e: float, row0_is_north: bool) -> float:
    if row0_is_north:
        r1 = int(round((NZ_LAT_NORTH - lat_n) / NZ_SPACING))
        r2 = int(round((NZ_LAT_NORTH - lat_s) / NZ_SPACING))
    else:
        r1 = int(round((lat_s - NZ_LAT_SOUTH) / NZ_SPACING))
        r2 = int(round((lat_n - NZ_LAT_SOUTH) / NZ_SPACING))
    c1 = int(round((lon_w - NZ_LON_WEST) / NZ_SPACING))
    c2 = int(round((lon_e - NZ_LON_WEST) / NZ_SPACING))
    return float(np.nanmean(mean_map[min(r1, r2):max(r1, r2), c1:c2]))


def detect_row0_is_north(precip_time_mean: np.ndarray,
                         min_ratio: float = 1.5) -> tuple[bool, float, float]:
    """Detect latitude orientation of an NZ 701x701 precipitation array.

    Parameters
    ----------
    precip_time_mean : time-mean precipitation map, shape (701, 701)
    min_ratio : minimum wet/dry contrast required for a confident call

    Returns ``(row0_is_north, ratio_north_up, ratio_south_up)``. Raises
    ``ValueError`` when neither orientation shows the orographic contrast.
    """
    if precip_time_mean.shape != (701, 701):
        raise ValueError(f"Expected (701, 701) map, got {precip_time_mean.shape}")
    eps = 1e-9
    ratio_n = _nz_box_mean(precip_time_mean, *_ALPS_WET_BOX, True) / (
        _nz_box_mean(precip_time_mean, *_SHADOW_DRY_BOX, True) + eps)
    ratio_s = _nz_box_mean(precip_time_mean, *_ALPS_WET_BOX, False) / (
        _nz_box_mean(precip_time_mean, *_SHADOW_DRY_BOX, False) + eps)
    if max(ratio_n, ratio_s) < min_ratio:
        raise ValueError(
            f"Orientation ambiguous: wet/dry ratio north-up={ratio_n:.2f}, "
            f"south-up={ratio_s:.2f} (need >= {min_ratio})")
    return ratio_n >= ratio_s, ratio_n, ratio_s


def crop_lat_lon_1d(key: str, arr: np.ndarray, row_s: int, row_e: int, col_s: int, col_e: int):
    """Crop 1-D NZ lat/lon metadata arrays to the Auckland grid."""
    key_l = key.lower()
    if arr.ndim == 1 and len(arr) == 701 and key_l in LAT_KEYS:
        return arr[row_s:row_e]
    if arr.ndim == 1 and len(arr) == 701 and key_l in LON_KEYS:
        return arr[col_s:col_e]
    return None


def crop_gpm_spatial_array(
    arr: np.ndarray,
    row_s: int,
    row_e: int,
    col_s: int,
    col_e: int,
    h_ax: int,
    w_ax: int,
    source_row0_is_north: bool,
    nz_size: int = 701,
) -> np.ndarray:
    """Crop a GPM spatial array, correcting row orientation when needed.

    The local NZ GPM file can store data rows inverted relative to the
    north-to-south latitude metadata. When ``source_row0_is_north`` is false,
    the Auckland latitude window is taken from the mirrored row indices and
    flipped back so output row 0 is the northern Auckland row.
    """
    h_ax = h_ax if h_ax >= 0 else arr.ndim + h_ax
    w_ax = w_ax if w_ax >= 0 else arr.ndim + w_ax
    idx = [slice(None)] * arr.ndim
    if source_row0_is_north:
        idx[h_ax] = slice(row_s, row_e)
    else:
        idx[h_ax] = slice(nz_size - row_e, nz_size - row_s)
    idx[w_ax] = slice(col_s, col_e)
    cropped = arr[tuple(idx)]
    if not source_row0_is_north:
        cropped = np.flip(cropped, axis=h_ax)
    return cropped


def _axis_after_move_to_front(axis: int, moved_axis: int, ndim: int) -> int:
    axis = axis if axis >= 0 else ndim + axis
    moved_axis = moved_axis if moved_axis >= 0 else ndim + moved_axis
    if axis == moved_axis:
        raise ValueError("channel_axis cannot be the same as time_axis")
    return axis + 1 if axis < moved_axis else axis


def aggregate_gpm_to_hourly(
    arr: np.ndarray,
    time_axis: int,
    channel_axis: int = -1,
    precip_channel: int = 0,
    qi_channel: int | None = 1,
    qi_method: str = "min",
) -> np.ndarray:
    """Aggregate half-hourly GPM to hourly.

    Precipitation accumulation is summed across each pair. The quality-index
    channel is not rainfall, so it is aggregated separately; by default the
    lower of the two half-hourly confidence values is kept for each hour.
    """
    if arr.shape[time_axis] % 2 != 0:
        raise ValueError(f"Time dimension {arr.shape[time_axis]} is odd; cannot pair half-hours")

    arr_m = np.moveaxis(arr, time_axis, 0)
    first = arr_m[0::2]
    second = arr_m[1::2]
    hourly = first + second

    channel_axis_m = _axis_after_move_to_front(channel_axis, time_axis, arr.ndim)
    n_channels = hourly.shape[channel_axis_m]

    if n_channels > precip_channel:
        precip = np.take(first, precip_channel, axis=channel_axis_m) + np.take(
            second, precip_channel, axis=channel_axis_m
        )
        idx = [slice(None)] * hourly.ndim
        idx[channel_axis_m] = precip_channel
        hourly[tuple(idx)] = precip

    if qi_channel is not None and n_channels > qi_channel:
        qi_first = np.take(first, qi_channel, axis=channel_axis_m)
        qi_second = np.take(second, qi_channel, axis=channel_axis_m)
        if qi_method == "min":
            qi_hourly = np.minimum(qi_first, qi_second)
        elif qi_method == "mean":
            qi_hourly = (qi_first + qi_second) / 2.0
        else:
            raise ValueError(f"Unsupported qi_method={qi_method!r}")
        idx = [slice(None)] * hourly.ndim
        idx[channel_axis_m] = qi_channel
        hourly[tuple(idx)] = qi_hourly

    return np.moveaxis(hourly, 0, time_axis)


def hourly_gpm_mask(mask: np.ndarray) -> np.ndarray:
    """Convert a half-hourly validity mask to hourly complete-accumulation flags."""
    mask = np.asarray(mask).astype(bool)
    if mask.ndim != 1:
        return mask
    if len(mask) % 2 != 0:
        raise ValueError(f"Mask length {len(mask)} is odd; cannot pair half-hours")
    return mask[0::2] & mask[1::2]


def trim_halfhourly_metadata(key: str, arr: np.ndarray, hourly_length: int):
    """Trim half-hourly 1-D metadata to hourly interval-start labels."""
    if not hasattr(arr, "ndim") or arr.ndim != 1:
        return arr
    if len(arr) != hourly_length * 2:
        return arr
    key_l = key.lower()
    if key_l in TIME_KEYS:
        return arr[::2]
    if key_l == "mask":
        return hourly_gpm_mask(arr)
    if key_l == "cadence_minutes":
        return np.array([60], dtype=np.asarray(arr).dtype)
    return arr
