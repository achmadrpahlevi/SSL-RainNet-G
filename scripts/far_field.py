"""
far_field.py — the gauge-calibrated far-field reference of SSL-RainNet-G.

Gauge scores cannot judge the rain far from the network, so the far-field evaluation
(eval_far_field.py) compares it with what the gauges record under similar conditions:

  FarFieldLUT          mean gauge rain and wet share per IMERG-rate x Himawari-B13 cell,
                       built from a fold's training months and eligible gauges only
  build_lut / save_lut / load_lut
  b13_coldest          coldest valid B13 brightness temperature of the hour (K)
  far_field_targets    per-pixel (mean mm, wet share) looked up from the table
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch

IMERG_EDGES_MM: Tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0)    # inner edges: 6 IMERG bins
BT_EDGES_K:     Tuple[float, ...] = (225.0, 240.0, 255.0, 270.0)  # inner edges: 5 B13 bins
B13_BAND       = 4        # dataset band order: B01, B05, B08, B11, B13, B14
WET_MM         = 0.1      # wet threshold, mm/h
MIN_CELL_COUNT = 30       # thinner cells use their IMERG row's value
LUT_FORMAT     = "far_field_lut/v1"


@dataclass
class FarFieldLUT:
    """Gauge rain by IMERG bin (rows) x B13 bin (columns).

    Bins follow np.digitize(x, edges): bin i holds edges[i-1] <= x < edges[i].
    mean_mm and wet_share already include the fallback for thin cells.
    """
    imerg_edges: Tuple[float, ...]
    bt_edges:    Tuple[float, ...]
    mean_mm:     np.ndarray          # (n_imerg, n_bt) float64
    wet_share:   np.ndarray          # (n_imerg, n_bt) float64
    count:       np.ndarray          # (n_imerg, n_bt) int64, gauge-hours per cell
    fallback:    np.ndarray          # (n_imerg, n_bt) bool, True = IMERG-row value used
    meta:        Dict = field(default_factory=dict)
    _device_cache: Dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def shape(self) -> Tuple[int, int]:
        return len(self.imerg_edges) + 1, len(self.bt_edges) + 1

    def cells(self, imerg_mm: np.ndarray, bt_k: np.ndarray) -> np.ndarray:
        """Flat cell index per value (NumPy), row-major over (IMERG bin, B13 bin)."""
        return (np.digitize(imerg_mm, self.imerg_edges) * self.shape[1]
                + np.digitize(bt_k, self.bt_edges))

    def lookup(self, imerg_mm: torch.Tensor,
               bt_k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-element (mean mm, wet share) for same-shape IMERG mm and B13 K tensors."""
        dev = imerg_mm.device
        if dev not in self._device_cache:
            self._device_cache[dev] = tuple(
                torch.as_tensor(np.asarray(a, dtype=np.float32).ravel(), device=dev)
                for a in (self.imerg_edges, self.bt_edges, self.mean_mm, self.wet_share)
            )
        i_edges, b_edges, mean, wet = self._device_cache[dev]
        # right=True matches np.digitize: edges[i-1] <= x < edges[i]
        i = torch.bucketize(imerg_mm.float().contiguous(), i_edges, right=True)
        b = torch.bucketize(bt_k.float().contiguous(), b_edges, right=True)
        cell = i * self.shape[1] + b
        return mean[cell], wet[cell]


def build_lut(
    obs_mm:      np.ndarray,
    imerg_mm:    np.ndarray,
    bt_k:        np.ndarray,
    meta:        Optional[Dict] = None,
    min_count:   int = MIN_CELL_COUNT,
    imerg_edges: Sequence[float] = IMERG_EDGES_MM,
    bt_edges:    Sequence[float] = BT_EDGES_K,
) -> FarFieldLUT:
    """Table from matched gauge-hours: gauge rain (mm/h), IMERG rate (mm/h) and the
    coldest B13 (K) at the gauge's cell, one row per gauge-hour."""
    obs_mm, imerg_mm, bt_k = (np.asarray(a, dtype=np.float64).ravel()
                              for a in (obs_mm, imerg_mm, bt_k))
    n_i, n_b = len(imerg_edges) + 1, len(bt_edges) + 1
    row = np.digitize(imerg_mm, imerg_edges)
    cell = row * n_b + np.digitize(bt_k, bt_edges)
    wet = (obs_mm >= WET_MM).astype(np.float64)

    count = np.bincount(cell, minlength=n_i * n_b).astype(np.int64)
    mean = np.bincount(cell, obs_mm, n_i * n_b) / np.maximum(count, 1)
    share = np.bincount(cell, wet, n_i * n_b) / np.maximum(count, 1)
    row_count = np.bincount(row, minlength=n_i)
    row_mean = np.bincount(row, obs_mm, n_i) / np.maximum(row_count, 1)
    row_share = np.bincount(row, wet, n_i) / np.maximum(row_count, 1)

    fallback = count < min_count
    mean = np.where(fallback, np.repeat(row_mean, n_b), mean)
    share = np.where(fallback, np.repeat(row_share, n_b), share)
    meta = dict(meta or {}, n_gauge_hours=int(len(obs_mm)), min_count=int(min_count))
    return FarFieldLUT(
        tuple(float(e) for e in imerg_edges), tuple(float(e) for e in bt_edges),
        mean.reshape(n_i, n_b), share.reshape(n_i, n_b),
        count.reshape(n_i, n_b), fallback.reshape(n_i, n_b), meta,
    )


def save_lut(lut: FarFieldLUT, path) -> None:
    """Write the table as JSON (atomic replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "format":      LUT_FORMAT,
        "imerg_edges": list(lut.imerg_edges),
        "bt_edges":    list(lut.bt_edges),
        "mean_mm":     lut.mean_mm.tolist(),
        "wet_share":   lut.wet_share.tolist(),
        "count":       lut.count.tolist(),
        "fallback":    lut.fallback.tolist(),
        "meta":        lut.meta,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    tmp.replace(path)


def load_lut(path) -> FarFieldLUT:
    """Read a table written by save_lut. Missing file -> FileNotFoundError."""
    path = Path(path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("format") != LUT_FORMAT:
        raise ValueError(f"{path}: not a {LUT_FORMAT} file (format={doc.get('format')!r})")
    lut = FarFieldLUT(
        tuple(doc["imerg_edges"]), tuple(doc["bt_edges"]),
        np.asarray(doc["mean_mm"], dtype=np.float64),
        np.asarray(doc["wet_share"], dtype=np.float64),
        np.asarray(doc["count"], dtype=np.int64),
        np.asarray(doc["fallback"], dtype=bool),
        doc.get("meta", {}),
    )
    if lut.mean_mm.shape != lut.shape:
        raise ValueError(f"{path}: table shape {lut.mean_mm.shape} does not match its edges {lut.shape}")
    return lut


def b13_coldest(x_him: torch.Tensor, mask_him: torch.Tensor, him_mean, him_std) -> torch.Tensor:
    """Coldest valid B13 brightness temperature of the hour, in K.

    x_him    : (B, T, C, H, W) z-scored Himawari frames (dataset layout)
    mask_him : (B, T) bool, True = frame valid. Invalid frames are zero-filled
               BEFORE z-scoring, so they de-normalise to ~0 K and must be masked.
    Returns (B, 1, H, W); +inf where a sample has no valid frame.
    """
    bt = x_him[:, :, B13_BAND].float() * float(him_std[B13_BAND]) + float(him_mean[B13_BAND])
    valid = mask_him.bool()[:, :, None, None]
    bt = torch.where(valid, bt, torch.full_like(bt, float("inf")))
    return bt.amin(dim=1, keepdim=True)


def far_field_targets(lut: FarFieldLUT, x_gpm: torch.Tensor, x_him: torch.Tensor,
                      mask_him: torch.Tensor, stats: dict) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-pixel targets (mean mm, wet share), each (B, 1, H, W), from the IMERG rate
    and the coldest B13 at each pixel. Constants: no gradient flows into them."""
    with torch.no_grad():
        gpm_logmm = x_gpm.float() * float(stats["gpm_std"][0]) + float(stats["gpm_mean"][0])
        imerg_mm = torch.expm1(gpm_logmm).clamp_min(0.0)
        bt_k = b13_coldest(x_him, mask_him, stats["him_mean"], stats["him_std"])
        return lut.lookup(imerg_mm, bt_k)
