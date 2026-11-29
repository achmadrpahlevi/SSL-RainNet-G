"""
losses_g.py — SSL-RainNet-G training objective: masked gauge reconstruction.

All losses operate in log1p(mm). Gauge values arrive z-scored in log space and IMERG
normalised in log space; both are converted to log1p(mm) once inside compute_joint_loss,
and the model's rain output is already in log1p(mm).

Terms (weights from GColabConfig in train_g.py, the single source of truth):
  w_mgr    1.0   masked gauge reconstruction: MAE at the hidden gauges
  w_anchor 1.0   anchoring: MAE at the supplied gauges
  w_smooth 0.3   smoothness: roughness beyond IMERG's own, weighted by (1 - gauge confidence)
Hours >= 5 mm/h at a gauge weigh 3x. 60% of the eligible gauges are supplied; in 15% of the
training samples no gauge is supplied, so the satellite and IMERG paths must carry the field.

Entry points
------------
  make_mgr_masks(...)        → (input_mask, target_mask)
  compute_joint_loss(...)    → (total_loss, terms_dict)
  train_step(...)            → terms_dict
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Loss config
# ---------------------------------------------------------------------------
@dataclass
class LossConfig:
    """Weights and settings of the training objective (train_g._make_lcfg fills them)."""
    w_mgr:    float = 1.0   # masked gauge reconstruction
    w_anchor: float = 1.0   # anchoring at the supplied gauges
    w_smooth: float = 0.3   # smoothness

    # Masking
    supply_frac:     float = 0.6    # fraction of eligible gauges supplied as input
    gauge_dropout_p: float = 0.15   # per-sample probability of supplying no gauge

    # Heavy-rain emphasis
    heavy_thr_mm: float = 5.0   # mm/h
    heavy_weight: float = 3.0   # multiplier at gauges above the threshold

    # "excess_tv": only roughness beyond IMERG's own is penalised; "tv": all roughness
    smooth_mode: str = "excess_tv"


# ---------------------------------------------------------------------------
# Conversion to log1p(mm)
# ---------------------------------------------------------------------------
def gauge_to_logmm(
    gauge_val: torch.Tensor,
    fold_mean: float,
    fold_std:  float,
) -> torch.Tensor:
    """Invert per-fold z-score → log1p(mm).

    Parameters
    ----------
    gauge_val : any shape float32  ← z-scored-log gauge reading
    fold_mean, fold_std : from norm_stats['gauge_log_*_by_fold'][fold]

    Returns same shape in log1p(mm).
    """
    return gauge_val * fold_std + fold_mean


def gpm_to_logmm(
    x_gpm:    torch.Tensor,
    gpm_mean: float,
    gpm_std:  float,
) -> torch.Tensor:
    """Invert IMERG z-scored-log → log1p(mm).

    Parameters
    ----------
    x_gpm : any shape float32  ← imerg-z-scored-log GPM precipitation
    gpm_mean, gpm_std : from norm_stats['gpm_mean'/'gpm_std'][0]

    Returns same shape in log1p(mm).
    """
    return x_gpm * gpm_std + gpm_mean


# ---------------------------------------------------------------------------
# Masking
# ---------------------------------------------------------------------------
def make_mgr_masks(
    gauge_avail:   torch.Tensor,
    gauge_holdout: torch.Tensor,
    mode:          str,
    supply_frac:   float = 0.6,
    generator:     Optional[torch.Generator] = None,
    gauge_dropout_p: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Construct per-batch supply/hide masks.

    Parameters
    ----------
    gauge_avail   : (B, N) bool  — station reported finite value this hour
    gauge_holdout : (B, N) bool  — fold-k stations (True = held out)
    mode          : 'train' | 'val' | 'test'
    supply_frac   : fraction of eligible gauges kept as input (train only)
    generator     : optional torch.Generator for reproducible draws
    gauge_dropout_p : per-SAMPLE probability of supplying NO gauges (train only).
                    Dropped samples score ALL eligible gauges, so the satellite
                    path (Himawari + GPM) must predict rain without any gauge
                    conditioning and the model cannot collapse into pure gauge
                    interpolation.

    Returns
    -------
    input_mask  : (B, N) bool — gauges fed to MLP/RBF (gauge_val zeroed elsewhere)
    target_mask : (B, N) bool — gauges scored against predicted field (loss targets)

    Masking rule:
      eligible  = avail & ~holdout
      train   → input  = eligible & (rand < supply_frac)
                target = eligible & (rand ≥ supply_frac)
                + per-sample gauge dropout: input = ∅, target = eligible
      val/test→ input  = eligible
                target = avail & holdout
    """
    eligible = gauge_avail & ~gauge_holdout  # (B, N)

    if mode == "train":
        rand = torch.rand(
            gauge_avail.shape,
            generator=generator,
            dtype=torch.float32,
        ).to(gauge_avail.device)
        input_mask  = eligible & (rand < supply_frac)
        target_mask = eligible & (rand >= supply_frac)

        if gauge_dropout_p > 0.0:
            drop = torch.rand(
                (gauge_avail.shape[0],),
                generator=generator,
                dtype=torch.float32,
            ).to(gauge_avail.device) < gauge_dropout_p          # (B,)
            drop = drop.unsqueeze(1)                            # (B, 1)
            input_mask  = input_mask & ~drop
            target_mask = torch.where(drop, eligible, target_mask)
    else:
        # val / test: supply all eligible; score against held-out stations
        input_mask  = eligible
        target_mask = gauge_avail & gauge_holdout

    return input_mask, target_mask


# ---------------------------------------------------------------------------
# Point sampler
# ---------------------------------------------------------------------------
def sample_at_gauges(
    field:     torch.Tensor,
    gauge_pos: torch.Tensor,
) -> torch.Tensor:
    """Sample a 2-D spatial field at gauge cell positions.

    Parameters
    ----------
    field     : (B, 1, H, W) float32
    gauge_pos : (B, N, 2) int16  — (row, col) per gauge

    Returns
    -------
    (B, N) float32  — field value at each gauge cell
    """
    B, N = gauge_pos.shape[0], gauge_pos.shape[1]
    rows  = gauge_pos[:, :, 0].long()                                      # (B, N)
    cols  = gauge_pos[:, :, 1].long()                                      # (B, N)
    b_idx = torch.arange(B, device=field.device).unsqueeze(1).expand(B, N) # (B, N)
    return field[b_idx, 0, rows, cols]                                     # (B, N)


# ---------------------------------------------------------------------------
# Shared reduction helper
# ---------------------------------------------------------------------------
def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked mean: (values * mask).sum() / mask.sum().clamp(min=1); safe on an empty mask."""
    return (values * mask.float()).sum() / mask.float().sum().clamp(min=1.0)


# ---------------------------------------------------------------------------
# Heavy-rain weight helper
# ---------------------------------------------------------------------------
def _heavy_weight(
    gauge_logmm:     torch.Tensor,
    heavy_thr_logmm: float,
    heavy_weight:    float,
) -> torch.Tensor:
    """Per-gauge heavy-rain loss multiplier.

    Returns (B, N) float32:
      1.0           for gauge_logmm ≤ heavy_thr_logmm
      heavy_weight  for gauge_logmm > heavy_thr_logmm
    """
    is_heavy = (gauge_logmm > heavy_thr_logmm).float()
    return 1.0 + (heavy_weight - 1.0) * is_heavy


# ---------------------------------------------------------------------------
# Loss terms
# ---------------------------------------------------------------------------
def mgr_loss(
    rain_logmm:  torch.Tensor,
    gauge_logmm: torch.Tensor,
    gauge_pos:   torch.Tensor,
    target_mask: torch.Tensor,
    heavy_wt:    torch.Tensor,
) -> torch.Tensor:
    """Masked gauge reconstruction loss — MAE at hidden gauge locations.

    Main self-supervised signal: predict the field at gauges that were
    withheld from the model input and score against their true values.

    Parameters
    ----------
    rain_logmm  : (B, 1, H, W) — predicted rainfall in log1p(mm)
    gauge_logmm : (B, N)       — gauge targets in log1p(mm)
    gauge_pos   : (B, N, 2)    — (row, col) cell positions
    target_mask : (B, N) bool  — hidden gauges to score
    heavy_wt    : (B, N) float — per-gauge heavy-rain weight (from _heavy_weight)

    Returns scalar loss.
    """
    pred = sample_at_gauges(rain_logmm, gauge_pos)         # (B, N)
    diff = (pred - gauge_logmm).abs() * heavy_wt           # weighted L1
    return _masked_mean(diff, target_mask)


def anchor_loss(
    rain_logmm:  torch.Tensor,
    gauge_logmm: torch.Tensor,
    gauge_pos:   torch.Tensor,
    input_mask:  torch.Tensor,
    heavy_wt:    torch.Tensor,
) -> torch.Tensor:
    """Input-gauge anchoring loss — MAE at supplied gauge locations.

    Keeps predictions near supplied gauges; prevents the model from ignoring
    its conditioning inputs.

    Same signature as mgr_loss except uses input_mask (supplied gauges).
    Returns scalar loss.
    """
    pred = sample_at_gauges(rain_logmm, gauge_pos)
    diff = (pred - gauge_logmm).abs() * heavy_wt
    return _masked_mean(diff, input_mask)


def smoothness_loss(
    rain_logmm: torch.Tensor,
    confidence: torch.Tensor,
) -> torch.Tensor:
    """Spatial smoothness (total variation) loss, used with smooth_mode="tv".

    Parameters
    ----------
    rain_logmm  : (B, 1, H, W) — predicted field
    confidence  : (B, 1, H, W) — gauge_map confidence channel

    Weight (1 − confidence): penalises roughness only where gauges are sparse.
    Returns scalar loss (sum of H-direction + W-direction TV).
    """
    dy = (rain_logmm[:, :, 1:, :] - rain_logmm[:, :, :-1, :]).abs()  # (B,1,H-1,W)
    dx = (rain_logmm[:, :, :, 1:] - rain_logmm[:, :, :, :-1]).abs()  # (B,1,H,W-1)

    wt_dy = (1.0 - confidence[:, :, 1:, :])   # (B,1,H-1,W)
    wt_dx = (1.0 - confidence[:, :, :, 1:])   # (B,1,H,W-1)

    return (dy * wt_dy).mean() + (dx * wt_dx).mean()


def excess_tv_loss(
    rain_logmm: torch.Tensor,
    gpm_logmm:  torch.Tensor,
    confidence: torch.Tensor,
) -> torch.Tensor:
    """Smoothness that does not reward erasing rain (smooth_mode="excess_tv").

    Like smoothness_loss, but each gradient is penalised only where it exceeds
    IMERG's: relu(|grad rain| - |grad log1p(IMERG)|), weighted (1 - conf) and
    reduced the same way. A field shaped like IMERG and a flat zero field both
    cost 0, so a blank far field gains nothing; speckle beyond IMERG still costs.
    """
    dy = (rain_logmm[:, :, 1:, :] - rain_logmm[:, :, :-1, :]).abs()
    dx = (rain_logmm[:, :, :, 1:] - rain_logmm[:, :, :, :-1]).abs()
    gy = (gpm_logmm[:, :, 1:, :] - gpm_logmm[:, :, :-1, :]).abs()
    gx = (gpm_logmm[:, :, :, 1:] - gpm_logmm[:, :, :, :-1]).abs()
    wt_dy = 1.0 - confidence[:, :, 1:, :]
    wt_dx = 1.0 - confidence[:, :, :, 1:]
    return (F.relu(dy - gy) * wt_dy).mean() + (F.relu(dx - gx) * wt_dx).mean()


# ---------------------------------------------------------------------------
# Joint loss
# ---------------------------------------------------------------------------
def compute_joint_loss(
    model_out:   dict,
    batch:       dict,
    input_mask:  torch.Tensor,
    target_mask: torch.Tensor,
    lcfg:        LossConfig,
    stats:       dict,
    fold:        int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """The training objective: w_mgr x MGR + w_anchor x anchor + w_smooth x smoothness.

    All terms computed in log1p(mm) space.

    Parameters
    ----------
    model_out   : output dict from SSLRainNetG.forward — must contain
                  'rain' (B,1,H,W) and 'gauge_map' (B,2,H,W)
    batch       : sample dict from RainNetGDataset (on same device as model)
    input_mask  : (B, N) bool — from make_mgr_masks
    target_mask : (B, N) bool — from make_mgr_masks
    lcfg        : LossConfig
    stats       : dict from load_norm_stats
    fold        : spatial fold index (selects per-fold gauge denorm constants)

    Returns
    -------
    total : scalar loss tensor (graph intact for backward)
    terms : {term_name: float} for logging; keys 'mgr', 'anchor', 'smooth', 'total'
    """
    # ---- Denormalise to log1p(mm) ------------------------------------------
    fold_mean = float(stats["gauge_log_mean_by_fold"][fold])
    fold_std  = float(stats["gauge_log_std_by_fold"][fold])
    gpm_mean  = float(stats["gpm_mean"][0])
    gpm_std   = float(stats["gpm_std"][0])

    gauge_logmm = gauge_to_logmm(batch["gauge_val"], fold_mean, fold_std)  # (B, N)
    gpm_logmm   = gpm_to_logmm(batch["x_gpm"], gpm_mean, gpm_std)          # (B, 1, H, W)

    rain_logmm  = model_out["rain"]               # (B, 1, H, W) — final rain field
    confidence  = model_out["gauge_map"][:, 1:2]  # (B, 1, H, W) — RBF confidence ch
    gauge_pos   = batch["gauge_pos"]              # (B, N, 2) int16

    # ---- Heavy-rain weights ------------------------------------------------
    heavy_thr_logmm = math.log1p(lcfg.heavy_thr_mm)
    heavy_wt = _heavy_weight(gauge_logmm, heavy_thr_logmm, lcfg.heavy_weight)  # (B, N)

    # ---- Individual loss terms ---------------------------------------------
    loss_mgr    = mgr_loss(
        rain_logmm, gauge_logmm, gauge_pos, target_mask, heavy_wt,
    )
    loss_anchor = anchor_loss(
        rain_logmm, gauge_logmm, gauge_pos, input_mask, heavy_wt,
    )
    if lcfg.smooth_mode == "tv":
        loss_smooth = smoothness_loss(rain_logmm, confidence)
    elif lcfg.smooth_mode == "excess_tv":
        loss_smooth = excess_tv_loss(rain_logmm, gpm_logmm, confidence)
    else:
        raise ValueError(f"unknown smooth_mode {lcfg.smooth_mode!r} (use 'tv' or 'excess_tv')")

    # ---- Weighted sum ------------------------------------------------------
    total = (
        lcfg.w_mgr    * loss_mgr
        + lcfg.w_anchor * loss_anchor
        + lcfg.w_smooth * loss_smooth
    )

    terms: Dict[str, float] = {
        "mgr":    float(loss_mgr.item()),
        "anchor": float(loss_anchor.item()),
        "smooth": float(loss_smooth.item()),
        "total":  float(total.item()),
    }
    return total, terms


# ---------------------------------------------------------------------------
# Train step
# ---------------------------------------------------------------------------
def train_step(
    model:      "SSLRainNetG",            # type: ignore[name-defined]
    batch:      dict,
    optimizer:  torch.optim.Optimizer,
    scaler:     Optional[torch.amp.GradScaler],
    lcfg:       LossConfig,
    stats:      dict,
    fold:       int,
    generator:  Optional[torch.Generator] = None,
    amp:        bool = False,
) -> Dict[str, float]:
    """Single training step: masks, forward pass, joint loss, backward and optimiser update.

    Parameters
    ----------
    model      : SSLRainNetG in .train() mode (caller's responsibility)
    batch      : dict from RainNetGDataset, all tensors on the target device
    optimizer  : AdamW with the frozen-encoder parameter groups of run_fold_training_g
    scaler     : GradScaler for AMP; None if amp=False
    lcfg       : LossConfig
    stats      : dict from load_norm_stats
    fold       : spatial fold index
    generator  : torch.Generator for reproducible masks
    amp        : enable torch.cuda.amp.autocast

    Returns
    -------
    dict of {term_name: float} including 'total'; suitable for logging.
    """
    model.train()

    # 1. Masks (incl. per-sample gauge dropout — satellite-only samples)
    input_mask, target_mask = make_mgr_masks(
        batch["gauge_avail"], batch["gauge_holdout"],
        mode="train", supply_frac=lcfg.supply_frac, generator=generator,
        gauge_dropout_p=lcfg.gauge_dropout_p,
    )

    # 2. Zero hidden gauge values so they never enter the MLP
    gauge_val_input = batch["gauge_val"] * input_mask.float()   # (B, N)

    # 3. Forward + joint loss
    optimizer.zero_grad()
    with torch.amp.autocast('cuda', enabled=amp):
        out = model(
            batch["x_him"], batch["x_dem"], batch["x_gpm"],
            batch["gauge_latlon"], gauge_val_input, input_mask,
        )
        total, terms = compute_joint_loss(
            out, batch, input_mask, target_mask, lcfg, stats, fold,
        )

    # 4. Backward + update
    if amp and scaler is not None:
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

    return terms
