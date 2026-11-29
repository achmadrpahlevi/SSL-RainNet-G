"""Shared fixtures for the far-field tests."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from far_field import B13_BAND, build_lut  # noqa: E402

STATS = {
    "gpm_mean": np.array([0.0838]), "gpm_std": np.array([0.345]),
    "him_mean": np.array([0.1, 0.1, 235.0, 270.0, 272.0, 271.0]),
    "him_std":  np.array([0.1, 0.1, 8.0, 15.0, 16.0, 16.0]),
    "gauge_log_mean_by_fold": np.array([0.08]),
    "gauge_log_std_by_fold":  np.array([0.3]),
}


def x_him_from_bt(bt_frames: torch.Tensor) -> torch.Tensor:
    """(B, T, H, W) B13 temperatures in K -> z-scored (B, T, 6, H, W), other bands 0."""
    B, T, H, W = bt_frames.shape
    x = torch.zeros(B, T, 6, H, W)
    x[:, :, B13_BAND] = (bt_frames - STATS["him_mean"][B13_BAND]) / STATS["him_std"][B13_BAND]
    return x


def toy_lut(min_count: int = 1):
    """One gauge-hour per cell; cell (row, col) holds rain row*10 + col mm."""
    rows, cols = np.meshgrid(np.arange(6), np.arange(5), indexing="ij")
    imerg = np.array([0.05, 0.2, 0.5, 2.0, 5.0, 20.0])[rows.ravel()]
    bt = np.array([210.0, 230.0, 250.0, 260.0, 290.0])[cols.ravel()]
    obs = (rows * 10 + cols).ravel().astype(float)
    return build_lut(obs, imerg, bt, meta={"fold": 0}, min_count=min_count)


def joint_inputs(seed: int = 0, H: int = 20, W: int = 24, N: int = 5):
    """(model_out, batch, input_mask, target_mask, stats) for compute_joint_loss.
    The random draws are in a fixed order; test_losses pins the loss on this fixture."""
    g = torch.Generator().manual_seed(seed)
    B = 2
    model_out = {"rain": torch.rand(B, 1, H, W, generator=g) * 2.0,
                 "gauge_map": torch.rand(B, 2, H, W, generator=g)}
    rows = torch.randint(0, H, (B, N), generator=g)
    cols = torch.randint(0, W, (B, N), generator=g)
    batch = {"gauge_val": torch.randn(B, N, generator=g),
             "x_gpm": torch.randn(B, 1, H, W, generator=g),
             "gauge_pos": torch.stack([rows, cols], dim=-1).to(torch.int16),
             "gpm_qi": torch.rand(B, 1, H, W, generator=g),
             "x_him": x_him_from_bt(torch.rand(B, 6, H, W, generator=g) * 80.0 + 210.0),
             "mask_him": torch.ones(B, 6, dtype=torch.bool)}
    input_mask = torch.zeros(B, N, dtype=torch.bool)
    input_mask[:, :2] = True
    return model_out, batch, input_mask, ~input_mask, dict(STATS)
