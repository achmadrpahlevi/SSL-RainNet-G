"""Shared model fixtures: a seeded SSL-RainNet-G and one fixed synthetic input."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from model_g import ModelConfig, build_model  # noqa: E402

GRID = ROOT / "data/processed/grid_coords.npz"


def forward_inputs():
    g = torch.Generator().manual_seed(1)
    lat = torch.empty(1, 3).uniform_(-37.5, -36.0, generator=g)
    lon = torch.empty(1, 3).uniform_(174.0, 175.5, generator=g)
    return (torch.randn(1, 6, 6, 100, 112, generator=g), torch.randn(1, 4, 100, 112, generator=g),
            torch.randn(1, 1, 100, 112, generator=g), torch.stack([lat, lon], dim=-1),
            torch.randn(1, 3, generator=g), torch.tensor([[True, True, False]]))


def seeded_model(output_stage: bool = True):
    """The model built after torch.manual_seed(0); without the output stage when asked."""
    torch.manual_seed(0)
    mcfg = ModelConfig()
    mcfg.OUTPUT_STAGE = output_stage
    return build_model(mcfg, grid_coords_path=str(GRID)).eval()
