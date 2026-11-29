"""Tests for the source-mixture head of SSL-RainNet-G.

  1. The GPM expert is an exact z -> log1p(mm) identity at init.
  2. Experts are blended in mm space, so a high-weighted heavy expert is not
     geometrically squashed by low-value experts.
  3. The gauge expert is the analytical IDW of the supplied gauges.
  4. The expert floor: at 0 no expert can carry negative rain.
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from model_g import (  # noqa: E402
    GaugeRBFProjection, ModelConfig, _GPMCalibration, blend_experts, build_model,
)

GPM_MEAN, GPM_STD = 0.0838, 0.3450
GAUGE_MEAN, GAUGE_STD = 0.0833, 0.3056
GRID = Path(__file__).resolve().parent.parent / "data/processed/grid_coords.npz"


def _z(mm: float) -> float:
    return (math.log1p(mm) - GPM_MEAN) / GPM_STD


class MixtureHeadTests(unittest.TestCase):
    def test_gpm_calibration_identity_at_init(self):
        cal = _GPMCalibration(init_scale=GPM_STD, init_bias=GPM_MEAN)
        for mm in (0.0, 0.5, 5.0, 19.05, 45.0):
            x = torch.full((1, 1, 4, 4), _z(mm))
            out_mm = torch.expm1(cal(x)).mean().item()
            self.assertAlmostEqual(out_mm, mm, places=2,
                                   msg=f"calibration not identity at {mm} mm")

    def test_mm_space_blend_preserves_peak(self):
        """A 19 mm expert at weight 0.765 must dominate the blend (~15 mm); a
        log-space convex blend would squash it."""
        mix = torch.tensor([0.195, 0.765, 0.040]).view(1, 3, 1, 1)
        e = torch.log1p(torch.tensor([0.5, 19.05, 0.1])).view(1, 3, 1, 1)

        log_mm = torch.expm1((mix * e).sum(dim=1)).item()   # log-space blend
        mm_mm = (mix * torch.expm1(e)).sum(dim=1).item()     # mm-space blend

        # a geometric (log-space) blend loses about a third of the peak even with perfect experts
        self.assertLess(log_mm, 10.0)
        self.assertGreater(mm_mm, 14.0)
        self.assertAlmostEqual(
            mm_mm, 0.195 * 0.5 + 0.765 * 19.05 + 0.040 * 0.1, places=4)

    def test_model_gpm_expert_identity_at_init(self):
        """End-to-end: the model's GPM expert ceiling reaches the GPM peak."""
        mcfg = ModelConfig()
        mcfg.GPM_LOG_MEAN, mcfg.GPM_LOG_STD = GPM_MEAN, GPM_STD
        model = build_model(mcfg, grid_coords_path=str(GRID))
        model.eval()
        x = torch.full((1, 1, 100, 112), _z(19.05))
        with torch.no_grad():
            e_gpm_mm = torch.expm1(model.gpm_residual_proj(x))
        self.assertAlmostEqual(e_gpm_mm.max().item(), 19.05, places=2,
                               msg="GPM expert no longer identity at init")


class IDWGaugeExpertTests(unittest.TestCase):
    """The gauge expert is analytical IDW — the IDW baseline by construction."""

    def setUp(self):
        g = np.load(GRID)
        self.lat, self.lon = g["lat"], g["lon"]
        self.rbf = GaugeRBFProjection(self.lat, self.lon)

    def test_idw_reproduces_gauge_value_at_its_cell(self):
        """At a supplied gauge's own cell, IDW ≈ the gauge value (anchor floor)."""
        latlon = torch.tensor([[[self.lat[30], self.lon[40]],
                                [self.lat[80], self.lon[90]]]], dtype=torch.float32)
        mm   = torch.tensor([[12.0, 0.0]])
        mask = torch.ones(1, 2, dtype=torch.bool)
        field = self.rbf.idw_mm_field(latlon, mm, mask)
        self.assertEqual(tuple(field.shape), (1, 1, len(self.lat), len(self.lon)))
        # own cell: d² floored at 0.25 km² → weight 4.0 vs far gauge ≈ 1e-4
        self.assertAlmostEqual(field[0, 0, 30, 40].item(), 12.0, delta=0.05)
        self.assertAlmostEqual(field[0, 0, 80, 90].item(), 0.0, delta=0.05)

    def test_idw_excludes_masked_gauges(self):
        """Held-out gauges must not leak into the IDW field."""
        latlon = torch.tensor([[[self.lat[30], self.lon[40]],
                                [self.lat[31], self.lon[41]]]], dtype=torch.float32)
        mm   = torch.tensor([[0.0, 50.0]])             # heavy gauge is MASKED OUT
        mask = torch.tensor([[True, False]])
        field = self.rbf.idw_mm_field(latlon, mm, mask)
        self.assertLess(field.max().item(), 0.01,
                        "masked (holdout) gauge leaked into IDW field")

    def test_idw_zero_when_no_gauges_supplied(self):
        """Gauge-dropout samples (no supplied gauges) → all-zero gauge expert."""
        latlon = torch.tensor([[[self.lat[30], self.lon[40]]]], dtype=torch.float32)
        mm   = torch.tensor([[12.0]])
        mask = torch.zeros(1, 1, dtype=torch.bool)
        field = self.rbf.idw_mm_field(latlon, mm, mask)
        self.assertEqual(field.abs().max().item(), 0.0)

    def test_model_gauge_expert_identity_at_init(self):
        """e_gauge through the model's projection is IDW mm at init (weight=1, bias=0)."""
        mcfg = ModelConfig()
        model = build_model(mcfg, grid_coords_path=str(GRID))
        model.eval()
        w = model.gauge_residual_proj.weight.detach().flatten()
        b = model.gauge_residual_proj.bias.detach().flatten()
        self.assertAlmostEqual(w.item(), 1.0, places=6)
        self.assertAlmostEqual(b.item(), 0.0, places=6)


def _reference_blend(e_gauge, e_gpm, e_sat, mix, floor):
    """The mm-space blend written out, for a given expert floor."""
    mm_gauge = torch.expm1(e_gauge.clamp(min=floor, max=6.0))
    mm_gpm   = torch.expm1(e_gpm.clamp(min=floor, max=6.0))
    mm_sat   = torch.expm1(e_sat.clamp(min=floor, max=6.0))
    rain_mm  = mix[:, 0:1] * mm_gauge + mix[:, 1:2] * mm_gpm + mix[:, 2:3] * mm_sat
    return torch.log1p(rain_mm.clamp_min(0.0))


class ExpertFloorTests(unittest.TestCase):
    """A floor of 0 keeps every expert >= 0 mm; -2 (the ablation's variant) lets an
    expert carry negative rain."""

    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.e = [torch.randn(2, 1, 5, 6, generator=g) * 2.0 for _ in range(3)]
        self.mix = torch.softmax(torch.randn(2, 3, 5, 6, generator=g), dim=1)

    def test_default_floor_is_zero(self):
        self.assertEqual(ModelConfig().EXPERT_LOG_FLOOR, 0.0)

    def test_blend_matches_the_written_out_blend(self):
        for floor in (0.0, -2.0):
            rain, _ = blend_experts(*self.e, self.mix, log_floor=floor)
            self.assertTrue(torch.equal(rain, _reference_blend(*self.e, self.mix, floor)), floor)
        rain, _ = blend_experts(*self.e, self.mix)
        self.assertTrue(torch.equal(rain, _reference_blend(*self.e, self.mix, 0.0)))

    def test_floor_zero_gives_non_negative_experts(self):
        _, experts_mm = blend_experts(*self.e, self.mix, log_floor=0.0)
        self.assertGreaterEqual(experts_mm.min().item(), 0.0)

    def test_eraser_needs_the_negative_floor(self):
        """A far-field pixel: a Himawari expert at its floor with weight 0.731 cancels
        the other experts at -2.0, but not at 0.0."""
        mix = torch.tensor([0.137, 0.132, 0.731]).view(1, 3, 1, 1)
        e_gauge = torch.log1p(torch.tensor(2.75)).view(1, 1, 1, 1)
        e_gpm = torch.log1p(torch.tensor(3.12)).view(1, 1, 1, 1)
        e_sat = torch.full((1, 1, 1, 1), -5.0)
        negative, _ = blend_experts(e_gauge, e_gpm, e_sat, mix, log_floor=-2.0)
        zero, _ = blend_experts(e_gauge, e_gpm, e_sat, mix, log_floor=0.0)
        self.assertLess(torch.expm1(negative).item(), 0.2)
        self.assertAlmostEqual(torch.expm1(zero).item(), 0.137 * 2.75 + 0.132 * 3.12, places=3)

    def test_model_forward_returns_floored_experts(self):
        mcfg = ModelConfig()
        mcfg.EXPERT_LOG_FLOOR = 0.0
        model = build_model(mcfg, grid_coords_path=str(GRID))
        model.eval()
        g = torch.Generator().manual_seed(1)
        lat = torch.empty(1, 3).uniform_(-37.5, -36.0, generator=g)
        lon = torch.empty(1, 3).uniform_(174.0, 175.5, generator=g)
        with torch.no_grad():
            out = model(
                torch.randn(1, 6, 6, 100, 112, generator=g),
                torch.randn(1, 4, 100, 112, generator=g),
                torch.randn(1, 1, 100, 112, generator=g),
                torch.stack([lat, lon], dim=-1),
                torch.randn(1, 3, generator=g),
                torch.ones(1, 3, dtype=torch.bool),
            )
        self.assertEqual(model._expert_log_floor, 0.0)
        self.assertEqual(tuple(out["experts_mm"].shape), (1, 3, 100, 112))
        self.assertGreaterEqual(out["experts_mm"].min().item(), 0.0)
        blended = (out["mix_weights"] * out["experts_mm"]).sum(dim=1, keepdim=True)
        self.assertTrue(torch.allclose(out["rain_m"], torch.log1p(blended), atol=1e-5))   # the gate's blend M


if __name__ == "__main__":
    unittest.main()
