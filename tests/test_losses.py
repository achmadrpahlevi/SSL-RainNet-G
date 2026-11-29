"""The training objective: masked gauge reconstruction, anchoring and smoothness."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from far_fixtures import joint_inputs  # noqa: E402
from losses_g import (  # noqa: E402
    LossConfig, compute_joint_loss, excess_tv_loss, smoothness_loss,
)


class JointLossTests(unittest.TestCase):
    def test_terms_and_weighted_total(self):
        out, batch, im, tm, stats = joint_inputs()
        lcfg = LossConfig(smooth_mode="tv")
        total, terms = compute_joint_loss(out, batch, im, tm, lcfg, stats, fold=0)
        # term values recorded on this fixture; the term functions must not drift
        for key, value in {"mgr": 0.9805949, "anchor": 1.2931182, "smooth": 0.6670383}.items():
            self.assertAlmostEqual(terms[key], value, places=6, msg=key)
        self.assertEqual(sorted(terms), ["anchor", "mgr", "smooth", "total"])
        expected = lcfg.w_mgr * terms["mgr"] + lcfg.w_anchor * terms["anchor"] + lcfg.w_smooth * terms["smooth"]
        self.assertAlmostEqual(total.item(), expected, places=5)
        self.assertAlmostEqual(terms["total"], total.item(), places=6)

    def test_default_smoothness_is_excess_tv(self):
        out, batch, im, tm, stats = joint_inputs()
        self.assertEqual(LossConfig().smooth_mode, "excess_tv")
        _, terms = compute_joint_loss(out, batch, im, tm, LossConfig(), stats, fold=0)
        gpm_logmm = batch["x_gpm"] * float(stats["gpm_std"][0]) + float(stats["gpm_mean"][0])
        ref = excess_tv_loss(out["rain"], gpm_logmm, out["gauge_map"][:, 1:2])
        self.assertAlmostEqual(terms["smooth"], ref.item(), places=6)

    def test_unknown_smooth_mode_raises(self):
        out, batch, im, tm, stats = joint_inputs()
        with self.assertRaises(ValueError):
            compute_joint_loss(out, batch, im, tm, LossConfig(smooth_mode="tvv"), stats, fold=0)


class ExcessTvTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(3)
        self.gpm = torch.log1p(torch.rand(1, 1, 12, 12, generator=g) * 5.0)
        self.conf = torch.zeros(1, 1, 12, 12)

    def test_zero_for_a_field_shaped_like_imerg(self):
        self.assertEqual(excess_tv_loss(self.gpm.clone(), self.gpm, self.conf).item(), 0.0)

    def test_zero_for_a_flat_zero_field(self):
        self.assertEqual(excess_tv_loss(torch.zeros_like(self.gpm), self.gpm, self.conf).item(), 0.0)

    def test_positive_for_speckle_beyond_imerg(self):
        speckle = torch.zeros(1, 1, 12, 12)
        speckle[..., ::2, ::2] = 1.0
        self.assertGreater(excess_tv_loss(speckle, torch.zeros(1, 1, 12, 12), self.conf).item(), 0.1)

    def test_plain_tv_rates_the_blank_field_below_imerg(self):
        """Why excess_tv is the default: plain TV prefers erasing rain."""
        self.assertEqual(smoothness_loss(torch.zeros_like(self.gpm), self.conf).item(), 0.0)
        self.assertGreater(smoothness_loss(self.gpm, self.conf).item(), 0.0)


if __name__ == "__main__":
    unittest.main()
