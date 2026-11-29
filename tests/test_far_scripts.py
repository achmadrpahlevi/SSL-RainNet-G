"""Pure helpers of the far-field scripts."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import eval_far_field as eff  # noqa: E402
import eval_gauges as eg  # noqa: E402

GRID = ROOT / "data/processed/grid_coords.npz"


class RegionMaskTests(unittest.TestCase):
    def test_sizes_and_disjoint_near_far(self):
        g = np.load(GRID)
        lat2d, lon2d = g["lat2d"].astype(float), g["lon2d"].astype(float)
        masks = eff.region_masks(np.array([[lat2d[50, 50], lon2d[50, 50]]]), lat2d, lon2d)
        self.assertEqual(int(masks["margins"].sum()), 20 * 112 + 80 * 16)
        self.assertEqual(int(masks["core"].sum()), 45 * 55)
        self.assertTrue(masks["near"][50, 50])
        self.assertFalse((masks["near"] & masks["far"]).any())


class AccumulatorTests(unittest.TestCase):
    @staticmethod
    def _masks():
        z = np.zeros((4, 4), bool)
        near, far, margins, core = z.copy(), z.copy(), z.copy(), z.copy()
        near[:, 0] = True
        far[:, 3] = True
        margins[3, :] = True
        core[:2, :2] = True
        return {"near": near, "far": far, "margins": margins, "core": core}

    def test_uniform_rain_gives_unit_ratios_and_passes(self):
        acc = eff.FarFieldAccumulator(self._masks())
        ones = np.ones((4, 4))
        acc.update(ones, 2.0 * ones, ones, ones, 0.0)
        r = acc.metrics()
        for key in ("margins_core", "wet_far_near", "bin13_far_near",
                    "table_mean_ratio", "table_wet_ratio"):
            self.assertAlmostEqual(r["values"][key], 1.0, msg=key)
        self.assertTrue(r["all_pass"])
        self.assertEqual(r["reference"]["hours"], 1)

    def test_dry_far_field_fails(self):
        rain = np.ones((4, 4))
        rain[:, 3] = 0.0
        acc = eff.FarFieldAccumulator(self._masks())
        acc.update(rain, 2.0 * np.ones((4, 4)), np.ones((4, 4)), np.ones((4, 4)), 0.0)
        r = acc.metrics()
        self.assertEqual(r["values"]["wet_far_near"], 0.0)
        self.assertFalse(r["pass"]["wet_far_near"])
        self.assertFalse(r["all_pass"])

    def test_negative_expert_and_empty_bin_fail_without_crashing(self):
        acc = eff.FarFieldAccumulator(self._masks())
        ones = np.ones((4, 4))
        acc.update(ones, 0.0 * ones, ones, ones, -0.86)     # IMERG 0: the 1-3 mm bin is empty
        r = acc.metrics()
        self.assertTrue(math.isnan(r["values"]["bin13_far_near"]))
        self.assertFalse(r["pass"]["bin13_far_near"])
        self.assertFalse(r["pass"]["min_expert_mm"])


class FoldTestMetricsTests(unittest.TestCase):
    def test_perfect_model_on_synthetic_data(self):
        rng = np.random.default_rng(0)
        t = rng.gamma(1.0, 3.0, 400)
        D = {"tgt": t, "pred_bil": t.copy(), "pred_nn": t.copy(), "gpm_bil": 0.5 * t,
             "idw": np.clip(t + rng.normal(0.0, 0.5, 400), 0.0, None),
             "dist_km": rng.uniform(0.0, 20.0, 400)}
        m = eg.fold_test_metrics(D, fold=0)
        self.assertEqual(m["n_test_obs"], 400)
        self.assertAlmostEqual(m["8F_bilinear"]["model"]["r2"], 1.0)
        self.assertTrue(m["8F_bilinear"]["beats_idw_r2"])
        self.assertEqual([r["bin_km"] for r in m["8C_distance_bins"]], ["0-5", "5-10", "10-15", "15-inf"])
        self.assertEqual([c["thr_mm"] for c in m["8G_heavy_rain"]["categorical"]], [1.0, 5.0, 10.0])

if __name__ == "__main__":
    unittest.main()
