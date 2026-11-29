"""The per-hour gauge/IMERG ratio k of the output stage (hourly_scale.hour_scale)."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from hourly_scale import HourlyScaleConfig, hour_scale  # noqa: E402

CFG = HourlyScaleConfig()


class HourScaleTests(unittest.TestCase):
    def test_clear_over_estimate(self):
        self.assertEqual(hour_scale([1.0] * 12, [2.5] * 12, CFG), (0.4, "over"))

    def test_never_scaled_up(self):
        self.assertEqual(hour_scale([2.5] * 12, [1.0] * 12, CFG), (1.0, "none"))

    def test_k_is_clipped_low(self):
        self.assertEqual(hour_scale([0.5] * 12, [20.0] * 12, CFG), (0.3, "over"))

    def test_gauges_dry(self):
        """IMERG drizzle or a false alarm over dry gauges does not trigger."""
        self.assertEqual(hour_scale([0.2] * 12, [2.0] * 12, CFG), (1.0, "gauges_dry"))

    def test_few_wet_points(self):
        self.assertEqual(hour_scale([1.0] * 9 + [0.0] * 3, [0.05] * 12, CFG), (1.0, "few_wet"))

    def test_half_mm_readings_after_float32_round_trip_count_as_rain(self):
        """A 0.5 mm reading comes back as 0.49999997 on some folds after the
        dataset's float32 normalisation; it must still count as real rain."""
        g = [float(np.float32(0.49999997))] * 12
        self.assertEqual(hour_scale(g, [2.0] * 12, CFG)[1], "over")

    def test_dry_imerg(self):
        self.assertEqual(hour_scale([1.0] * 12, [0.005] * 12, CFG), (1.0, "imerg_dry"))

    def test_mixed_directions(self):
        # ratio 6/13.2 = 0.45 but only 8 of 12 wet points (67%) are below IMERG
        self.assertEqual(hour_scale([0.5] * 12, [1.6] * 8 + [0.1] * 4, CFG), (1.0, "none"))

    def test_ratio_between_limits(self):
        self.assertEqual(hour_scale([0.7] * 12, [1.0] * 12, CFG), (1.0, "none"))


if __name__ == "__main__":
    unittest.main()
