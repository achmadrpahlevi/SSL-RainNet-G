import math
import unittest

import numpy as np

from scripts.gauge_parsing import parse_rainfall_cell


class GaugeParsingTests(unittest.TestCase):
    def test_numeric_strings_are_preserved(self):
        self.assertAlmostEqual(parse_rainfall_cell("9.807435126060211"), 9.807435126060211)
        self.assertAlmostEqual(parse_rainfall_cell(" 13.455866523143165 "), 13.455866523143165)

    def test_true_zeros_are_preserved(self):
        for value in (0, 0.0, "0", "0.0", np.float32(0.0)):
            self.assertEqual(parse_rainfall_cell(value), 0.0)

    def test_missing_like_values_become_nan(self):
        for value in (None, "", " ", "NaN", "nan", "N/A", "-"):
            self.assertTrue(math.isnan(parse_rainfall_cell(value)))

    def test_unparseable_values_become_nan(self):
        self.assertTrue(math.isnan(parse_rainfall_cell("trace")))


if __name__ == "__main__":
    unittest.main()
