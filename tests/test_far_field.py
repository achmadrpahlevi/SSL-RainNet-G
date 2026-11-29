"""Tests for far_field.py: the gauge-calibrated far-field table and its targets."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from far_field import (  # noqa: E402
    B13_BAND, IMERG_EDGES_MM, b13_coldest, build_lut, far_field_targets, load_lut, save_lut,
)
from far_fixtures import STATS, toy_lut, x_him_from_bt  # noqa: E402


class LutTests(unittest.TestCase):
    def test_cell_means_wet_shares_and_shape(self):
        lut = toy_lut()
        self.assertEqual(lut.shape, (6, 5))
        self.assertEqual(lut.mean_mm[3, 2], 32.0)
        self.assertEqual(lut.wet_share[0, 0], 0.0)    # 0 mm is dry
        self.assertEqual(lut.wet_share[0, 1], 1.0)    # 1 mm is wet
        self.assertFalse(lut.fallback.any())
        self.assertEqual(lut.meta["n_gauge_hours"], 30)

    def test_thin_cells_fall_back_to_their_imerg_row(self):
        # IMERG 1-3 mm row: 40 gauge-hours in the <225 K cell, 1 in the 225-240 K cell
        obs = np.r_[np.full(40, 2.0), 9.0]
        imerg = np.full(41, 2.0)
        bt = np.r_[np.full(40, 210.0), 230.0]
        lut = build_lut(obs, imerg, bt, min_count=30)
        self.assertFalse(lut.fallback[3, 0])
        self.assertTrue(lut.fallback[3, 1])
        self.assertAlmostEqual(lut.mean_mm[3, 0], 2.0)
        self.assertAlmostEqual(lut.mean_mm[3, 1], (40 * 2.0 + 9.0) / 41)
        self.assertEqual(lut.mean_mm[0, 0], 0.0)      # a row with no data stays 0

    def test_torch_lookup_matches_numpy_bins_at_edges(self):
        lut = toy_lut()
        imerg = np.array([0.0, 0.1, 0.0999, 0.3, 1.0, 3.0, 10.0, 50.0])
        bt = np.array([225.0, 224.99, 240.0, 255.0, 270.0, 269.9, 300.0, 200.0])
        cells = lut.cells(imerg, bt)
        self.assertEqual(int(cells[0]), 0 * 5 + 1)     # IMERG 0 -> row 0; BT 225 K -> column 1
        self.assertEqual(int(cells[1]), 1 * 5 + 0)     # IMERG 0.1 -> row 1; BT 224.99 K -> column 0
        mean, wet = lut.lookup(torch.tensor(imerg, dtype=torch.float32),
                               torch.tensor(bt, dtype=torch.float32))
        np.testing.assert_allclose(mean.numpy(), lut.mean_mm.ravel()[cells], rtol=1e-6)
        np.testing.assert_allclose(wet.numpy(), lut.wet_share.ravel()[cells], rtol=1e-6)

    def test_json_round_trip(self):
        lut = toy_lut()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "lut.json"
            save_lut(lut, path)
            back = load_lut(path)
        np.testing.assert_array_equal(back.mean_mm, lut.mean_mm)
        np.testing.assert_array_equal(back.wet_share, lut.wet_share)
        np.testing.assert_array_equal(back.count, lut.count)
        np.testing.assert_array_equal(back.fallback, lut.fallback)
        self.assertEqual(back.imerg_edges, IMERG_EDGES_MM)
        self.assertEqual(back.meta["fold"], 0)

    def test_load_rejects_a_foreign_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.json"
            path.write_text('{"format": "something-else"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_lut(path)

    def test_load_of_a_missing_file_names_the_path(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            load_lut(Path("no/such/far_field_lut_fold9.json"))
        self.assertIn("far_field_lut_fold9.json", str(ctx.exception))


class BtTests(unittest.TestCase):
    BT = torch.tensor([280.0, 230.0, 250.0, 290.0, 260.0, 270.0]).view(1, 6, 1, 1)

    def test_coldest_valid_frame(self):
        out = b13_coldest(x_him_from_bt(self.BT), torch.ones(1, 6, dtype=torch.bool),
                          STATS["him_mean"], STATS["him_std"])
        self.assertAlmostEqual(out.item(), 230.0, places=3)

    def test_invalid_zero_filled_frame_is_ignored(self):
        x = x_him_from_bt(self.BT)
        # the dataset zero-fills an invalid frame BEFORE z-scoring, so it reads as ~0 K
        x[:, 1, B13_BAND] = (0.0 - STATS["him_mean"][B13_BAND]) / STATS["him_std"][B13_BAND]
        mask = torch.tensor([[True, False, True, True, True, True]])
        out = b13_coldest(x, mask, STATS["him_mean"], STATS["him_std"])
        self.assertAlmostEqual(out.item(), 250.0, places=3)

    def test_no_valid_frame_gives_inf_and_the_lookup_survives(self):
        x = x_him_from_bt(torch.full((1, 6, 2, 2), 250.0))
        out = b13_coldest(x, torch.zeros(1, 6, dtype=torch.bool), STATS["him_mean"], STATS["him_std"])
        self.assertTrue(torch.isinf(out).all())
        mean, wet = toy_lut().lookup(torch.full((1, 1, 2, 2), 2.0), out)
        self.assertTrue(torch.isfinite(mean).all() and torch.isfinite(wet).all())

    def test_far_field_targets_shapes_and_values(self):
        imerg_mm = torch.tensor([[0.0, 2.0], [5.0, 20.0]]).view(1, 1, 2, 2)
        x_gpm = (torch.log1p(imerg_mm) - STATS["gpm_mean"][0]) / STATS["gpm_std"][0]
        x_him = x_him_from_bt(torch.full((1, 6, 2, 2), 230.0))
        m, p = far_field_targets(toy_lut(), x_gpm.float(), x_him,
                                 torch.ones(1, 6, dtype=torch.bool), STATS)
        self.assertEqual(tuple(m.shape), (1, 1, 2, 2))
        self.assertFalse(m.requires_grad)
        # BT 230 K -> column 1; IMERG 0, 2, 5, 20 mm -> rows 0, 3, 4, 5
        np.testing.assert_allclose(m.flatten().numpy(), [1.0, 31.0, 41.0, 51.0], rtol=1e-5)
        np.testing.assert_allclose(p.flatten().numpy(), [1.0, 1.0, 1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
