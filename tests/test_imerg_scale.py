"""Hourly IMERG = mean of the two half-hourly rates: loaders, checkpoints, tables and evaluation."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_far_field_lut as bfl  # noqa: E402
import eval_far_field as eff  # noqa: E402
from dataset_g import GConfig, load_month_eager  # noqa: E402
from far_field import save_lut  # noqa: E402
from far_fixtures import toy_lut  # noqa: E402
from model_fixtures import GRID, seeded_model  # noqa: E402
from train_g import (  # noqa: E402
    GColabConfig, _make_gcfg, build_model_from_ckpt, check_data_config, check_lut_scale,
    data_config_dict,
)


def write_month(d: Path, year: int = 2025, month: int = 6, hours: int = 3) -> np.ndarray:
    """Synthetic month files; returns the stored GPM array (hours, 2, 2, 2)."""
    t0 = np.datetime64(f"{year}-{month:02d}-01T00:00", "us")
    gpm_x = np.array([[[[1.0, 0.9], [3.0, 0.8]], [[np.nan, 0.7], [0.5, 0.6]]]] * hours, dtype=np.float16)
    np.savez(d / f"GPM_{year}_{month:02d}_auckland.npz", X=gpm_x,
             time=t0 + np.arange(hours) * np.timedelta64(1, "h"), mask=np.ones(hours, np.uint8))
    np.savez(d / f"Himawari_{year}_{month:02d}_auckland.npz",
             X=np.zeros((6 * hours, 2, 2, 6), np.float16),
             time=t0 + np.arange(6 * hours) * np.timedelta64(10, "m"), mask=np.ones(6 * hours, np.uint8))
    return gpm_x


class LoaderScaleTests(unittest.TestCase):
    def test_default_halves_precipitation_only(self):
        with tempfile.TemporaryDirectory() as d:
            stored = write_month(Path(d))
            md = load_month_eager(6, GConfig(DATASET_DIR=d))
        np.testing.assert_array_equal(md["X_gpm"][..., 0], stored[..., 0] * np.float16(0.5))
        np.testing.assert_array_equal(md["X_gpm"][..., 1], stored[..., 1])   # quality index untouched
        self.assertTrue(np.isnan(md["X_gpm"][0, 1, 0, 0]))                   # NaN kept
        self.assertEqual(md["X_gpm"].dtype, np.float16)

    def test_scale_one_returns_the_file_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            stored = write_month(Path(d))
            md = load_month_eager(6, GConfig(DATASET_DIR=d, GPM_SCALE=1.0))
        np.testing.assert_array_equal(md["X_gpm"], stored)

    def test_colab_config_passes_the_scale(self):
        self.assertEqual(_make_gcfg(GColabConfig()).GPM_SCALE, 0.5)
        self.assertEqual(_make_gcfg(GColabConfig(GPM_SCALE=1.0)).GPM_SCALE, 1.0)


STATS_1 = {"gpm_mean": np.array([0.1128]), "gpm_std": np.array([0.4018]),
           "gauge_log_mean_by_fold": np.array([0.07]), "gauge_log_std_by_fold": np.array([0.28])}
STATS_05 = dict(STATS_1, gpm_mean=np.array([0.0700]), gpm_std=np.array([0.2900]))


class DataConfigGuardTests(unittest.TestCase):
    def test_matching_config_passes(self):
        cfg = GColabConfig()
        check_data_config({"data_config": data_config_dict(cfg, STATS_05)}, cfg, STATS_05)

    def test_scale_mismatch_raises(self):
        with self.assertRaises(ValueError) as ctx:
            check_data_config({"data_config": data_config_dict(GColabConfig(), STATS_05)},
                              GColabConfig(GPM_SCALE=1.0), STATS_05)
        self.assertIn("GPM_SCALE", str(ctx.exception))

    def test_stats_mismatch_raises(self):
        cfg = GColabConfig()
        with self.assertRaises(ValueError) as ctx:
            check_data_config({"data_config": data_config_dict(cfg, STATS_05)}, cfg, STATS_1)
        self.assertIn("gpm_mean", str(ctx.exception))

    def test_checkpoint_without_imerg_units_is_refused(self):
        with self.assertRaises(ValueError):
            check_data_config({"model": {}}, GColabConfig(), STATS_05)

    def test_build_model_from_ckpt_applies_the_guard(self):
        cfg = GColabConfig()
        cfg.GRID_COORDS_PATH = str(GRID)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.ckpt"
            torch.save({"model": seeded_model().state_dict(),
                        "model_config": {"EXPERT_LOG_FLOOR": 0.0, "OUTPUT_STAGE": True},
                        "data_config": data_config_dict(GColabConfig(), STATS_05)}, path)
            with self.assertRaises(ValueError):
                build_model_from_ckpt(cfg, STATS_1, 0, path)
            self.assertIsNotNone(build_model_from_ckpt(cfg, STATS_05, 0, path))


class TableScaleTests(unittest.TestCase):
    def test_builder_loader_halves_precipitation(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "Dataset").mkdir()
            stored = write_month(Path(d) / "Dataset")
            md = bfl._load_month_index(Path(d), 2025, 6)
        np.testing.assert_array_equal(md["X_gpm"][..., 0], stored[..., 0] * np.float16(0.5))
        np.testing.assert_array_equal(md["X_gpm"][..., 1], stored[..., 1])

    def test_table_scale_must_match_the_run(self):
        lut = toy_lut()
        with self.assertRaises(ValueError):              # no gpm_scale recorded
            check_lut_scale(lut, GColabConfig())
        lut.meta["gpm_scale"] = 1.0
        with self.assertRaises(ValueError):
            check_lut_scale(lut, GColabConfig())
        lut.meta["gpm_scale"] = 0.5
        check_lut_scale(lut, GColabConfig())


class EvaluationScaleTests(unittest.TestCase):
    """Evaluation must refuse a table or checkpoint in other IMERG units."""

    def test_far_field_evaluation_refuses_a_table_at_another_scale(self):
        lut = toy_lut()
        lut.meta["gpm_scale"] = 1.0
        with self.assertRaises(ValueError) as ctx:
            eff.evaluate_far_field(None, {}, None, None, STATS_05, 0, None, GColabConfig(),
                                   lut, torch.device("cpu"))
        self.assertIn("gpm_scale", str(ctx.exception))

    def test_cli_sets_scale_statistics_and_table(self):
        args = eff.parse_args(["--ckpt", "c.ckpt", "--out", "o", "--drive-root", "X:/root",
                               "--gpm-scale", "1.0", "--norm-stats", "X:/s.json",
                               "--lut", "X:/lut{fold}.json"])
        cfg = eff.cli_config(args)
        self.assertEqual(cfg.GPM_SCALE, 1.0)
        self.assertEqual(cfg.NORM_STATS_PATH, "X:/s.json")
        self.assertEqual(str(eff.far_lut_path(cfg, 0)), str(Path("X:/lut0.json")))
        default = eff.cli_config(eff.parse_args(["--ckpt", "c", "--out", "o", "--drive-root", "X:/root"]))
        self.assertEqual(default.GPM_SCALE, 0.5)
        self.assertEqual(default.NORM_STATS_PATH, str(Path("X:/root") / "checkpoints" / "norm_stats.json"))
        self.assertEqual(eff.far_lut_path(default, 2),
                         Path("X:/root") / "checkpoints" / "far_field_lut_fold2.json")

    def test_cli_inputs_are_checked_before_data_loading(self):
        with tempfile.TemporaryDirectory() as d:
            ckpt, lut_path = Path(d) / "model.ckpt", Path(d) / "lut0.json"
            torch.save({"model": seeded_model().state_dict(),
                        "data_config": data_config_dict(GColabConfig(), STATS_05)}, ckpt)
            lut = toy_lut()
            lut.meta["gpm_scale"] = 0.5
            save_lut(lut, lut_path)
            cfg = GColabConfig(FAR_LUT_PATH=str(Path(d) / "lut{fold}.json"))
            self.assertEqual(eff.check_inputs(cfg, STATS_05, ckpt, 0).meta["gpm_scale"], 0.5)
            with self.assertRaises(ValueError):                     # session in stored units
                eff.check_inputs(GColabConfig(GPM_SCALE=1.0, FAR_LUT_PATH=cfg.FAR_LUT_PATH), STATS_1, ckpt, 0)
            with self.assertRaises(ValueError):                     # table in stored units
                lut.meta["gpm_scale"] = 1.0
                save_lut(lut, lut_path)
                eff.check_inputs(cfg, STATS_05, ckpt, 0)


if __name__ == "__main__":
    unittest.main()
