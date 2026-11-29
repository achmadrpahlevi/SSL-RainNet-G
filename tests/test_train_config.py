"""train_g configuration, checkpoint settings, the checkpoint rule and the far/near monitor."""
import dataclasses
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from model_fixtures import GRID, seeded_model  # noqa: E402
from train_g import (  # noqa: E402
    BestTracker, GColabConfig, _make_lcfg, _make_mcfg, build_model_from_ckpt,
    check_resume_config, far_lut_path, far_near_metrics, far_near_stats, model_config_dict,
    resolve_paths, run_config_dict,
)

STATS = {"gpm_mean": np.array([0.0838]), "gpm_std": np.array([0.345]),
         "gauge_log_mean_by_fold": np.array([0.08]), "gauge_log_std_by_fold": np.array([0.3])}
DATA_CONFIG = {"GPM_SCALE": 0.5, "gpm_mean": 0.0838, "gpm_std": 0.345}


MODEL_SETTINGS = dict(
    YEAR=2025, K_FOLDS=5, TRAIN_MONTHS=(2, 3, 5, 6, 8, 9, 11, 12), VAL_MONTHS=(1, 4, 7, 10), TEST_MONTHS=(4, 10),
    EPOCHS=30, FROZEN_WARMUP_EPOCHS=5, WARMUP_EPOCHS=5, LR=5e-5, WEIGHT_DECAY=1e-5, BATCH=8,
    NUM_WORKERS=2, AMP=True, EMA_DECAY=0.99, PATIENCE=10, MIN_DELTA=0.0002, MIN_DELTA_RMSE=0.002,
    SEED=42, W_MGR=1.0, W_ANCHOR=1.0, W_SMOOTH=0.3, SMOOTH_MODE="excess_tv", SUPPLY_FRAC=0.6,
    GAUGE_DROPOUT_P=0.15, HEAVY_THR_MM=5.0, HEAVY_WEIGHT=3.0, EXPERT_LOG_FLOOR=0.0, OUTPUT_STAGE=True,
    STAGE_LR=1e-3, USE_HIMAWARI_EXPERT=True, USE_GPM_EXPERT=True, USE_SOURCE_GATE=True, GPM_SCALE=0.5,
    BEST_FAR_RATIO_MIN=0.6)


class ConfigTests(unittest.TestCase):
    def test_defaults_are_the_model(self):
        # GColabConfig's defaults define the model: every setting that is not a path
        cfg = GColabConfig()
        fields = {f.name for f in dataclasses.fields(cfg)}
        paths = {n for n in fields if n.startswith("_") or n.endswith(("_DIR", "_PATH", "_ROOT"))}
        self.assertEqual(fields - paths, set(MODEL_SETTINGS))
        self.assertEqual({k: getattr(cfg, k) for k in MODEL_SETTINGS}, MODEL_SETTINGS)

    def test_loss_settings_from_another_copy_of_the_code_are_refused(self):
        import train_g

        @dataclasses.dataclass
        class OtherLossConfig(train_g.LossConfig):
            w_imerg: float = 0.3

        original = train_g.LossConfig
        train_g.LossConfig = OtherLossConfig
        try:
            with self.assertRaises(RuntimeError) as ctx:
                _make_lcfg(GColabConfig())
        finally:
            train_g.LossConfig = original
        self.assertIn("w_imerg", str(ctx.exception))

    def test_settings_reach_loss_and_model_configs(self):
        cfg = GColabConfig(EXPERT_LOG_FLOOR=-2.0, SMOOTH_MODE="tv")
        lcfg, mcfg = _make_lcfg(cfg), _make_mcfg(cfg)
        self.assertEqual(lcfg.smooth_mode, "tv")
        self.assertEqual(mcfg.EXPERT_LOG_FLOOR, -2.0)
        self.assertEqual(model_config_dict(cfg), {"EXPERT_LOG_FLOOR": -2.0, "OUTPUT_STAGE": True})

    def test_resolve_paths_and_table_location(self):
        cfg = GColabConfig()
        cfg.DRIVE_ROOT = "X:/root"
        resolve_paths(cfg)
        self.assertEqual(cfg.CKPT_DIR_PATH, str(Path("X:/root") / "checkpoints"))
        self.assertEqual(cfg.NORM_STATS_PATH, str(Path("X:/root") / "checkpoints" / "norm_stats.json"))
        self.assertEqual(cfg.GRID_COORDS_PATH, str(Path("X:/root") / "processed" / "grid_coords.npz"))
        self.assertEqual(far_lut_path(cfg, 3), Path("X:/root") / "checkpoints" / "far_field_lut_fold3.json")
        cfg.FAR_LUT_PATH = "D:/tables/lut_{fold}.json"
        self.assertEqual(far_lut_path(cfg, 3), Path("D:/tables/lut_3.json"))


class CheckpointLoaderTests(unittest.TestCase):
    def setUp(self):
        self.cfg = GColabConfig()
        self.cfg.GRID_COORDS_PATH = str(GRID)

    def test_build_model_from_ckpt_applies_the_stored_floor(self):
        model = seeded_model()
        with tempfile.TemporaryDirectory() as d:
            paths = {}
            for floor in (0.0, -2.0):
                paths[floor] = Path(d) / f"floor{floor}.ckpt"
                torch.save({"model": model.state_dict(), "data_config": DATA_CONFIG,
                            "model_config": {"EXPERT_LOG_FLOOR": floor, "OUTPUT_STAGE": True}}, paths[floor])
            built = {f: build_model_from_ckpt(self.cfg, STATS, 0, p) for f, p in paths.items()}
        self.assertEqual(built[0.0]._expert_log_floor, 0.0)
        self.assertEqual(built[-2.0]._expert_log_floor, -2.0)
        self.assertFalse(built[0.0].training)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(built[0.0].state_dict()[key], value), key)

    def test_checkpoints_without_their_settings_are_refused(self):
        state = seeded_model().state_dict()
        with tempfile.TemporaryDirectory() as d:
            no_data, no_model = Path(d) / "no_data.ckpt", Path(d) / "no_model.ckpt"
            torch.save({"model": state, "model_config": {"EXPERT_LOG_FLOOR": 0.0}}, no_data)
            torch.save({"model": state, "data_config": DATA_CONFIG}, no_model)
            for path in (no_data, no_model):
                with self.assertRaises(ValueError):
                    build_model_from_ckpt(self.cfg, STATS, 0, path)


class BestTrackerTests(unittest.TestCase):
    def test_without_guard_it_is_the_best_rmse(self):
        t = BestTracker(guard=None, min_delta=0.002)
        steps = [t.update(r, float("nan")) for r in (0.40, 0.41, 0.399, 0.39)]
        self.assertEqual([s.save_best for s in steps], [True, False, False, True])
        self.assertEqual([s.improved for s in steps], [True, False, False, True])
        self.assertFalse(any(s.save_unguarded for s in steps))
        self.assertEqual(t.best_rmse, 0.39)

    def test_guard_holds_best_for_epochs_that_reach_the_far_ratio(self):
        t = BestTracker(guard=0.6, min_delta=0.002)
        s1 = t.update(0.40, 0.20)            # best RMSE, far field still dry
        s2 = t.update(0.41, 0.70)            # worse RMSE, first epoch that qualifies
        s3 = t.update(0.39, 0.65)            # better on both
        s4 = t.update(0.38, float("nan"))    # NaN ratio never qualifies
        self.assertEqual((s1.improved, s1.save_best, s1.save_unguarded), (True, False, True))
        self.assertEqual((s2.improved, s2.save_best, s2.save_unguarded), (False, True, False))
        self.assertEqual((s3.improved, s3.save_best, s3.save_unguarded), (True, True, True))
        self.assertEqual((s4.improved, s4.save_best, s4.save_unguarded), (True, False, True))
        self.assertEqual((t.best_rmse, t.best_rmse_any), (0.39, 0.38))

    def test_guard_never_reached_leaves_best_unset(self):
        t = BestTracker(guard=0.6, min_delta=0.002)
        t.update(0.40, 0.1)
        self.assertFalse(math.isfinite(t.best_rmse))


class ResumeConfigTests(unittest.TestCase):
    """A resumed run must not silently switch its objective, floor, stage or checkpoint rule."""

    def test_same_settings_resume(self):
        cfg = GColabConfig()
        check_resume_config({"run_config": run_config_dict(cfg)}, cfg)

    def test_changed_settings_refuse_to_resume(self):
        with self.assertRaises(RuntimeError) as ctx:
            check_resume_config({"run_config": run_config_dict(GColabConfig())},
                                GColabConfig(SMOOTH_MODE="tv"))
        self.assertIn("SMOOTH_MODE", str(ctx.exception))

    def test_more_epochs_is_not_a_settings_change(self):
        check_resume_config({"run_config": run_config_dict(GColabConfig())}, GColabConfig(EPOCHS=40))

    def test_checkpoint_without_run_settings_refuses_to_resume(self):
        with self.assertRaises(RuntimeError):
            check_resume_config({"model": {}}, GColabConfig())

    def test_run_saved_without_the_stage_key_resumes_without_the_stage(self):
        # runs without the output stage left OUTPUT_STAGE out of run_config
        saved = {k: v for k, v in run_config_dict(GColabConfig(OUTPUT_STAGE=False)).items() if k != "OUTPUT_STAGE"}
        check_resume_config({"run_config": saved}, GColabConfig(OUTPUT_STAGE=False))
        with self.assertRaises(RuntimeError):
            check_resume_config({"run_config": saved}, GColabConfig())


class FarNearTests(unittest.TestCase):
    def test_sums_and_metrics(self):
        rain_mm = torch.tensor([[0.0, 0.2, 1.0, 3.0]]).view(1, 1, 1, 4)
        conf = torch.tensor([[0.0, 0.01, 0.9, 0.3]]).view(1, 1, 1, 4)
        acc = far_near_stats(torch.log1p(rain_mm), conf)
        self.assertEqual((acc["far_n"], acc["far_wet"], acc["near_n"]), (2, 1, 1))
        self.assertAlmostEqual(acc["far_sum"], 0.2, places=5)
        self.assertAlmostEqual(acc["near_sum"], 1.0, places=5)
        m = far_near_metrics(acc)
        self.assertAlmostEqual(m["far_near_ratio"], 0.1, places=5)   # (0.2 / 2) / (1.0 / 1)
        self.assertAlmostEqual(m["far_wet"], 0.5)

    def test_empty_regions_give_nan_not_an_error(self):
        m = far_near_metrics({"far_sum": 0.0, "far_n": 0, "far_wet": 0, "near_sum": 0.0, "near_n": 0})
        self.assertTrue(math.isnan(m["far_near_ratio"]) and math.isnan(m["far_wet"]))


if __name__ == "__main__":
    unittest.main()
