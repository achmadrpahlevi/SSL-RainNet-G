"""Ablation of SSL-RainNet-G: variants, report and notebook 04."""
import dataclasses
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
import ablation_report as ar  # noqa: E402
import eval_gauges as eg  # noqa: E402
import make_ablation_notebook as man  # noqa: E402
from make_notebooks import write_nb  # noqa: E402
from train_g import GColabConfig  # noqa: E402


class _Stop(Exception):
    pass


class _StubModel:
    _lat_max, _lat_min, _lon_min, _lon_max = -35.7, -37.7, 173.6, 175.9

    def __init__(self):
        import torch
        self.gauge_residual_proj = torch.nn.Linear(1, 1)

    def to(self, _device):
        return self

    def eval(self):
        return self


class EvalModeTests(unittest.TestCase):
    """The ablation is scored on validation days; the test days are never read."""

    def _mode_used(self, **kwargs):
        seen = {}

        def fake_dataset(*args, mode, **_kw):
            seen["mode"] = mode
            raise _Stop

        cfg = GColabConfig()
        stats = {"gauge_log_mean_by_fold": [0.0], "gauge_log_std_by_fold": [1.0],
                 "gpm_mean": [0.0], "gpm_std": [1.0]}
        original = eg.RainNetGDataset
        eg.RainNetGDataset = fake_dataset
        try:
            with self.assertRaises(_Stop):
                eg.collect_test_fold(_StubModel(), 0, cfg, stats, {1: None}, None, None, None, "cpu",
                                     **kwargs)
        finally:
            eg.RainNetGDataset = original
        return seen["mode"]

    def test_default_is_test(self):
        self.assertEqual(self._mode_used(), "test")

    def test_val_mode_reads_validation_days(self):
        self.assertEqual(self._mode_used(mode="val"), "val")

    def test_unknown_mode_refused(self):
        with self.assertRaises(ValueError):
            self._mode_used(mode="train")


class VariantTests(unittest.TestCase):
    def test_tags(self):
        self.assertEqual(list(ar.VARIANTS), [
            "REF", "A1_no_sat", "A2_no_gpm", "A3_equal_gate", "A4_no_dropout",
            "B1_no_stage", "B2_plain_tv", "B3_no_smooth", "B4_floor_neg2", "B5_no_guard",
            "R_seed43"])

    def test_each_trained_variant_changes_one_thing(self):
        fields = {f.name for f in dataclasses.fields(GColabConfig)}
        for tag, v in ar.VARIANTS.items():
            for key in v["overrides"]:
                self.assertIn(key, fields, tag)
            n_changes = len(v["overrides"])
            if v["train"]:
                self.assertEqual(n_changes, 0 if tag == "REF" else 1, tag)
                self.assertNotIn("ckpt", v, tag)
            else:
                self.assertEqual(n_changes, 0, tag)

    def test_reference_is_trained_like_the_variants(self):
        # the fold-0 run in Result/model picked its checkpoint on the validation days of months 1
        # and 7 only; the variants pick theirs on all four holdout months, the days they are scored
        # on. The reference must be trained under notebook 04's protocol, or every delta mixes in
        # that difference.
        self.assertTrue(ar.VARIANTS["REF"]["train"])
        self.assertEqual(ar.VARIANTS["REF"]["overrides"], {})

    def test_no_guard_reads_the_reference_run(self):
        # B5 differs from REF only in the checkpoint rule: the same training run, its other file
        self.assertFalse(ar.VARIANTS["B5_no_guard"]["train"])
        self.assertEqual(ar.VARIANTS["B5_no_guard"]["ckpt"],
                         "ablation/REF/fold0_best_unguarded.ckpt")

    def test_overrides_differ_from_the_defaults(self):
        base = {f.name: f.default for f in dataclasses.fields(GColabConfig)}
        for tag, v in ar.VARIANTS.items():
            for key, value in v["overrides"].items():
                self.assertNotEqual(base[key], value, f"{tag}: {key} is already {value}")

    def test_variants_change_only_their_overrides(self):
        # the model's settings are GColabConfig's defaults; notebook 04 applies nothing else
        self.assertEqual(man.CONFIG.count("setattr("), 1)
        self.assertIn('for key, value in SPEC["overrides"].items():', man.CONFIG)

    def test_far_checks_follow_the_evaluator(self):
        import eval_far_field
        self.assertEqual(ar.FAR_CHECKS, tuple(eval_far_field.THRESHOLDS))


def _write(root: Path, tag: str, r2: float, ff_pass=(True,) * 6, far15=0.5):
    d = root / tag
    d.mkdir(parents=True)
    (d / "val_metrics.json").write_text(json.dumps({
        "mode": "val",
        "8F_bilinear": {"model": {"r2": r2, "rmse_mm": 0.4, "mae_mm": 0.1, "cc": 0.9},
                        "idw": {"r2": 0.78}},
        "8C_distance_bins": [{"bin_km": "0-5", "r2_model": 0.85}, {"bin_km": "15-inf", "r2_model": far15}],
        "8G_heavy_rain": {"categorical": [{"thr_mm": t, "model": {"csi": c}}
                                          for t, c in ((1.0, 0.6), (5.0, 0.5), (10.0, 0.4))]}}))
    names = list(ar.FAR_CHECKS)
    (d / "far_field_eval.json").write_text(json.dumps({
        "values": {n: 1.0 for n in names}, "pass": dict(zip(names, ff_pass))}))


class ReportTests(unittest.TestCase):
    def test_rows_deltas_and_noise(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _write(root, "REF", 0.80)
            _write(root, "B1_no_stage", 0.79, ff_pass=(True,) * 4 + (False, True))
            _write(root, "R_seed43", 0.797)
            (root / "A1_no_sat").mkdir()                       # started, not finished: skipped
            rows = ar.ablation_rows(root)
        self.assertEqual([r["tag"] for r in rows], ["REF", "B1_no_stage", "R_seed43"])
        b1 = rows[1]
        self.assertAlmostEqual(b1["delta_r2"], 0.01)
        self.assertEqual(b1["far_pass"], 5)
        self.assertEqual(b1["r2_far15"], 0.5)
        self.assertEqual(b1["csi10"], 0.4)
        self.assertAlmostEqual(ar.seed_noise(rows), 0.003)

    def test_no_reference_no_deltas(self):
        with tempfile.TemporaryDirectory() as d:
            _write(Path(d), "A1_no_sat", 0.7)
            rows = ar.ablation_rows(Path(d))
        self.assertNotIn("delta_r2", rows[0])
        self.assertIsNone(ar.seed_noise(rows))


class NotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "04.ipynb"
            write_nb(path, man.build_04())
            nb = json.loads(path.read_text(encoding="utf-8"))
        cls.cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        cls.code = "\n".join(cls.cells)

    def test_cells_compile(self):
        for i, src in enumerate(self.cells):
            compile(src, f"cell{i}", "exec")
        self.assertTrue(self.cells[0].lstrip().startswith("VARIANT = None"))

    def test_never_reads_test_days(self):
        self.assertIn('mode="val"', self.code)
        self.assertNotIn("test_metrics", self.code)
        self.assertNotIn('mode="test"', self.code)

    def test_output_folder_must_exist_first(self):
        self.assertIn('"ablation"', self.code)
        self.assertLess(self.code.index("FileNotFoundError"), self.code.index("load_months("))

    def test_drive_code_guards(self):
        self.assertIn('getattr(GColabConfig(), "OUTPUT_STAGE", False)', self.code)
        self.assertIn('"mode" not in inspect.signature(collect_test_fold).parameters', self.code)

    def test_model_rebuilt_with_the_variant_flags(self):
        # USE_* expert/gate flags are not stored in the checkpoint: the evaluation must build the model
        # from the variant's config, or A1-A3 would be scored with all experts on
        self.assertIn("build_model_from_ckpt(rcfg,", self.code)
        self.assertNotIn("build_model_from_ckpt(cfg,", self.code)

    def test_reseeds_before_training(self):
        self.assertLess(self.code.index("_lib._seed_everything(rcfg.SEED)"),
                        self.code.index("run_fold_training_g("))


if __name__ == "__main__":
    unittest.main()
