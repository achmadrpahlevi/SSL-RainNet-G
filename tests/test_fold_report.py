"""Per-fold summary of the fold runs (Result/model)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import fold_report as fr  # noqa: E402


def write_test_metrics(path: Path, r2: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "8F_bilinear": {"model": {"r2": r2, "rmse_mm": 0.48}},
        "8C_distance_bins": [{"bin_km": "15-inf", "r2_model": r2 - 0.2}],
        "8G_heavy_rain": {"categorical": [{"thr_mm": 5.0, "model": {"csi": 0.55}},
                                          {"thr_mm": 10.0, "model": {"csi": 0.5}}]}}))


def write_far(path: Path, mean_ratio: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"values": {"table_mean_ratio": mean_ratio, "table_wet_ratio": 1.4},
                                "pass": {"a": True, "b": True, "table_wet_ratio": False}}))


class FoldSummaryTests(unittest.TestCase):
    def test_rows_and_means_over_available_folds(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "model"
            for k, r2 in ((0, 0.81), (1, 0.79)):
                write_test_metrics(run / f"fold{k}_test_metrics.json", r2)
                write_far(run / f"fold{k}_far_field_eval.json", 0.8)
            write_far(run / "fold2_far_field_eval.json", 0.6)          # test gauges not scored yet
            rows = fr.fold_rows(Path(d))
            means = fr.fold_means(rows)
        self.assertEqual([r["fold"] for r in rows], [0, 1, 2])
        self.assertNotIn("r2", rows[2])
        self.assertEqual(rows[0]["far_pass"], 2)
        self.assertAlmostEqual(rows[0]["r2_far"], 0.61)
        self.assertEqual(rows[0]["csi10"], 0.5)
        self.assertAlmostEqual(means["r2"][0], 0.80)
        self.assertEqual(means["r2"][1], 2)
        self.assertAlmostEqual(means["far_mean"][0], (0.8 + 0.8 + 0.6) / 3)
        self.assertEqual(means["far_mean"][1], 3)

    def test_nothing_finished(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(fr.fold_rows(Path(d)), [])
            self.assertEqual(fr.fold_means([]), {})


if __name__ == "__main__":
    unittest.main()
