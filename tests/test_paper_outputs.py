"""Paper outputs: Tables 1, 4 and 5, Figures 4-7 and 9 and the hyperparameter table."""
import csv
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import make_heavy_rain_table as mhr  # noqa: E402
import make_table5  # noqa: E402
import paper_figures  # noqa: E402


def write_arrays(folder: Path, n_stations=6, n_hours=40, seed=0):
    """Synthetic held-out prediction arrays for every method and fold."""
    rng = np.random.default_rng(seed)
    for fold in range(mhr.N_FOLDS):
        sids = np.repeat(np.arange(n_stations) + 100 * fold, n_hours)
        hours = np.tile(np.arange(n_hours) + 480_000, n_stations)
        y = rng.gamma(0.3, 3.0, sids.size)
        for _, tag in mhr.METHODS:
            np.savez(folder / f"{tag}_fold{fold}.npz", preds_mm=y + rng.normal(0, 0.5, y.size),
                     targets_mm=y, station_ids=sids, timestamps=hours)


class ArrayOptionTests(unittest.TestCase):
    """The scripts read another arrays folder and write elsewhere when asked."""

    def setUp(self):
        self.saved = (mhr.ARRAYS, make_table5.OUT_TEX, paper_figures.FIG)

    def tearDown(self):
        mhr.ARRAYS, make_table5.OUT_TEX, paper_figures.FIG = self.saved

    def test_table5_reads_arrays_and_writes_to_out(self):
        with tempfile.TemporaryDirectory() as d:
            arrays, out = Path(d) / "arrays_under_test", Path(d) / "out"
            arrays.mkdir()
            write_arrays(arrays)
            make_table5.main(["--arrays", str(arrays), "--out", str(out), "--format", "csv"])
            det = list(csv.DictReader(io.open(out / "table5_heavy_rain_detection.csv", encoding="utf-8")))
            tail = list(csv.DictReader(io.open(out / "table5_heavy_rain_tail.csv", encoding="utf-8")))
            self.assertFalse((out / "table5_heavy_rain.tex").exists())
        self.assertEqual([r["method"] for r in det], make_table5.ROWS)
        self.assertIn("csi_10mm", det[0])
        self.assertIn("n_10mm", det[0])
        self.assertEqual(tail[0]["series"], "Observed")
        self.assertEqual(len(tail), 1 + len(make_table5.ROWS))

    def test_table5_tex_stays_the_default(self):
        self.assertEqual(make_table5.parse_args([]).format, "tex")

    def test_defaults_are_the_model_arrays_and_the_paper_folders(self):
        self.assertTrue(mhr.ARRAYS.endswith("Result/figures/arrays"))
        self.assertTrue(make_table5.OUT_TEX.endswith(os.path.join("Result", "paper", "table5_heavy_rain.tex")))
        self.assertTrue(paper_figures.FIG.endswith(os.path.join("Result", "paper")))
        import make_table4
        self.assertTrue(make_table4.OUT_TEX.endswith(os.path.join("Result", "paper",
                                                                  "table4_overall_performance.tex")))

    def test_taylor_reads_arrays_and_writes_to_out(self):
        import plot_fig_taylor
        saved = plot_fig_taylor.OUT
        try:
            with tempfile.TemporaryDirectory() as d:
                arrays, out = Path(d) / "arrays", Path(d) / "out"
                arrays.mkdir()
                write_arrays(arrays)
                plot_fig_taylor.main(["--arrays", str(arrays), "--out", str(out)])
                self.assertTrue((out / "fig04_taylor_diagram.png").exists())
                self.assertTrue((out / "fig04_taylor_diagram.pdf").exists())
        finally:
            plot_fig_taylor.OUT = saved
        self.assertTrue(plot_fig_taylor.OUT.endswith(os.path.join("Result", "paper", "fig04_taylor_diagram")))

    def test_paper_figures_parse_options(self):
        wanted, arrays, out = paper_figures.parse_args(["5", "6", "--arrays", "A", "--out", "B"])
        self.assertEqual(wanted, {"5", "6"})
        self.assertEqual((arrays, out), ("A", "B"))
        wanted, arrays, out = paper_figures.parse_args([])
        self.assertEqual(wanted, {"5", "6", "7"})
        with self.assertRaises(SystemExit):                 # no such figure here
            paper_figures.parse_args(["9"])
        self.assertEqual((arrays, out), (None, None))


CHECKS = ("margins_core", "wet_far_near", "bin13_far_near", "table_mean_ratio", "table_wet_ratio",
          "min_expert_mm")


def write_far_field(folder: Path, fold: int, wet_ratio=1.1, imerg_mc=1.04):
    values = dict(zip(CHECKS, (0.94, 0.95, 0.85, 0.63, wet_ratio, 0.0)))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"fold{fold}_far_field_eval.json").write_text(json.dumps({
        "values": values,
        "pass": {k: k != "table_mean_ratio" and not (k == "table_wet_ratio" and wet_ratio > 1.3)
                 for k in CHECKS},
        "reference": {"far_mean_mm": 0.107, "near_mean_mm": 0.154, "far_wet_share": 0.107,
                      "table_far_mean_mm": 0.170, "table_far_wet_share": 0.095,
                      "imerg_margins_core": imerg_mc, "hours": 480}}))


class PaperTablesTests(unittest.TestCase):
    def test_hparam_rows_come_from_the_config(self):
        import make_paper_tables as mpt
        from output_stage import STAGE_PARAMS
        cfg = mpt.GColabConfig()
        text = "\n".join(" | ".join(r) for r in mpt.hparam_rows(cfg, learned=None))
        for needle in ("AdamW", "5e-05", "1e-05", "| 8", "0.99", "0.6", "0.15", "excess", "0.3",
                       "42", "35", "patience 10", "x 0.5", "random"):
            self.assertIn(needle, text)
        for name, (lo, hi, start) in STAGE_PARAMS.items():
            self.assertIn(f"{lo:g}-{hi:g} (start {start:g})", text, name)

    def test_hparam_rows_list_the_loss_terms(self):
        # training uses reconstruction, anchoring and smoothness
        import make_paper_tables as mpt
        settings = [s for g, s, _ in mpt.hparam_rows(mpt.GColabConfig(), learned=None) if g == "Loss"]
        self.assertEqual(settings, ["Masked-gauge reconstruction", "Gauge anchor", "Smoothness"])

    def test_learned_stage_values_mean_and_sd(self):
        import make_paper_tables as mpt
        with tempfile.TemporaryDirectory() as d:
            for k, s in enumerate((8.0, 10.0, 12.0, 8.0, 12.0)):
                write_far_field(Path(d), k)
                p = Path(d) / f"fold{k}_far_field_eval.json"
                res = json.loads(p.read_text())
                res["stage_values"] = {"sigma_c": s, "alpha": 0.8}
                p.write_text(json.dumps(res))
            learned = mpt.learned_stage_values(Path(d))
        self.assertAlmostEqual(learned["sigma_c"][0], 10.0)
        self.assertAlmostEqual(learned["sigma_c"][1], np.std([8.0, 10.0, 12.0, 8.0, 12.0], ddof=1))

    def test_this_work_row_from_table4(self):
        import make_paper_tables as mpt
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "tab1.csv"
            p.write_text("Method,R²,CC,RMSE (mm/hr),MAE (mm/hr)\n"
                         "SSL-RainNet-G,0.7690 ± 0.0340,0.8799 ± 0.0194,0.5673 ± 0.0604,0.1071 ± 0.0111\n"
                         "IDW,0.7376 ± 0.0310,0.8613 ± 0.0180,0.6053 ± 0.0597,0.1249 ± 0.0070\n",
                         encoding="utf-8")
            row = mpt.this_work_row(p)
        self.assertEqual(row["Study"], "This work")
        self.assertEqual(row["Model"], "SSL-RainNet-G")
        self.assertEqual(row["Reported Performance"],
                         "K = 5 fold mean: R2 0.7690; CC 0.8799; RMSE 0.5673; MAE 0.1071 mm/h")

    def test_paper_tables_are_csv_only(self):
        import make_paper_tables as mpt
        with tempfile.TemporaryDirectory() as d:
            runs = Path(d) / "model"
            for k in range(5):
                write_far_field(runs, k)
                p = runs / f"fold{k}_far_field_eval.json"
                res = json.loads(p.read_text())
                res["stage_values"] = {"sigma_c": 8.0 + k}
                p.write_text(json.dumps(res))
            tab4 = Path(d) / "tab1.csv"
            tab4.write_text("Method,R²,CC,RMSE (mm/hr),MAE (mm/hr)\n"
                            "SSL-RainNet-G,0.7690 ± 0.0340,0.8799 ± 0.0194,0.5673 ± 0.0604,0.1071 ± 0.0111\n",
                            encoding="utf-8")
            out = Path(d) / "out"
            mpt.main(["--out", str(out), "--model-results", str(runs), "--table4", str(tab4)])
            names = sorted(f.name for f in out.iterdir())
        self.assertEqual(names, ["table1_this_work_row.csv", "table_hyperparameters.csv"])


BINS = ("0-5", "5-10", "10-15", "15-inf")


def write_variant(root: Path, tag: str, r2: float, far_wet=1.1):
    d = root / tag
    d.mkdir(parents=True)
    (d / "val_metrics.json").write_text(json.dumps({
        "mode": "val",
        "8F_bilinear": {"model": {"r2": r2, "rmse_mm": 0.36, "mae_mm": 0.1, "cc": 0.92},
                        "idw": {"r2": 0.8164}},
        "8C_distance_bins": [{"bin_km": b, "n": 100, "r2_model": r2 - 0.05 * i, "r2_idw": 0.8 - 0.06 * i}
                             for i, b in enumerate(BINS)],
        "8G_heavy_rain": {"categorical": [{"thr_mm": t, "model": {"csi": c}}
                                          for t, c in ((1.0, 0.66), (5.0, 0.64), (10.0, 0.27))]}}))
    values = dict(zip(CHECKS, (0.93, 0.93, 0.84, 0.62, far_wet, 0.0)))
    (d / "far_field_eval.json").write_text(json.dumps({
        "values": values,
        "pass": {k: not (k == "table_mean_ratio" or (k == "table_wet_ratio" and far_wet > 1.3))
                 for k in CHECKS}}))


class AggregateAblationTests(unittest.TestCase):
    def _root(self, d):
        root = Path(d)
        write_variant(root, "REF", 0.8463)
        write_variant(root, "R_seed43", 0.8430)
        write_variant(root, "B5_no_guard", 0.8463)
        write_variant(root, "B1_no_stage", 0.8294, far_wet=1.65)
        write_variant(root, "A3_equal_gate", 0.8419, far_wet=1.91)
        return root

    def test_components_exclude_reference_noise_and_idle_guard(self):
        import aggregate_ablation as agg
        with tempfile.TemporaryDirectory() as d:
            comps, noise = agg.components(self._root(d))
        self.assertEqual([c["tag"] for c in comps], ["A3_equal_gate", "B1_no_stage"])
        self.assertAlmostEqual(noise, 0.0033, places=6)
        b1 = comps[1]
        self.assertAlmostEqual(b1["delta_r2"], 0.0169, places=6)
        self.assertAlmostEqual(b1["x_noise"], 0.0169 / 0.0033, places=4)
        self.assertEqual(b1["label"], "Output stage")
        self.assertEqual(len(b1["bins"]), 4)

    def test_outputs_written(self):
        import aggregate_ablation as agg
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out"
            agg.main(["--root", str(self._root(d)), "--out", str(out)])
            names = sorted(f.name for f in out.iterdir())
            gauge = list(csv.DictReader(io.open(out / "table_ablation.csv", encoding="utf-8")))
            far = list(csv.DictReader(io.open(out / "table_ablation_far_field.csv", encoding="utf-8")))
        self.assertEqual(names, ["fig09_ablation.pdf", "fig09_ablation.png", "table_ablation.csv",
                                 "table_ablation_far_field.csv"])
        self.assertEqual([r["variant"] for r in gauge],
                         ["REF", "B1_no_stage", "A3_equal_gate", "R_seed43", "IDW"])
        seed = gauge[3]
        self.assertAlmostEqual(float(seed["delta_r2"]), 0.0033, places=4)   # the noise band itself
        self.assertEqual(gauge[1]["component_removed"], "Output stage")
        self.assertEqual([r["variant"] for r in far], ["REF", "B1_no_stage", "A3_equal_gate"])
        text = "".join(r["component_removed"] for r in gauge + far).lower()
        for word in ("old", "previous", "earlier"):
            self.assertNotIn(word, text)

    def test_missing_reference_refused(self):
        import aggregate_ablation as agg
        with tempfile.TemporaryDirectory() as d:
            write_variant(Path(d), "B1_no_stage", 0.83)
            with self.assertRaises(ValueError):
                agg.components(Path(d))


if __name__ == "__main__":
    unittest.main()
