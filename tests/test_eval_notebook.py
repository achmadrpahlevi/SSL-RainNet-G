"""Notebook 03: evaluation and paper figures of SSL-RainNet-G (IMERG x 0.5, Result/model)."""
import ast
import json
import re
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "03_evaluation.ipynb"


def _code_cells():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _definitions(src, names):
    """The top-level functions and assignments of `src` that define `names`, as source."""
    keep = [node for node in ast.parse(src).body
            if (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names)
            or (isinstance(node, ast.Assign) and any(getattr(t, "id", None) in names for t in node.targets))]
    return ast.unparse(ast.Module(body=keep, type_ignores=[]))


class EvalNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cells = _code_cells()
        cls.code = "\n".join(cls.cells)

    def test_cells_compile(self):
        for i, s in enumerate(self.cells):
            compile(s, f"cell{i}", "exec")

    def test_imerg_units(self):
        self.assertIn("cfg.GPM_SCALE = 0.5", self.code)
        self.assertIn("'norm_stats.json'", self.code)
        self.assertEqual(self.code.count("gpm_X = gpm_X * GPM_SCALE"), 3)     # every IMERG map
        self.assertLess(self.code.index("cfg.GPM_SCALE = 0.5"), self.code.index("load_months("))

    def test_model_checkpoints(self):
        self.assertIn("RESULT_DIR / 'model'", self.code)
        self.assertEqual(self.code.count("build_model_from_ckpt(cfg, stats,"), 3)
        self.assertNotIn("ModelConfig", self.code)

    def test_baselines(self):
        self.assertIn("RESULT_DIR / 'baselines' / tag", self.code)
        self.assertEqual(set(re.findall(r"'baselines\w*'", self.code)), {"'baselines'"})
        self.assertIn("'02a_moraux_cnn.ipynb'", self.code)
        self.assertIn("'02c_geofna.ipynb'", self.code)
        self.assertIn("'GPM_SCALE': GPM_SCALE", self.code)

    def test_outputs(self):
        self.assertIn("RESULT_DIR / 'figures'", self.code)

    def test_baseline_notebook_must_halve_imerg(self):
        # notebook 03 runs cells of the baseline notebooks it finds next to the code; a copy that
        # reads IMERG in stored units must stop the run, not feed the figures
        setup = next(c for c in self.cells if "def _find_existing_file" in c)
        baseline = next(c for c in self.cells if "BASELINE_SPECS = {" in c)
        src = (_definitions(setup, {"_find_existing_file", "_unique_paths"}) + "\n"
               + _definitions(baseline, {"BASELINE_SPECS", "StaleNotebookError", "_baseline_notebook_path",
                                         "_load_notebook_cells"}))
        with tempfile.TemporaryDirectory() as d:
            ns = {"json": json, "Path": Path, "_ROOT": Path(d)}
            exec(compile(src, "03_evaluation", "exec"), ns)
            (Path(d) / "notebooks").mkdir()

            def write(name, text):
                cells = [{"cell_type": "code", "source": [text]}]
                (Path(d) / "notebooks" / name).write_text(json.dumps({"cells": cells}), encoding="utf-8")

            write("02a_moraux_cnn.ipynb", "X_gpm = np.array(gpm['X'])\n")
            with self.assertRaises(ns["StaleNotebookError"]):
                ns["_load_notebook_cells"]("02a_moraux_cnn.ipynb")
            write("02a_moraux_cnn.ipynb", "GPM_SCALE = 0.5\n")
            self.assertEqual(len(ns["_load_notebook_cells"]("02a_moraux_cnn.ipynb")[1]), 1)
            write("02b_ssin.ipynb", "CKPT = 'ssin'\n")                     # gauges only: no IMERG
            ns["_load_notebook_cells"]("02b_ssin.ipynb")

    def test_baseline_notebooks_are_checked_before_any_figure(self):
        # the check runs whether or not the arrays exist, and the map figures do not swallow it
        baseline = next(c for c in self.cells if "BASELINE_SPECS = {" in c)
        check = "for _spec in BASELINE_SPECS.values():\n    if 'requires' in _spec:\n        _load_notebook_cells("
        self.assertIn(check, baseline)
        self.assertLess(baseline.index(check), baseline.index("for tag in ['moraux', 'ssin', 'geofna']:"))
        maps = [c for c in self.cells if "def _moraux_grid_field" in c]
        self.assertEqual(len(maps), 2)
        for c in maps:
            self.assertEqual(c.count("except StaleNotebookError:"), 2)

    def test_output_check_names_files_the_notebook_writes(self):
        check = next(c for c in self.cells if "Final output check" in c)
        for name in ("fig6_spatial_r_boxplot.png", "fig8_holdout_wettest_maps.png",
                     "fig9_spatial_improvement.png", "fig10_spatial_mae_improvement.png"):
            self.assertIn(f"'{name}'", check)
            self.assertIn(f"'{name}'", self.code.replace(check, ""))         # a cell writes it

    def test_output_check_accepts_small_tables(self):
        check = next(c for c in self.cells if "Final output check" in c)
        body = check.split("all_ok = True", 1)[1].split("print()", 1)[0]
        for fname, size in (("tab1_overall_metrics.csv", 580), ("fig3_taylor_diagram.png", 345000)):
            ns = {"expected": [fname], "all_ok": True, "FIG_DIR": None, "os": None,
                  "print": lambda *a: None}
            loop = body.replace("path = FIG_DIR / fname", "path = None").replace(
                "size = os.path.getsize(str(path)) if path.exists() else 0", f"size = {size}")
            exec("all_ok = True" + loop, ns)
            self.assertTrue(ns["all_ok"], fname)


if __name__ == "__main__":
    unittest.main()
