"""Baseline notebooks 02a/02b/02c and the cells of them that notebook 03 reuses."""
import ast
import json
import re
import unittest
from pathlib import Path

COLAB = Path(__file__).resolve().parent.parent / "notebooks"


def _cells(name):
    return json.loads((COLAB / name).read_text(encoding="utf-8"))["cells"]


def _code(name):
    return ["".join(c["source"]) for c in _cells(name) if c["cell_type"] == "code"]


def _baseline_specs():
    """BASELINE_SPECS as written in notebook 03."""
    for src in _code("03_evaluation.ipynb"):
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "BASELINE_SPECS":
                return ast.literal_eval(node.value)
    raise AssertionError("notebook 03 defines no BASELINE_SPECS")


class BaselineNotebookTests(unittest.TestCase):
    def test_cells_compile(self):
        for name in ("02a_moraux_cnn.ipynb", "02b_ssin.ipynb", "02c_geofna.ipynb"):
            for i, s in enumerate(_code(name)):
                compile(s, f"{name}:cell{i}", "exec")

    def test_imerg_inputs_are_halved(self):
        for name, tag in (("02a_moraux_cnn.ipynb", "moraux"), ("02c_geofna.ipynb", "geofna")):
            code = "\n".join(_code(name))
            self.assertIn("GPM_SCALE = 0.5", code)
            self.assertEqual(code.count("[..., 0] *= GPM_SCALE"), 1, name)
            self.assertIn(f"/Result/baselines/{tag}'", code)

    def test_statistics_file(self):
        for name in ("02a_moraux_cnn.ipynb", "02b_ssin.ipynb", "02c_geofna.ipynb"):
            code = "\n".join(_code(name))
            self.assertEqual(set(re.findall(r"checkpoints/norm_stats\w*\.json", code)),
                             {"checkpoints/norm_stats.json"}, name)

    def test_notebook_03_reuses_cells_that_exist(self):
        specs = _baseline_specs()
        self.assertEqual(sorted(s["notebook"] for s in specs.values()),
                         ["02a_moraux_cnn.ipynb", "02b_ssin.ipynb", "02c_geofna.ipynb"])
        for tag, spec in specs.items():
            cells = _cells(spec["notebook"])
            for idx in spec["setup_cells"]:
                self.assertEqual(cells[idx]["cell_type"], "code", (tag, idx))
            for idx, marker in spec.get("strip_before", {}).items():
                self.assertIn(marker, "".join(cells[idx]["source"]), (tag, idx))
            if "requires" in spec:
                self.assertIn(spec["requires"], "\n".join(_code(spec["notebook"])), tag)


if __name__ == "__main__":
    unittest.main()
