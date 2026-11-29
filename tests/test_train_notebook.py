"""Notebook 01 generator: the five fold runs of SSL-RainNet-G."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import make_train_notebook as mnb  # noqa: E402
from make_notebooks import write_nb  # noqa: E402


class TrainNotebookTests(unittest.TestCase):
    def test_cells(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "01.ipynb"
            write_nb(path, mnb.build_01())
            nb = json.loads(path.read_text(encoding="utf-8"))
        cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        for i, src in enumerate(cells):
            compile(src, f"cell{i}", "exec")
        self.assertTrue(cells[0].lstrip().startswith("FOLD = None"), cells[0][:60])
        code = "\n".join(cells)
        for text in ('"model"', 'f"fold{FOLD}_far_field_eval.json"', 'f"fold{FOLD}_test_metrics.json"',
                     'f"maps_fold{FOLD}"', "fold_rows(", "fold_means("):
            self.assertIn(text, code)
        self.assertNotIn('"far_field_eval.json"', code)             # every file is named by fold
        self.assertLess(code.index("FileNotFoundError"), code.index("load_months("))

    def test_trains_with_the_defaults(self):
        # the model's settings are GColabConfig's defaults: the notebook sets none of its own and
        # refuses a train_g.py whose defaults are not the model's
        self.assertNotIn("setattr(", mnb.CONFIG + mnb.TRAIN)
        self.assertIn("run_fold_training_g(cfg,", mnb.TRAIN)
        self.assertIn('summary["settings"] = dataclasses.asdict(cfg)', mnb.TRAIN)
        self.assertIn('getattr(GColabConfig(), "OUTPUT_STAGE", False)', mnb.CONFIG)

    def test_output_folder_must_exist_before_sessions_start(self):
        # two Colab sessions creating a missing Drive folder at once get two folders of one name
        self.assertIn("if not OUT.is_dir():", mnb.CONFIG)


if __name__ == "__main__":
    unittest.main()
