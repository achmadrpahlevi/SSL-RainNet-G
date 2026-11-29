"""Notebooks 00 (setup) and 05 (tables and figures) and their generator."""
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import make_pipeline_notebooks as mpn  # noqa: E402
from make_notebooks import write_nb  # noqa: E402


def _code(cells):
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


class PipelineNotebookTests(unittest.TestCase):
    def test_notebooks_are_the_generator_output(self):
        for name, build in ((mpn.SETUP_NOTEBOOK, mpn.build_00), (mpn.TABLES_NOTEBOOK, mpn.build_05)):
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / name
                write_nb(path, build())
                self.assertEqual(path.read_text(encoding="utf-8"),
                                 (ROOT / "notebooks" / name).read_text(encoding="utf-8"), name)

    def test_cells_compile(self):
        for build in (mpn.build_00, mpn.build_05):
            for i, src in enumerate(_code(build())):
                compile(src, f"{build.__name__} cell {i}", "exec")

    def test_both_start_with_the_same_settings(self):
        self.assertEqual(_code(mpn.build_00())[0], _code(mpn.build_05())[0])
        self.assertEqual(_code(mpn.build_00())[1], _code(mpn.build_05())[1])

    def test_scripts_named_by_notebook_05_exist(self):
        names = re.findall(r"run\('([A-Za-z0-9_]+\.py)'", "\n".join(_code(mpn.build_05())))
        self.assertGreaterEqual(len(names), 6)
        for n in names:
            self.assertTrue((ROOT / "scripts" / n).is_file(), n)

    def test_setup_keeps_existing_drive_files(self):
        code = "\n".join(_code(mpn.build_00()))
        self.assertIn("OVERWRITE_CODE = False", code)
        self.assertIn("if changed and not OVERWRITE_CODE:", code)
        self.assertIn("if target.exists():", code)          # processed/ files never replaced
        self.assertIn("REBUILD = False", code)              # nor the summary files of checkpoints/

    def test_setup_builds_the_summary_files_the_release_leaves_out(self):
        # normalisation statistics and far-field tables are computed from the gauge records
        self.assertFalse((ROOT / "checkpoints").exists())
        code = "\n".join(_code(mpn.build_00()))
        self.assertIn("train_g.compute_norm_stats_authoritative(cfg)", code)
        self.assertIn("build_far_field_lut.py", code)
        self.assertLess(code.index("missing_inputs"), code.index("compute_norm_stats_authoritative"))

    def test_setup_keeps_colab_pytorch(self):
        code = "\n".join(_code(mpn.build_00()))
        self.assertNotIn("requirements.txt", code)
        self.assertIn("'pykrige==1.7.3'", code)

    def test_layout_check_names_the_files_the_code_reads(self):
        code = "\n".join(_code(mpn.build_00()))
        for text in ("_auckland.npz", "dem_auckland.npz", "gauges_long.parquet", "norm_stats.json",
                     "far_field_lut_fold"):
            self.assertIn(text, code)


if __name__ == "__main__":
    unittest.main()
