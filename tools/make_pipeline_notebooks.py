"""
make_pipeline_notebooks.py — writes notebooks/00_setup.ipynb (get the code, install, test, lay out
Google Drive) and notebooks/05_tables_and_figures.ipynb (the paper's tables and figures).
Usage: python tools/make_pipeline_notebooks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_notebooks import code_cell, md_cell, write_nb  # noqa: E402

SETUP_NOTEBOOK = "00_setup.ipynb"
TABLES_NOTEBOOK = "05_tables_and_figures.ipynb"

# The same settings open both notebooks.
SETTINGS = """\
# --- Settings: edit these ---
REPO_URL   = 'https://github.com/achmadrpahlevi/SSL-RainNet-G.git'   # this code's repository
REPO_REF   = 'v1.0.0'                                           # release tag (or 'main')
DRIVE_ROOT = '/content/drive/MyDrive/SSL-RainNet-G'             # project folder on Drive (DRIVE_ROOT in train_g.py)
CLONE_DIR  = '/content/ssl-rainnet-g'                           # where this session keeps the code
"""

GET_CODE = """\
# --- Mount Drive and get the code ---
from google.colab import drive
drive.mount('/content/drive')

import os, subprocess, sys
from pathlib import Path

if not Path(CLONE_DIR, '.git').is_dir():
    subprocess.run(['git', 'clone', '--depth', '1', '--branch', REPO_REF, REPO_URL, CLONE_DIR], check=True)
print('code:', subprocess.run(['git', '-C', CLONE_DIR, 'log', '-1', '--format=%h %ad %s', '--date=short'],
                              capture_output=True, text=True).stdout.strip())
ROOT = Path(DRIVE_ROOT)
"""

# Colab already has PyTorch, NumPy, pandas, SciPy, scikit-learn and matplotlib; installing
# requirements.txt would replace its PyTorch, so only the missing packages are added.
INSTALL = """\
# --- Packages missing from Colab (its own PyTorch is kept) ---
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pykrige==1.7.3', 'cartopy', 'contextily'], check=True)
from importlib.metadata import version
import torch
print('Python', sys.version.split()[0], '| PyTorch', torch.__version__, '| PyKrige', version('pykrige'),
      '| GPU', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')
print('The paper used Python 3.13, PyTorch 2.11 and PyKrige 1.7.3.')
"""

TESTS = """\
# --- Unit tests (about 1 minute; no data needed) ---
r = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider'],
                   cwd=CLONE_DIR, capture_output=True, text=True)
print(r.stdout[-3000:])
if r.returncode:
    print(r.stderr[-3000:])
    raise RuntimeError('the unit tests failed: see the output above')
"""

COPY_CODE = """\
# --- Copy the code to Drive: notebooks 01-04 import it from DRIVE_ROOT/Code ---
import filecmp, shutil
OVERWRITE_CODE = False   # True replaces Code/ files that differ from this release

code_dir = ROOT / 'Code'
sources = sorted(Path(CLONE_DIR, 'scripts').glob('*.py')) + sorted(Path(CLONE_DIR, 'notebooks').glob('*.ipynb'))
changed = [p.name for p in sources if (code_dir / p.name).exists() and not filecmp.cmp(p, code_dir / p.name, shallow=False)]
if changed and not OVERWRITE_CODE:
    raise RuntimeError(f'{code_dir} holds {len(changed)} files that differ from this release '
                       f'(for example {changed[:3]}): set OVERWRITE_CODE = True to replace them, '
                       'or choose another DRIVE_ROOT')
code_dir.mkdir(parents=True, exist_ok=True)
for p in sources:
    shutil.copy2(p, code_dir / p.name)
print(f'{len(sources)} files in {code_dir}')
"""

COPY_DATA = """\
# --- Copy the small files of this release to Drive (an existing file is never replaced) ---
import shutil
src, dst = Path(CLONE_DIR, 'data', 'processed'), ROOT / 'processed'
dst.mkdir(parents=True, exist_ok=True)
for p in sorted(src.iterdir()):
    if p.is_file():
        target = dst / p.name
        if target.exists():
            print('  kept   ', target)
        else:
            shutil.copy2(p, target)
            print('  copied ', target)
"""

CHECK_LAYOUT = r"""# --- What is still missing on Drive ---
inputs = ([ROOT / 'Dataset' / f'{kind}_2025_{m:02d}_auckland.npz' for kind in ('Himawari', 'GPM') for m in range(1, 13)]
          + [ROOT / 'Dataset' / 'DEM_NZ_2km.npz']
          + [ROOT / 'processed' / n for n in ('gauges_long.parquet', 'gauge_cell_map.csv', 'grid_coords.npz',
                                               'dem_auckland.npz', 'station_folds.json')])
summaries = [ROOT / 'checkpoints' / 'norm_stats.json'] + [ROOT / 'checkpoints' / f'far_field_lut_fold{k}.json'
                                                          for k in range(5)]
missing_inputs = [str(p.relative_to(ROOT)) for p in inputs if not p.exists()]
missing_summaries = [str(p.relative_to(ROOT)) for p in summaries if not p.exists()]
if missing_inputs:
    print('Input files missing on Drive (see the README, sections Data and Preprocessing):\n  '
          + '\n  '.join(missing_inputs))
elif missing_summaries:
    print('Inputs complete. The next cell builds:\n  ' + '\n  '.join(missing_summaries))
else:
    print('Drive layout complete: continue with notebook 01.')
"""

# Preprocessing step 5 of the README: built from the training months, never shipped.
SUMMARIES = """\
# --- Normalisation statistics and far-field tables (about 10-30 minutes, CPU is enough) ---
# Built from the training months of the inputs above; an existing file is kept unless REBUILD = True.
REBUILD = False

if [p for p in inputs if not p.exists()]:
    print('Copy the input files listed above to Drive first, then run this cell again.')
else:
    sys.path.insert(0, str(ROOT / 'Code'))
    import train_g
    cfg = train_g.GColabConfig()
    cfg.DRIVE_ROOT = str(ROOT)
    cfg, _ = train_g.init(cfg)
    if REBUILD or not Path(cfg.NORM_STATS_PATH).exists():
        train_g.compute_norm_stats_authoritative(cfg)
    for k in range(5):
        if REBUILD or not (ROOT / 'checkpoints' / f'far_field_lut_fold{k}.json').exists():
            subprocess.run([sys.executable, str(ROOT / 'Code' / 'build_far_field_lut.py'),
                            '--fold', str(k), '--drive-root', str(ROOT)], check=True)
    print('Drive layout complete: continue with notebook 01.')
"""

SETUP_INTRO = """\
# 00 — Setup: code, packages, tests and the Drive layout

Run this notebook first, in Google Colab. It:

1. mounts Google Drive and clones this repository (`REPO_URL` at `REPO_REF`);
2. installs the packages Colab lacks;
3. runs the unit tests;
4. copies the code to `DRIVE_ROOT/Code`, which notebooks 01–04 import;
5. copies the release's small files (grid, stations, folds, split) to `DRIVE_ROOT/processed`, never
   replacing a file that is already there;
6. lists the input files that are still missing;
7. once the inputs are there, builds the normalisation statistics and the far-field tables in
   `DRIVE_ROOT/checkpoints`.

The input data are not part of the release: download them as the README describes, then prepare them
with notebooks 00a and 00b and the preprocessing scripts. The statistics and tables of step 7 are
computed from the gauge records, so they are not shipped either.

Afterwards run notebooks 01 (training), 02a–02c (baselines), 03 (evaluation), 04 (ablation) and 05
(tables and figures).
"""

TABLES_INTRO = """\
# 05 — Tables and figures of the paper

Run after notebooks 01–04. It reads the results on Drive:

- `Result/model/` from notebook 01;
- `Result/figures/` and `Result/figures/arrays/` from notebook 03;
- `Result/ablation/` from notebook 04.

It writes the paper's figures and tables to `Result/paper/`. Figure 8 and Table 4 are written by
notebook 03 itself and are shown here.

The scripts run from the cloned code, with its `Result` folder linked to `DRIVE_ROOT/Result`.
"""

LINK_RESULTS = """\
# --- Link the results on Drive and define the helpers ---
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pykrige==1.7.3', 'cartopy', 'contextily'], check=True)
import pandas as pd
from IPython.display import Image, display

RESULT = ROOT / 'Result'
if not RESULT.is_dir():
    raise FileNotFoundError(f'{RESULT} is missing: run notebooks 01-04 first')
link = Path(CLONE_DIR) / 'Result'
if not link.is_symlink() and not link.exists():
    link.symlink_to(RESULT, target_is_directory=True)
os.environ['SSL_RAINNET_ARRAYS'] = str(RESULT / 'figures' / 'arrays')
PAPER = RESULT / 'paper'
PAPER.mkdir(parents=True, exist_ok=True)


def run(script, *args):
    '''Run scripts/<script> from the cloned code and print its output.'''
    r = subprocess.run([sys.executable, f'scripts/{script}', *args], cwd=CLONE_DIR, capture_output=True, text=True)
    print(r.stdout[-4000:])
    if r.returncode:
        print(r.stderr[-4000:])
        raise RuntimeError(f'{script} failed: see the output above')


def show(path, width=900):
    display(Image(filename=str(path), width=width))


def table(path):
    display(pd.read_csv(path))
"""

FIG2 = """\
run('make_methodology_figures.py')
show(PAPER / 'fig02_study_area_gauge_network.png', width=600)
"""

FIG4 = """\
run('plot_fig_taylor.py')
show(PAPER / 'fig04_taylor_diagram.png', width=600)
"""

FIG5_7 = """\
run('paper_figures.py', '5', '6', '7')
for name in ('fig05_violin_plots.png', 'fig06_distance_bin_all_methods.png', 'fig07_spatial_improvement.png'):
    show(PAPER / name)
"""

FIG8 = """\
fig8 = RESULT / 'figures' / 'fig8_holdout_wettest_maps.png'
if fig8.exists():
    show(fig8)
else:
    print(f'{fig8} is missing: run notebook 03')
"""

TABLE4 = """\
table(RESULT / 'figures' / 'tab1_overall_metrics.csv')   # Table 4, written by notebook 03
run('review_response_numbers.py')                        # section 1: Table 4 p-values; section 3: Table 5 (c)
"""

TABLE5 = """\
run('make_table5.py', '--format', 'csv')
run('make_table5.py')                                    # the LaTeX version, table5_heavy_rain.tex
table(PAPER / 'table5_heavy_rain_detection.csv')
table(PAPER / 'table5_heavy_rain_tail.csv')
"""

FIG9 = """\
run('aggregate_ablation.py')
show(PAPER / 'fig09_ablation.png')
table(PAPER / 'table_ablation.csv')
"""

PARAM_TABLES = """\
run('make_paper_tables.py')
table(PAPER / 'table_hyperparameters.csv')
table(PAPER / 'table1_this_work_row.csv')
"""

LIST_OUTPUTS = """\
for p in sorted(PAPER.iterdir()):
    print(f'{p.stat().st_size / 1024:8.1f} KB  {p.name}')
"""


def build_00() -> list:
    return [
        md_cell(SETUP_INTRO),
        code_cell(SETTINGS),
        code_cell(GET_CODE),
        code_cell(INSTALL),
        code_cell(TESTS),
        code_cell(COPY_CODE),
        code_cell(COPY_DATA),
        code_cell(CHECK_LAYOUT),
        code_cell(SUMMARIES),
    ]


def build_05() -> list:
    return [
        md_cell(TABLES_INTRO),
        code_cell(SETTINGS),
        code_cell(GET_CODE),
        code_cell(LINK_RESULTS),
        md_cell("## Figure 2 — study area and gauges"),
        code_cell(FIG2),
        md_cell("## Figure 4 — Taylor diagram"),
        code_cell(FIG4),
        md_cell("## Figures 5–7 — violin plots, skill by distance, spatial improvement"),
        code_cell(FIG5_7),
        md_cell("## Figure 8 — wettest held-out hour (from notebook 03)"),
        code_cell(FIG8),
        md_cell("## Table 4 — overall performance (from notebook 03), with the paired tests"),
        code_cell(TABLE4),
        md_cell("## Table 5 — heavy-rain detection and tail, panels (a) and (b)"),
        code_cell(TABLE5),
        md_cell("## Figure 9 and the ablation table"),
        code_cell(FIG9),
        md_cell("## Hyperparameter table and Table 1 \"This work\" row"),
        code_cell(PARAM_TABLES),
        md_cell("## Files written to Result/paper"),
        code_cell(LIST_OUTPUTS),
    ]


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "notebooks"
    write_nb(out / SETUP_NOTEBOOK, build_00())
    write_nb(out / TABLES_NOTEBOOK, build_05())


if __name__ == "__main__":
    main()
