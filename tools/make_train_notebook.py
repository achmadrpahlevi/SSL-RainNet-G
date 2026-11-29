"""
make_train_notebook.py — writes notebooks/01_train_folds.ipynb (the five SSL-RainNet-G fold runs).
Usage: python tools/make_train_notebook.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_notebooks import (  # noqa: E402
    BOOTSTRAP_CELL_1, BOOTSTRAP_CELL_3, code_cell, md_cell, write_nb,
)

NOTEBOOK = "01_train_folds.ipynb"

INTRO = """\
# 01 -- Train SSL-RainNet-G, one fold per session

Open this notebook, **File -> Save a copy in Drive** for each extra session, set `FOLD` (0-4) in the
first cell of each copy, connect each to its own GPU runtime and **Run all**. Round 1: folds 0, 1, 2;
round 2: folds 3, 4. Every setting is `GColabConfig`'s default (up to 35 epochs: 5 frozen + 30,
patience 10).

Outputs in `Result/model/` (every file named by fold). The last section prints the 5-fold summary
for whatever has finished.
"""

FOLD = """\
FOLD = None   # set 0, 1, 2, 3 or 4 in each copy of this notebook
"""

CONFIG = """\
# --- Config + init (one fold) ---
import dataclasses
import torch
assert FOLD in (0, 1, 2, 3, 4), "set FOLD to 0-4 in the first cell"
if not getattr(GColabConfig(), "OUTPUT_STAGE", False):
    raise RuntimeError("Code/train_g.py defaults are not the model's settings: copy the repository scripts to Drive Code/")
cfg = GColabConfig()
# cfg.DRIVE_ROOT = '/content/drive/MyDrive/SSL-RainNet-G'
cfg, DEVICE = init(cfg)
for _p in (Path(cfg.NORM_STATS_PATH), far_lut_path(cfg, FOLD), Path(cfg.DRIVE_ROOT) / "Code" / "output_stage.py"):
    if not _p.exists():
        raise FileNotFoundError(f"{_p} is missing")
from far_field import load_lut
check_lut_scale(load_lut(far_lut_path(cfg, FOLD)), cfg)
R = Path(cfg.RESULT_DIR_PATH)
RUN = "model"
OUT = R / RUN
DONE = OUT / f"fold{FOLD}_done.json"
if not OUT.is_dir():
    raise FileNotFoundError(f"{OUT} is missing: create it once on Drive before starting the sessions "
                            "(a folder created by two sessions at once becomes two folders)")
print(f"[01] fold {FOLD} -> {OUT}")
"""

LOAD = """\
print("[01] loading shared data (IMERG x 0.5) ...")
gauge_idx, stats, dem, fold_assignment = load_shared_data(cfg)
month_data = load_months(tuple(sorted(set(cfg.TRAIN_MONTHS) | set(cfg.VAL_MONTHS))), cfg)
print(f"  months loaded: {sorted(month_data.keys())}")
"""

TRAIN = """\
if DONE.exists():
    print(f"[01] fold {FOLD}: finished earlier -- skipping (delete {DONE.name} to retrain)")
else:
    assert DEVICE.type == "cuda", "GPU required for training. Change runtime to GPU."
    t0 = time.time()
    summary = run_fold_training_g(cfg, FOLD, stats, month_data, gauge_idx, dem,
                                  fold_assignment, tag=RUN, out_dir=str(OUT))
    summary["runtime_s"] = time.time() - t0
    summary["settings"] = dataclasses.asdict(cfg)
    DONE.write_text(json.dumps(summary, indent=2, default=str))
    print(f"[01] fold {FOLD} done in {summary['runtime_s'] / 3600:.2f} h")
    gc.collect()
    torch.cuda.empty_cache()
"""

EVAL = """\
from eval_far_field import evaluate_far_field, print_summary
from eval_gauges import evaluate_test_fold
from fold_report import save_stage_maps
_holdout = sorted(set(range(1, 13)) - set(cfg.TRAIN_MONTHS))
_extra = [m for m in _holdout if m not in month_data]
if _extra:
    month_data.update(load_months(tuple(_extra), cfg))
if not DONE.exists():
    print("[01] training not finished -- run the training cell first")
else:
    CKPT = OUT / f"fold{FOLD}_best.ckpt"
    model = build_model_from_ckpt(cfg, stats, FOLD, CKPT, DEVICE)
    STAGE_VALUES = {n: float(t) for n, t in model.output_stage.values().items()}
    print("[01] learned stage values:", {n: round(v, 3) for n, v in STAGE_VALUES.items()})
    FF = OUT / f"fold{FOLD}_far_field_eval.json"
    if not FF.exists():
        res = evaluate_far_field(model, month_data, gauge_idx, dem, stats, FOLD, fold_assignment,
                                 cfg, load_lut(far_lut_path(cfg, FOLD)), DEVICE)
        res["ckpt"], res["stage_values"] = str(CKPT), STAGE_VALUES
        FF.write_text(json.dumps(res, indent=2))
        print_summary(res)
    for p in save_stage_maps(model, month_data, gauge_idx, dem, stats, FOLD, fold_assignment, cfg, DEVICE,
                             OUT / f"maps_fold{FOLD}"):
        print("  map:", p.name)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    TM = OUT / f"fold{FOLD}_test_metrics.json"
    if not TM.exists():
        evaluate_test_fold(CKPT, TM, FOLD, cfg, stats, month_data, gauge_idx, dem, fold_assignment, DEVICE)
"""

SUMMARY = """\
from fold_report import fold_rows, fold_means
rows = fold_rows(R)
COLS = [("r2", "R2"), ("rmse", "RMSE"), ("r2_far", ">15km R2"), ("csi5", "CSI5"), ("csi10", "CSI10"),
        ("far_mean", "far mean"), ("far_wet", "far wet"), ("far_pass", "checks")]
def _cell(v):
    return f"{v:>10d}" if isinstance(v, int) else f"{v:>10.4f}"
print(f"{'fold':<6}" + "".join(f"{h:>10}" for _, h in COLS))
for r in rows:
    print(f"{r['fold']:<6}" + "".join(_cell(r[k]) if k in r else f"{'-':>10}" for k, _ in COLS))
means = fold_means(rows)
print(f"{'mean':<6}" + "".join(f"{means[k][0]:>10.4f}" if k in means else f"{'-':>10}" for k, _ in COLS))
print(f"{'folds':<6}" + "".join(f"{means[k][1]:>10d}" if k in means else f"{'-':>10}" for k, _ in COLS))
print()
print("Test gauges (R2, RMSE, R2 beyond 15 km, CSI at 5 and 10 mm/h) and far-field ratios, Result/model.")
"""


def build_01() -> list:
    return [
        md_cell(INTRO),
        code_cell(FOLD),
        BOOTSTRAP_CELL_1,
        code_cell(CONFIG),
        BOOTSTRAP_CELL_3,
        md_cell("## Section 1 -- Load data (IMERG x 0.5)"),
        code_cell(LOAD),
        md_cell("## Section 2 -- Train this fold (up to 35 epochs, resumable)"),
        code_cell(TRAIN),
        md_cell("## Section 3 -- Evaluate (far field, maps, test gauges)"),
        code_cell(EVAL),
        md_cell("## Section 4 -- 5-fold summary (finished folds)"),
        code_cell(SUMMARY),
    ]


def main() -> None:
    write_nb(Path(__file__).resolve().parent.parent / "notebooks" / NOTEBOOK, build_01())


if __name__ == "__main__":
    main()
