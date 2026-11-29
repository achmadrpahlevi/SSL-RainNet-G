"""
make_ablation_notebook.py — writes notebooks/04_ablation.ipynb (the SSL-RainNet-G ablation, fold 0).
Usage: python tools/make_ablation_notebook.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_notebooks import (  # noqa: E402
    BOOTSTRAP_CELL_1, BOOTSTRAP_CELL_3, code_cell, md_cell, write_nb,
)

NOTEBOOK = "04_ablation.ipynb"

INTRO = """\
# 04 -- Ablation of SSL-RainNet-G (fold 0, validation days only)

One variant per Colab session: **File -> Save a copy in Drive** for each extra session, set `VARIANT`
in the first cell of each copy, connect each to its own GPU runtime (check for an L4) and **Run all**.

Before the first session: create `Result/ablation/` on Drive once.

| Round | Session 1 | Session 2 | Session 3 |
|---|---|---|---|
| 1 | B1_no_stage | A3_equal_gate | A1_no_sat |
| 2 | B2_plain_tv | B4_floor_neg2 | A2_no_gpm |
| 3 | B3_no_smooth | A4_no_dropout | R_seed43 |
| 4 | REF | | |
| after REF | B5_no_guard | | |

`REF` trains the model's settings under this notebook's protocol (the fold-0 run in
`Result/model/` picked its checkpoint on months 1 and 7 only; every run here picks it on all
four holdout months). `B5_no_guard` only scores REF's `fold0_best_unguarded.ckpt` (no training, a
few minutes), so it needs REF finished. Every other variant is REF with one change, the same budget
(5 frozen + 30 epochs, patience 10), and everything is scored on the validation days only: the test
days are never read. Outputs `Result/ablation/<VARIANT>/`. The last section prints the
table for whatever has finished.
"""

VARIANT = """\
VARIANT = None   # REF, A1_no_sat, A2_no_gpm, A3_equal_gate, A4_no_dropout, B1_no_stage, B2_plain_tv,
                 # B3_no_smooth, B4_floor_neg2, B5_no_guard, R_seed43
"""

CONFIG = """\
# --- Config + init (one ablation variant) ---
import copy
import dataclasses
import inspect
import torch
from ablation_report import VARIANTS
from eval_gauges import collect_test_fold
if not getattr(GColabConfig(), "OUTPUT_STAGE", False):
    raise RuntimeError("Code/train_g.py defaults are not the model's settings: copy the repository scripts to Drive Code/")
if "mode" not in inspect.signature(collect_test_fold).parameters:
    raise RuntimeError("Code/eval_gauges.py has no validation mode: copy the repository scripts to Drive Code/")
assert VARIANT in VARIANTS, f"set VARIANT to one of {list(VARIANTS)}"
SPEC = VARIANTS[VARIANT]
FOLD = 0
cfg = GColabConfig()
# cfg.DRIVE_ROOT = '/content/drive/MyDrive/SSL-RainNet-G'
cfg, DEVICE = init(cfg)
for _p in (Path(cfg.NORM_STATS_PATH), far_lut_path(cfg, FOLD), Path(cfg.DRIVE_ROOT) / "Code" / "output_stage.py"):
    if not _p.exists():
        raise FileNotFoundError(f"{_p} is missing")
from far_field import load_lut
check_lut_scale(load_lut(far_lut_path(cfg, FOLD)), cfg)
# the variant's config: the model's settings plus its one change. Used for training AND for
# rebuilding the model, because the expert and gate switches (USE_*) are not in the checkpoint.
rcfg = copy.deepcopy(cfg)
for key, value in SPEC["overrides"].items():
    setattr(rcfg, key, value)
R = Path(cfg.RESULT_DIR_PATH)
ROOT = R / "ablation"
if not ROOT.is_dir():
    raise FileNotFoundError(f"{ROOT} is missing: create it once on Drive before starting the sessions "
                            "(a folder created by two sessions at once becomes two folders)")
OUT = ROOT / VARIANT
OUT.mkdir(exist_ok=True)          # one session per variant
DONE = OUT / "done.json"
CKPT = OUT / f"fold{FOLD}_best.ckpt" if SPEC["train"] else R / SPEC["ckpt"]
if not SPEC["train"] and not CKPT.exists():
    raise FileNotFoundError(f"{CKPT} is missing")
print(f"[04] {VARIANT}: {SPEC['what']} -> {OUT}")
print(f"     changes: {SPEC['overrides'] or 'none'}; IMERG x {cfg.GPM_SCALE}")
"""

LOAD = """\
print("[04] loading data ...")
gauge_idx, stats, dem, fold_assignment = load_shared_data(cfg)
_months = set(range(1, 13)) - set(cfg.TRAIN_MONTHS)          # the validation days are in these months
if SPEC["train"]:
    _months |= set(cfg.TRAIN_MONTHS) | set(cfg.VAL_MONTHS)
month_data = load_months(tuple(sorted(_months)), cfg)
print(f"  months loaded: {sorted(month_data.keys())}")
"""

TRAIN = """\
if not SPEC["train"]:
    print(f"[04] {VARIANT}: no training -- scores {CKPT}")
elif DONE.exists():
    print(f"[04] {VARIANT}: finished earlier -- skipping (delete {DONE.name} to retrain)")
else:
    assert DEVICE.type == "cuda", "GPU required for training. Change runtime to GPU."
    _lib._seed_everything(rcfg.SEED)
    t0 = time.time()
    summary = run_fold_training_g(rcfg, FOLD, stats, month_data, gauge_idx, dem,
                                  fold_assignment, tag=f"ablation_{VARIANT}", out_dir=str(OUT))
    summary["runtime_s"] = time.time() - t0
    summary["variant"] = VARIANT
    summary["settings"] = dataclasses.asdict(rcfg)
    summary["overrides"] = SPEC["overrides"]
    DONE.write_text(json.dumps(summary, indent=2, default=str))
    print(f"[04] {VARIANT} done in {summary['runtime_s'] / 3600:.2f} h")
    gc.collect()
    torch.cuda.empty_cache()
"""

EVAL = """\
from eval_far_field import evaluate_far_field, print_summary
from eval_gauges import evaluate_test_fold
if SPEC["train"] and not DONE.exists():
    print("[04] training not finished -- run the training cell first")
else:
    VM = OUT / "val_metrics.json"
    if not VM.exists():
        evaluate_test_fold(CKPT, VM, FOLD, rcfg, stats, month_data, gauge_idx, dem, fold_assignment,
                           DEVICE, mode="val")
    FF = OUT / "far_field_eval.json"
    if not FF.exists():
        model = build_model_from_ckpt(rcfg, stats, FOLD, CKPT, DEVICE)
        res = evaluate_far_field(model, month_data, gauge_idx, dem, stats, FOLD, fold_assignment, rcfg,
                                 load_lut(far_lut_path(rcfg, FOLD)), DEVICE, map_png=OUT / "far_field_map.png")
        res["ckpt"], res["variant"] = str(CKPT), VARIANT
        if getattr(model, "output_stage", None) is not None:
            res["stage_values"] = {n: float(t) for n, t in model.output_stage.values().items()}
        FF.write_text(json.dumps(res, indent=2))
        print_summary(res)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    print(f"[04] {VARIANT}: results in {OUT}")
"""

SUMMARY = """\
from ablation_report import ablation_rows, print_table
print_table(ablation_rows(ROOT))
"""


def build_04() -> list:
    return [
        md_cell(INTRO),
        code_cell(VARIANT),
        BOOTSTRAP_CELL_1,
        code_cell(CONFIG),
        BOOTSTRAP_CELL_3,
        md_cell("## Section 1 -- Load data"),
        code_cell(LOAD),
        md_cell("## Section 2 -- Train the variant (fold 0, up to 35 epochs, resumable)"),
        code_cell(TRAIN),
        md_cell("## Section 3 -- Score on the validation days (held-out gauges and far field)"),
        code_cell(EVAL),
        md_cell("## Section 4 -- Ablation table (finished variants)"),
        code_cell(SUMMARY),
    ]


def main() -> None:
    write_nb(Path(__file__).resolve().parent.parent / "notebooks" / NOTEBOOK, build_04())


if __name__ == "__main__":
    main()
