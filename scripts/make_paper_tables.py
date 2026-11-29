"""
make_paper_tables.py -- the hyperparameter table and Table 1's "This work" row.

Every value is read from the code that trains SSL-RainNet-G (GColabConfig's defaults,
output_stage.STAGE_PARAMS, the output stage's per-hour rule) or from its results, so the table
cannot drift from the run.

  python scripts/make_paper_tables.py [--out Result/paper]
      table_hyperparameters.csv, table1_this_work_row.csv
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
_DRIVE_CODE = Path(os.environ.get("SSL_RAINNET_CODE", "G:/My Drive/SSL-RainNet-G/Code"))
if _DRIVE_CODE.is_dir() and str(_DRIVE_CODE) not in sys.path:
    sys.path.append(str(_DRIVE_CODE))      # ssl_rainnet_lib, needed by model_g (via train_g)
from output_stage import K_RULE, STAGE_PARAMS  # noqa: E402
from train_g import GColabConfig  # noqa: E402

STAGE_NAMES = {
    "sigma_c":  "Confidence blur sigma_c (km)",
    "sigma_bg": "Background blur sigma_bg (km)",
    "length":   "Residual spread length (km)",
    "r_near":   "Network-map radius r_near (km)",
    "tau_near": "Network-map fade tau_near (km)",
    "alpha":    "Background weight alpha",
    "k_min":    "Lowest hourly ratio k_min",
}


def learned_stage_values(folder: Path) -> Dict[str, Tuple[float, float]]:
    """Mean and sample SD over the five folds of the output stage's learned values."""
    per = {}
    for k in range(5):
        res = json.loads((Path(folder) / f"fold{k}_far_field_eval.json").read_text(encoding="utf-8"))
        for name, value in res["stage_values"].items():
            per.setdefault(name, []).append(float(value))
    return {name: (float(np.mean(v)), float(np.std(v, ddof=1))) for name, v in per.items()}


def hparam_rows(cfg: GColabConfig, learned: Optional[Dict[str, Tuple[float, float]]]) -> List[Tuple[str, str, str]]:
    """(group, setting, value) rows."""
    max_epochs = cfg.FROZEN_WARMUP_EPOCHS + cfg.EPOCHS
    rows = [
        ("Data", "IMERG hourly rain", f"mean of the two half-hourly rates (stored sum x {cfg.GPM_SCALE:g})"),
        ("Data", "Training months", ", ".join(str(m) for m in cfg.TRAIN_MONTHS)),
        ("Optimisation", "Optimiser", f"AdamW, learning rate {cfg.LR:g}, weight decay {cfg.WEIGHT_DECAY:g}"),
        ("Optimisation", "Batch size", f"{cfg.BATCH}"),
        ("Optimisation", "Schedule",
         f"{cfg.FROZEN_WARMUP_EPOCHS} epochs with the encoder frozen, then {cfg.WARMUP_EPOCHS} epochs of "
         f"linear warm-up and cosine decay over {cfg.EPOCHS - cfg.WARMUP_EPOCHS} (encoder at 0.1 x the "
         f"learning rate); at most {max_epochs} epochs"),
        ("Optimisation", "Early stopping",
         f"patience {cfg.PATIENCE} epochs on validation loss and RMSE "
         f"(minimum gains {cfg.MIN_DELTA:g} and {cfg.MIN_DELTA_RMSE:g} mm/h)"),
        ("Optimisation", "Weight averaging", f"EMA, decay {cfg.EMA_DECAY:g}; mixed precision"),
        ("Optimisation", "Random seed", f"{cfg.SEED}"),
        ("Optimisation", "Initialisation", "random (no pre-trained backbone)"),
        ("Gauge masking", "Supplied share of gauges", f"{cfg.SUPPLY_FRAC:g} (the rest hidden as targets)"),
        ("Gauge masking", "Gauge dropout", f"{cfg.GAUGE_DROPOUT_P:g} of samples supply no gauge"),
        ("Loss", "Masked-gauge reconstruction", f"weight {cfg.W_MGR:g}; hours >= {cfg.HEAVY_THR_MM:g} mm/h "
         f"weighted x {cfg.HEAVY_WEIGHT:g}"),
        ("Loss", "Gauge anchor", f"weight {cfg.W_ANCHOR:g}"),
        ("Loss", "Smoothness", f"weight {cfg.W_SMOOTH:g}, "
         + ("excess total variation (only roughness beyond IMERG's)" if cfg.SMOOTH_MODE == "excess_tv"
            else f"{cfg.SMOOTH_MODE}")),
        ("Model", "Expert lower bound", f"{cfg.EXPERT_LOG_FLOOR:g} in log1p space (no negative rain)"),
        ("Output stage", "Learning rate", f"{cfg.STAGE_LR:g}"),
        ("Output stage", "Hourly gauge/IMERG ratio k",
         f"gauge total / IMERG total at the supplied gauges; applied only when >= {K_RULE.MIN_GAUGE_WET} "
         f"supplied gauges see >= {K_RULE.GAUGE_RAIN_MM:g} mm/h, the ratio is below {K_RULE.OVER_MAX:g} and "
         f"IMERG exceeds the gauge at >= {K_RULE.AGREE_MIN:g} of wet points; then clipped to "
         f"[k_min, {K_RULE.K_MAX:g}], otherwise 1"),
    ]
    for name, (lo, hi, start) in STAGE_PARAMS.items():
        value = f"{lo:g}-{hi:g} (start {start:g})"
        if learned and name in learned:
            mean, sd = learned[name]
            value += f"; learned {mean:.2f} +/- {sd:.2f}"
        rows.append(("Output stage", STAGE_NAMES[name], value))
    rows.append(("Checkpoint", "Selection rule",
                 f"lowest validation RMSE among epochs whose far/near rain ratio >= {cfg.BEST_FAR_RATIO_MIN:g}"))
    return rows


def write_hparams(rows: List[Tuple[str, str, str]], out: Path) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with io.open(out / "table_hyperparameters.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "setting", "value"])
        w.writerows(rows)


def this_work_row(tab4_csv: Path) -> Dict[str, str]:
    """Table 1's row for this work (its five columns), from Table 4's fold means."""
    with io.open(tab4_csv, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["Method"] == "SSL-RainNet-G":
                r2, cc, rmse, mae = [v.split("±")[0].strip() for k, v in row.items() if k != "Method"]
                return {"Study": "This work", "Model": "SSL-RainNet-G",
                        "Inputs": "Gauges, Himawari, GPM, DEM", "Resolution": "2 km / 1 h",
                        "Reported Performance": f"K = 5 fold mean: R2 {r2}; CC {cc}; RMSE {rmse}; MAE {mae} mm/h"}
    raise ValueError(f"no SSL-RainNet-G row in {tab4_csv}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--out", default=str(ROOT / "Result" / "paper"))
    ap.add_argument("--model-results", default=str(ROOT / "Result" / "model"))
    ap.add_argument("--table4", default=str(ROOT / "Result" / "figures" / "tab1_overall_metrics.csv"))
    a = ap.parse_args(argv)
    rows = hparam_rows(GColabConfig(), learned_stage_values(Path(a.model_results)))
    write_hparams(rows, Path(a.out))
    row = this_work_row(Path(a.table4))
    with io.open(Path(a.out) / "table1_this_work_row.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    for r in rows:
        print("  " + " | ".join(r))
    print("  Table 1: " + " | ".join(row.values()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
