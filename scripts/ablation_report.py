"""
ablation_report.py — variants and summary of the SSL-RainNet-G ablation.

One-at-a-time removals from the model's settings (GColabConfig's defaults; fold 0), scored on
validation days only. Notebook 04 trains one variant per Colab session from VARIANTS, the reference
included: the fold-0 run in Result/model picked its checkpoint on months 1 and 7 only, while
every run here picks it on all four holdout months. ablation_rows() collects whatever has finished.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

# tag: group, whether the variant trains, its single change (overrides on GColabConfig; none for
# REF), and for untrained variants the checkpoint (relative to Result/) that is scored.
VARIANTS: Dict[str, dict] = {
    "REF":           dict(group="reference", train=True, overrides={},
                          what="the model's settings, trained under this protocol"),
    "A1_no_sat":     dict(group="A", train=True, overrides={"USE_HIMAWARI_EXPERT": False},
                          what="no satellite expert"),
    "A2_no_gpm":     dict(group="A", train=True, overrides={"USE_GPM_EXPERT": False},
                          what="no IMERG expert (the output stage still reads IMERG)"),
    "A3_equal_gate": dict(group="A", train=True, overrides={"USE_SOURCE_GATE": False},
                          what="equal-weight gate"),
    "A4_no_dropout": dict(group="A", train=True, overrides={"GAUGE_DROPOUT_P": 0.0},
                          what="no gauge dropout"),
    "B1_no_stage":   dict(group="B", train=True, overrides={"OUTPUT_STAGE": False},
                          what="no output stage"),
    "B2_plain_tv":   dict(group="B", train=True, overrides={"SMOOTH_MODE": "tv"},
                          what="plain smoothing (all roughness penalised)"),
    "B3_no_smooth":  dict(group="B", train=True, overrides={"W_SMOOTH": 0.0},
                          what="no smoothing"),
    "B4_floor_neg2": dict(group="B", train=True, overrides={"EXPERT_LOG_FLOOR": -2.0},
                          what="expert floor -2 in log1p space (-0.86 mm)"),
    "B5_no_guard":   dict(group="B", train=False, overrides={},
                          ckpt="ablation/REF/fold0_best_unguarded.ckpt",
                          what="no far/near checkpoint rule (REF's run, no retraining)"),
    "R_seed43":      dict(group="noise", train=True, overrides={"SEED": 43},
                          what="the model, second seed"),
}

# eval_far_field.THRESHOLDS, in its order
FAR_CHECKS = ("margins_core", "wet_far_near", "bin13_far_near",
              "table_mean_ratio", "table_wet_ratio", "min_expert_mm")


def _csi(metrics: dict, thr: float) -> Optional[float]:
    for row in metrics["8G_heavy_rain"]["categorical"]:
        if float(row["thr_mm"]) == thr:
            return row["model"]["csi"]
    return None


def _bin(metrics: dict, label: str) -> Optional[float]:
    for row in metrics["8C_distance_bins"]:
        if row["bin_km"] == label:
            return row["r2_model"]
    return None


def ablation_rows(root) -> List[dict]:
    """One row per variant with both val_metrics.json and far_field_eval.json, in VARIANTS order.
    delta_r2 = R2(REF) - R2(variant): positive means the removed part helped."""
    root = Path(root)
    rows = []
    for tag, spec in VARIANTS.items():
        vm, ff = root / tag / "val_metrics.json", root / tag / "far_field_eval.json"
        if not (vm.exists() and ff.exists()):
            continue
        m, f = json.loads(vm.read_text()), json.loads(ff.read_text())
        model = m["8F_bilinear"]["model"]
        rows.append({
            "tag": tag, "group": spec["group"], "what": spec["what"],
            "r2": model["r2"], "rmse": model["rmse_mm"], "mae": model["mae_mm"], "cc": model["cc"],
            "r2_idw": m["8F_bilinear"]["idw"]["r2"], "r2_near5": _bin(m, "0-5"),
            "r2_far15": _bin(m, "15-inf"),
            "csi1": _csi(m, 1.0), "csi5": _csi(m, 5.0), "csi10": _csi(m, 10.0),
            "far_pass": sum(bool(f["pass"][c]) for c in FAR_CHECKS),
            **{f"ff_{c}": f["values"][c] for c in FAR_CHECKS},
        })
    ref = next((r for r in rows if r["tag"] == "REF"), None)
    if ref is not None:
        for r in rows:
            r["delta_r2"] = ref["r2"] - r["r2"]
    return rows


def seed_noise(rows: List[dict]) -> Optional[float]:
    """|R2(REF) - R2(R_seed43)|, the run-to-run band for delta_r2; None until both exist."""
    by = {r["tag"]: r for r in rows}
    if "REF" in by and "R_seed43" in by:
        return abs(by["REF"]["r2"] - by["R_seed43"]["r2"])
    return None


def print_table(rows: List[dict]) -> None:
    cols = [("r2", "R2"), ("delta_r2", "dR2"), ("rmse", "RMSE"), ("r2_near5", "R2<5km"),
            ("r2_far15", "R2>15km"), ("csi5", "CSI5"), ("csi10", "CSI10"),
            ("ff_margins_core", "marg/core"), ("ff_table_mean_ratio", "far mean"),
            ("ff_table_wet_ratio", "far wet"), ("far_pass", "checks")]
    print(f"{'variant':<15}" + "".join(f"{h:>10}" for _, h in cols))
    for r in rows:
        cells = []
        for k, _ in cols:
            v = r.get(k)
            cells.append(f"{'-':>10}" if v is None else (f"{v:>10d}" if isinstance(v, int) else f"{v:>10.4f}"))
        print(f"{r['tag']:<15}" + "".join(cells))
    noise = seed_noise(rows)
    print("\nseed noise |R2(REF) - R2(R_seed43)|: " + ("pending" if noise is None else f"{noise:.4f}"))
    print("dR2 = R2(REF) - R2(variant); far checks passed out of 6 (validation days).")
