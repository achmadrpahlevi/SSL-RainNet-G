"""
aggregate_ablation.py -- the paper's ablation table and Figure 9 from notebook 04's results.

Reads Result/ablation/<variant>/{val_metrics,far_field_eval}.json (fold 0, validation days)
and writes, to --out:
  table_ablation.csv                 gauge skill per removed component, Delta R2 against REF and
                                     its multiple of the seed-noise band |R2(REF) - R2(R_seed43)|
  table_ablation_far_field.csv       the six far-field checks per variant
  fig09_ablation.{png,pdf}           (a) Delta R2 with the noise band, (b) R2 by distance bin

B5_no_guard is left out of both: the checkpoint rule never acted in REF's run, so its scores are
REF's (the paper's caption must say so). Usage:
  python scripts/aggregate_ablation.py [--root Result/ablation] [--out Result/paper]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from ablation_report import FAR_CHECKS, VARIANTS  # noqa: E402

LABELS = {
    "A1_no_sat":     "Satellite expert",
    "A2_no_gpm":     "IMERG expert",
    "A3_equal_gate": "Source gate (equal weights)",
    "A4_no_dropout": "Gauge dropout",
    "B1_no_stage":   "Output stage",
    "B2_plain_tv":   "Excess-TV smoothing (plain TV)",
    "B3_no_smooth":  "Smoothing term",
    "B4_floor_neg2": "Non-negative experts",
}
LEAVE_OUT = ("REF", "R_seed43", "B5_no_guard")
BIN_ORDER = ("0-5", "5-10", "10-15", "15-inf")
BIN_TEXT = {"0-5": "0-5 km", "5-10": "5-10 km", "10-15": "10-15 km", "15-inf": ">15 km"}


def _read(root: Path, tag: str) -> Dict:
    d = Path(root) / tag
    m = json.loads((d / "val_metrics.json").read_text(encoding="utf-8"))
    f = json.loads((d / "far_field_eval.json").read_text(encoding="utf-8"))
    bins = {b["bin_km"]: b for b in m["8C_distance_bins"]}
    csi = {float(c["thr_mm"]): c["model"]["csi"] for c in m["8G_heavy_rain"]["categorical"]}
    model = m["8F_bilinear"]["model"]
    return {
        "tag": tag, "label": LABELS.get(tag, tag),
        "r2": float(model["r2"]), "rmse": float(model["rmse_mm"]), "mae": float(model["mae_mm"]),
        "r2_idw": float(m["8F_bilinear"]["idw"]["r2"]),
        "bins": [float(bins[b]["r2_model"]) for b in BIN_ORDER],
        "bins_idw": [float(bins[b]["r2_idw"]) for b in BIN_ORDER],
        "csi5": csi.get(5.0),
        "far": {c: float(f["values"][c]) for c in FAR_CHECKS},
        "far_pass": sum(bool(f["pass"][c]) for c in FAR_CHECKS),
    }


def _have(root: Path, tag: str) -> bool:
    d = Path(root) / tag
    return (d / "val_metrics.json").exists() and (d / "far_field_eval.json").exists()


def components(root: Path) -> Tuple[List[Dict], float]:
    """Removed components in VARIANTS order with delta_r2 = R2(REF) - R2(variant) and its
    multiple of the seed-noise band; also returns the band."""
    for tag in ("REF", "R_seed43"):
        if not _have(root, tag):
            raise ValueError(f"{tag} has no results in {root}: the ablation needs it")
    ref, seed = _read(root, "REF"), _read(root, "R_seed43")
    noise = abs(ref["r2"] - seed["r2"])
    out = []
    for tag in VARIANTS:
        if tag in LEAVE_OUT or not _have(root, tag):
            continue
        row = _read(root, tag)
        row["delta_r2"] = ref["r2"] - row["r2"]
        row["x_noise"] = row["delta_r2"] / noise if noise > 0 else float("nan")
        out.append(row)
    return out, noise


def write_tables(root: Path, comps: List[Dict], noise: float, out: Path) -> None:
    """table_ablation.csv (gauge skill: reference, components by Delta R2, the second seed, IDW)
    and table_ablation_far_field.csv (the six far-field checks)."""
    out.mkdir(parents=True, exist_ok=True)
    ref, seed = _read(root, "REF"), _read(root, "R_seed43")
    ordered = sorted(comps, key=lambda c: -c["delta_r2"])
    blank = [""] * 2
    with io.open(out / "table_ablation.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "component_removed", "r2", "delta_r2", "x_noise", "rmse_mm"]
                   + [f"r2_{b}km" for b in BIN_ORDER] + ["csi_5mm", "far_checks_passed"])

        def line(tag, label, r, delta, x):
            w.writerow([tag, label, f"{r['r2']:.4f}", delta, x, f"{r['rmse']:.4f}"]
                       + [f"{v:.4f}" for v in r["bins"]] + [f"{r['csi5']:.4f}", r["far_pass"]])

        line("REF", "None (reference)", ref, "", "")
        for c in ordered:
            line(c["tag"], c["label"], c, f"{c['delta_r2']:.4f}", f"{c['x_noise']:.2f}")
        line("R_seed43", "None (reference, second seed: the noise band)", seed,
             f"{ref['r2'] - seed['r2']:.4f}", "1.00")
        w.writerow(["IDW", "IDW interpolation", f"{ref['r2_idw']:.4f}", *blank, ""]
                   + [f"{v:.4f}" for v in ref["bins_idw"]] + blank)
    with io.open(out / "table_ablation_far_field.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "component_removed"] + list(FAR_CHECKS) + ["far_checks_passed"])
        for tag, label, r in [("REF", "None (reference)", ref)] + [(c["tag"], c["label"], c) for c in ordered]:
            w.writerow([tag, label] + [f"{r['far'][c]:.4f}" for c in FAR_CHECKS] + [r["far_pass"]])


def figure(root: Path, comps: List[Dict], noise: float, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from fig_utils import PALETTE

    out.mkdir(parents=True, exist_ok=True)
    ref = _read(root, "REF")
    ordered = sorted(comps, key=lambda c: -c["delta_r2"])
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.0, 4.6),
                                     gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.55})

    deltas = [c["delta_r2"] for c in ordered]
    colours = [PALETTE["SSL-RainNet-G"] if d > noise else "#9A9A9A" for d in deltas]
    ax_a.axvspan(-noise, noise, color="#EFEFEF", zorder=0, label="Seed noise")
    ax_a.axvline(0, color="black", lw=0.9)
    ax_a.barh(range(len(deltas)), deltas, height=0.6, color=colours, zorder=2)
    for i, c in enumerate(ordered):
        ax_a.text(max(c["delta_r2"], 0) + 0.0004, i, f"{c['delta_r2']:+.4f} (x{c['x_noise']:.1f})",
                  va="center", ha="left", fontsize=9.5)
    ax_a.set_yticks(range(len(ordered)))
    ax_a.set_yticklabels([c["label"] for c in ordered])
    ax_a.invert_yaxis()
    ax_a.set_xlim(min(-noise * 1.6, min(deltas) - 0.002), max(deltas) * 1.55)
    ax_a.set_xlabel(r"$\Delta R^2$ when removed")
    ax_a.set_title("(a)", loc="left", fontweight="bold")

    x = np.arange(len(BIN_ORDER))
    cmap = plt.get_cmap("tab10")
    for i, c in enumerate(ordered):
        ls = "--" if c["tag"].startswith("A") else "-."
        ax_b.plot(x, c["bins"], ls=ls, marker="os^Dv<>P"[i % 8], ms=5, lw=1.3, color=cmap((i + 1) % 10),
                  label=c["label"], zorder=3)
    ax_b.plot(x, ref["bins"], "-o", lw=2.8, ms=8, color=PALETTE["SSL-RainNet-G"],
              label="SSL-RainNet-G (reference)", zorder=6)
    ax_b.plot(x, ref["bins_idw"], ":^", lw=2.0, ms=7, color="black", label="IDW", zorder=5)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([BIN_TEXT[b] for b in BIN_ORDER])
    ax_b.set_xlabel("Distance to nearest supplied gauge")
    ax_b.set_ylabel("$R^2$")
    ax_b.set_title("(b)", loc="left", fontweight="bold")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8.8, frameon=False,
                labelspacing=0.3, handlelength=2.4)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig09_ablation.{ext}", dpi=400, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Ablation table and Figure 9.")
    ap.add_argument("--root", default=str(ROOT / "Result" / "ablation"))
    ap.add_argument("--out", default=str(ROOT / "Result" / "paper"))
    a = ap.parse_args(argv)
    root, out = Path(a.root), Path(a.out)
    comps, noise = components(root)
    write_tables(root, comps, noise, out)
    figure(root, comps, noise, out)
    print(f"  seed noise {noise:.4f}")
    for c in sorted(comps, key=lambda c: -c["delta_r2"]):
        print(f"  {c['label']:<32} dR2 {c['delta_r2']:+.4f} (x{c['x_noise']:.1f})  far {c['far_pass']}/6")
    return 0


if __name__ == "__main__":
    sys.exit(main())
