"""
make_notebooks.py — nbformat helpers and the bootstrap cells shared by the notebook generators
(make_train_notebook.py, make_ablation_notebook.py).
"""
from __future__ import annotations
import json
from pathlib import Path

# ---------------------------------------------------------------------------
# nbformat v4 cell builders
# ---------------------------------------------------------------------------

def _split_source(s: str):
    """Split a multi-line string into a list suitable for nbformat source."""
    lines = s.split("\n")
    return [l + "\n" for l in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


def code_cell(source: str, **kw) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"id": kw.get("id", "")},
        "outputs": [],
        "source": _split_source(source),
    }


def md_cell(source: str, **kw) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {"id": kw.get("id", "")},
        "source": _split_source(source),
    }


def nb(cells: list) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0"
            },
            "accelerator": "GPU"
        },
        "cells": cells,
    }


def write_nb(path: Path, cells: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb(cells), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"  wrote: {path.name}")


# ---------------------------------------------------------------------------
# Shared bootstrap cells
# ---------------------------------------------------------------------------

BOOTSTRAP_CELL_1 = code_cell("""\
# --- Drive mount + library import ---
from google.colab import drive
drive.mount('/content/drive')

import sys, importlib, os, gc, json, time, math
from pathlib import Path

_CODE_DIR = '/content/drive/MyDrive/SSL-RainNet-G/Code'
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

import train_g as _lib
importlib.reload(_lib)
from train_g import *
print("[bootstrap] train_g loaded from:", _lib.__file__)
""")

BOOTSTRAP_CELL_3 = code_cell("""\
# --- Load normalisation statistics ---
import os
_stats_path = cfg.NORM_STATS_PATH
if not os.path.exists(_stats_path):
    raise FileNotFoundError(
        f"normalisation statistics not found at {_stats_path}.\\n"
        "Compute them once with compute_norm_stats_authoritative(cfg)."
    )
stats = load_norm_stats(_stats_path)
print("[stats] loaded from:", _stats_path)
print(f"  gpm_mean={stats['gpm_mean'][0]:.4f}  gpm_std={stats['gpm_std'][0]:.4f}")
""")
