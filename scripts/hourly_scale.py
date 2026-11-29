"""
hourly_scale.py — the per-hour gauge/IMERG ratio k used by the output stage (output_stage.py).

Each hour the supplied gauges are compared with IMERG at their pixels. k = gauge total / IMERG
total is applied only when IMERG clearly over-estimates: at least MIN_GAUGE_WET supplied gauges
see real rain (>= 0.5 mm/h), the ratio is below OVER_MAX and IMERG exceeds the gauge at no less
than AGREE_MIN of the wet points. Otherwise k = 1 (no compression).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class HourlyScaleConfig:
    MIN_WET:          int   = 10     # wet points (gauge or IMERG >= WET_MM) needed
    WET_MM:           float = 0.1
    MIN_IMERG_SUM_MM: float = 0.1    # IMERG rain at the supplied gauges needed to form a ratio
    OVER_MAX:         float = 0.5    # k_raw below this = clear over-estimate
    AGREE_MIN:        float = 0.7    # share of wet points with gauge < IMERG
    MIN_GAUGE_WET:    int   = 10     # supplied gauges that must see real rain
    GAUGE_RAIN_MM:    float = 0.5    # 'real rain' at a gauge (its 0.5 mm resolution)
    K_MIN:            float = 0.3    # lowest k (the output stage sets 0 and learns its own k_min)
    K_MAX:            float = 1.0    # never above 1: the rule only compresses


def hour_scale(obs_mm, imerg_mm, cfg: HourlyScaleConfig) -> Tuple[float, str]:
    """k and label for one hour from the supplied gauges' readings and IMERG at their pixels."""
    g = np.asarray(obs_mm, dtype=float)
    i = np.asarray(imerg_mm, dtype=float)
    wet = (g >= cfg.WET_MM) | (i >= cfg.WET_MM)
    if wet.sum() < cfg.MIN_WET:
        return 1.0, "few_wet"
    # 1e-3 tolerance: a 0.5 mm reading can come back as 0.49999997 after float32 normalisation
    if (g >= cfg.GAUGE_RAIN_MM - 1e-3).sum() < cfg.MIN_GAUGE_WET:
        return 1.0, "gauges_dry"
    if i.sum() < cfg.MIN_IMERG_SUM_MM:
        return 1.0, "imerg_dry"
    k_raw = float(g.sum() / i.sum())
    if k_raw < cfg.OVER_MAX and (g[wet] < i[wet]).mean() >= cfg.AGREE_MIN:
        return float(np.clip(k_raw, cfg.K_MIN, cfg.K_MAX)), "over"
    return 1.0, "none"
