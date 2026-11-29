# -*- coding: utf-8 -*-
"""Rebuild Figures 5-7 at manuscript size with larger type.

Everything is derived from the held-out gauge prediction arrays that notebook 03
writes to Result/figures/arrays/, so the numbers agree with Tables 4
and 5 by construction. All methods are evaluated on the (station, hour) pairs
that every method predicts. Figure 9 (the ablation) is drawn by
scripts/aggregate_ablation.py.

Figure 8 is not rebuilt here: it needs the gridded rainfall fields, which were
never saved outside Colab.

Usage:  python scripts/paper_figures.py [5 6 7 | mae | r] [--arrays DIR] [--out DIR]
        --arrays reads another arrays folder, --out writes the figures there
        (defaults: Result/figures/arrays on Drive, Result/paper).
        5 6 7 are the manuscript figures; 'mae' and 'r' draw two panels the
        manuscript does not use (per-station MAE, within-hour correlation).
"""
import csv
import io
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_utils import PALETTE                                   # noqa: E402
from make_heavy_rain_table import METHODS, N_FOLDS, load        # noqa: E402
import make_heavy_rain_table as mhr                              # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, 'Result', 'paper')
COORDS = os.path.join(ROOT, 'data', 'processed', 'gauge_cell_map.csv')

WET = 0.1                      # mm/h, the wet-hour threshold used throughout
BINS = [0, 5, 10, 15, 25, np.inf]
BIN_LABELS = ['0-5', '5-10', '10-15', '15-25', '>25']

DISPLAY = {'GPM LR': 'GPM-IMERG'}
ORDER = ['SSL-RainNet-G', 'IDW', 'Ordinary Kriging', 'SSIN',
         'Moraux CNN', 'GeoFNA', 'GPM LR']


def paper_style():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.size': 12,
        'axes.labelsize': 12.5, 'axes.titlesize': 12.5,
        'xtick.labelsize': 11.5, 'ytick.labelsize': 11.5,
        'legend.fontsize': 10.5, 'legend.title_fontsize': 11,
        'axes.spines.top': False, 'axes.spines.right': False,
        'savefig.dpi': 400, 'savefig.bbox': 'tight',
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    })


def save(fig, stem):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(FIG, '%s.%s' % (stem, ext)))
    plt.close(fig)
    print('  wrote %s.png / .pdf' % stem)


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def station_coords():
    out = {}
    with io.open(COORDS, encoding='utf-8') as fh:
        for row in csv.DictReader(fh):
            out[int(row['station_id'])] = (float(row['latitude']),
                                           float(row['longitude']))
    return out


def sample():
    """preds, truth, station ids, timestamps and fold index, all aligned."""
    preds = {m: [] for m, _ in METHODS}
    truth, sids, times, folds = [], [], [], []
    for fold in range(N_FOLDS):
        data = {m: load(tag, fold) for m, tag in METHODS}
        common = None
        for m, _ in METHODS:
            keys = set(data[m][0].tolist())
            common = keys if common is None else (common & keys)
        common = sorted(common)
        for m, _ in METHODS:
            key, p, y = data[m]
            pos = {k: i for i, k in enumerate(key.tolist())}
            sel = np.array([pos[c] for c in common])
            preds[m].append(p[sel])
            if m == METHODS[0][0]:
                truth.append(y[sel])
        arr = np.array(common, dtype=np.int64)
        sids.append(arr // 10 ** 11)
        times.append(arr % 10 ** 11)
        folds.append(np.full(len(common), fold))
    return ({k: np.concatenate(v) for k, v in preds.items()},
            np.concatenate(truth), np.concatenate(sids),
            np.concatenate(times), np.concatenate(folds))


def haversine_km(a, b):
    lat1, lon1 = np.radians(a[0]), np.radians(a[1])
    lat2, lon2 = np.radians(b[0]), np.radians(b[1])
    h = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def nearest_supplied_km(sids, folds, coords):
    """Distance from each held-out station to the closest station the model saw."""
    per_fold = {f: set(np.unique(sids[folds == f]).tolist()) for f in np.unique(folds)}
    everyone = set().union(*per_fold.values())
    dist = {}
    for f, held in per_fold.items():
        supplied = [coords[s] for s in everyone - held if s in coords]
        for s in held:
            if s not in coords:
                continue
            dist[s] = min(haversine_km(coords[s], t) for t in supplied)
    return dist


def contingency(y, p, thr):
    o, fc = y >= thr, p >= thr
    tp = int((o & fc).sum()); fp = int((~o & fc).sum()); fn = int((o & ~fc).sum())
    pod = tp / (tp + fn) if tp + fn else np.nan
    far = fp / (tp + fp) if tp + fp else np.nan
    csi = tp / (tp + fp + fn) if tp + fp + fn else np.nan
    return pod, far, csi


def r2(y, p):
    denom = ((y - y.mean()) ** 2).sum()
    return 1 - ((y - p) ** 2).sum() / denom if denom > 0 else np.nan


# --------------------------------------------------------------------------- #
# Figure 5 -- per-station metric distributions
# --------------------------------------------------------------------------- #
def fig05(preds, y, sids):
    stations = np.unique(sids)
    panels = [('$R^2$', 0), ('CC', 1), ('RMSE (mm/h)', 2),
              ('POD', 3), ('FAR', 4), ('CSI', 5)]
    values = {m: [] for m in ORDER}
    for m in ORDER:
        p = preds[m]
        for s in stations:
            k = sids == s
            yy, pp = y[k], p[k]
            if yy.std() == 0:
                continue
            pod, far, csi = contingency(yy, pp, WET)
            values[m].append([r2(yy, pp), np.corrcoef(yy, pp)[0, 1],
                              np.sqrt(((yy - pp) ** 2).mean()), pod, far, csi])
        values[m] = np.array(values[m])

    fig, axes = plt.subplots(2, 3, figsize=(10.0, 5.8))
    for ax, (title, col) in zip(axes.ravel(), panels):
        data, keep = [], []
        for m in ORDER:
            v = values[m][:, col]
            v = v[np.isfinite(v)]
            data.append(v)
            keep.append(m)
        parts = ax.violinplot(data, showextrema=False, widths=0.85)
        for body, m in zip(parts['bodies'], keep):
            body.set_facecolor(PALETTE[m])
            body.set_alpha(0.75 if m == 'SSL-RainNet-G' else 0.5)
            body.set_edgecolor('#444444')
            body.set_linewidth(0.7)
        for i, v in enumerate(data, start=1):
            ax.plot([i], [np.median(v)], 'o', ms=5, color='white',
                    markeredgecolor='#222222', markeredgewidth=0.9, zorder=4)
        ax.set_title(title, pad=6)
        ax.set_xticks(range(1, len(keep) + 1))
        ax.set_xticklabels([DISPLAY.get(m, m) for m in keep],
                           rotation=38, ha='right')
        if col in (0, 1):
            ax.set_ylim(min(0, max(-0.5, min(d.min() for d in data))), 1.02)
    fig.tight_layout(pad=0.6, h_pad=1.4)
    save(fig, 'fig05_violin_plots')

    print('    per-station means (%d stations):' % len(stations))
    for m in ORDER:
        mu = np.nanmean(values[m], axis=0)
        print('      %-18s R2=%.3f CC=%.3f RMSE=%.3f POD=%.3f FAR=%.3f CSI=%.3f'
              % ((DISPLAY.get(m, m),) + tuple(mu)))


# --------------------------------------------------------------------------- #
# Figure 6 -- skill against distance to the nearest supplied gauge
# --------------------------------------------------------------------------- #
def fig06(preds, y, sids, folds, dist):
    dkm = np.array([dist.get(s, np.nan) for s in sids])
    idx = np.digitize(dkm, BINS) - 1

    # GPM-IMERG spans -0.80 to -2.17 here. Keeping it would leave three quarters
    # of the panel empty, so it is omitted and its values are given in the caption.
    shown = [m for m in ORDER if m != 'GPM LR']

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for m in shown:
        mu, lo, hi = [], [], []
        for b in range(len(BIN_LABELS)):
            per_fold = []
            for f in np.unique(folds):
                k = (idx == b) & (folds == f)
                if k.sum() > 50:
                    per_fold.append(r2(y[k], preds[m][k]))
            k = idx == b
            mu.append(r2(y[k], preds[m][k]) if k.sum() > 50 else np.nan)
            lo.append(np.nanmin(per_fold) if per_fold else np.nan)
            hi.append(np.nanmax(per_fold) if per_fold else np.nan)
        x = np.arange(len(BIN_LABELS))
        star = m == 'SSL-RainNet-G'
        ax.fill_between(x, lo, hi, color=PALETTE[m], alpha=0.14 if star else 0.07,
                        linewidth=0)
        ax.plot(x, mu, marker='o', ms=7 if star else 5,
                lw=2.6 if star else 1.5, color=PALETTE[m],
                ls='-' if star else '--', label=DISPLAY.get(m, m), zorder=5 if star else 3)

    ax.set_xticks(range(len(BIN_LABELS)))
    ax.set_xticklabels(['%s km' % b for b in BIN_LABELS])
    ax.set_xlabel('Distance to nearest supplied gauge')
    ax.set_ylabel('$R^2$')
    ax.set_ylim(-0.02, 0.88)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.20), ncol=3,
              frameon=False, handlelength=2.0, columnspacing=1.4,
              labelspacing=0.35)
    fig.tight_layout(pad=0.4)
    save(fig, 'fig06_distance_bin_all_methods')

    for b, lab in enumerate(BIN_LABELS):
        k = idx == b
        print('    %-7s km  n=%6d   SSL %.3f   IDW %.3f'
              % (lab, k.sum(), r2(y[k], preds['SSL-RainNet-G'][k]),
                 r2(y[k], preds['IDW'][k])))


# --------------------------------------------------------------------------- #
# Figures 7 and 8 -- per-station differences against each baseline
# --------------------------------------------------------------------------- #
def _station_delta(preds, y, sids, metric):
    """Per-station difference, SSL minus baseline, on wet hours only."""
    stations = np.unique(sids)
    out = {}
    for m in ORDER[1:]:
        vals = {}
        for s in stations:
            k = (sids == s) & (y >= WET)
            if k.sum() < 25:
                continue
            yy = y[k]
            if metric == 'r2':
                d = r2(yy, preds['SSL-RainNet-G'][k]) - r2(yy, preds[m][k])
            else:
                d = (np.abs(yy - preds['SSL-RainNet-G'][k]).mean()
                     - np.abs(yy - preds[m][k]).mean())
            if np.isfinite(d):
                vals[s] = d
        out[m] = vals
    return out


def _delta_maps(deltas, coords, metric, stem, cbar_label, better_is, lim=None):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    lats = [coords[s][0] for s in list(deltas.values())[0]]
    lons = [coords[s][1] for s in list(deltas.values())[0]]
    pad = 0.12
    extent = [min(lons) - pad, max(lons) + pad, min(lats) - pad, max(lats) + pad]

    # With `lim` given, every panel shares the scale -lim..+lim, so all six can be compared
    # directly; values beyond it take the end colour and the colour bar shows an arrow.
    # Without it, each row gets its own scale (top row gauge-only baselines, bottom row
    # satellite-based ones).
    if lim is not None:
        row_lim = [float(lim), float(lim)]
    else:
        row_lim = []
        for row in (ORDER[1:4], ORDER[4:7]):
            v_row = np.abs(np.concatenate([np.array(list(deltas[m].values())) for m in row]))
            r_lim = float(np.percentile(v_row, 98)) or 1.0
            row_lim.append(np.ceil(r_lim * 10) / 10)

    fig, axes = plt.subplots(2, 3, figsize=(10.0, 6.6),
                             subplot_kw={'projection': ccrs.PlateCarree()})
    for i, (ax, m) in enumerate(zip(axes.ravel(), ORDER[1:])):
        vals = deltas[m]
        s_ids = list(vals)
        v = np.array([vals[s] for s in s_ids])
        p_lim = row_lim[i // 3]
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.NaturalEarthFeature('physical', 'land', '10m'),
                       facecolor='#efefef', edgecolor='#9a9a9a', linewidth=0.5)
        sc = ax.scatter([coords[s][1] for s in s_ids], [coords[s][0] for s in s_ids],
                        c=v, cmap='RdBu' if better_is == 'positive' else 'RdBu_r',
                        vmin=-p_lim, vmax=p_lim, s=42, edgecolors='#333333',
                        linewidths=0.4, transform=ccrs.PlateCarree(), zorder=5)
        n_better = int((v > 0).sum() if better_is == 'positive' else (v < 0).sum())
        ax.set_title('vs %s\n%d/%d stations better, mean %+.3f'
                     % (DISPLAY.get(m, m), n_better, len(v), v.mean()), fontsize=11.5)
        over, under = bool((v > p_lim).any()), bool((v < -p_lim).any())
        ext = {(True, True): 'both', (True, False): 'max',
               (False, True): 'min'}.get((over, under), 'neither')
        cb = fig.colorbar(sc, ax=ax, orientation='horizontal', pad=0.04,
                          fraction=0.05, aspect=26, extend=ext)
        cb.ax.tick_params(labelsize=9.5)
    fig.suptitle(cbar_label, y=1.005, fontsize=12.5)
    fig.tight_layout(pad=0.5, h_pad=1.6)
    save(fig, stem)


def fig07(preds, y, sids, coords):
    d = _station_delta(preds, y, sids, 'r2')
    _delta_maps(d, coords, 'r2', 'fig07_spatial_improvement',
                r'Wet-hour $\Delta R^2$ (SSL-RainNet-G $-$ baseline; blue favours SSL-RainNet-G)',
                better_is='positive', lim=0.5)


def fig08(preds, y, sids, coords):
    d = _station_delta(preds, y, sids, 'mae')
    _delta_maps(d, coords, 'mae', 'fig08_spatial_mae_improvement',
                r'Wet-hour $\Delta$MAE in mm/h (SSL-RainNet-G $-$ baseline; blue favours SSL-RainNet-G)',
                better_is='negative')


# --------------------------------------------------------------------------- #
# Within-hour spatial correlation (unused_spatial_r_boxplot). Not in the
# manuscript; kept for a response to reviewers.
# --------------------------------------------------------------------------- #
def fig09(preds, y, sids, times):
    order = np.argsort(times)
    t_sorted = times[order]
    edges = np.flatnonzero(np.diff(t_sorted)) + 1
    groups = np.split(order, edges)

    rs = {m: [] for m in ORDER}
    n_hours = 0
    for g in groups:
        yy = y[g]
        if len(g) < 8 or (yy >= WET).sum() < 3 or yy.std() == 0:
            continue
        n_hours += 1
        for m in ORDER:
            pp = preds[m][g]
            rs[m].append(np.corrcoef(yy, pp)[0, 1] if pp.std() > 0 else np.nan)

    keys = sorted(ORDER, key=lambda m: -np.nanmedian(rs[m]))
    data = [np.array(rs[m])[np.isfinite(rs[m])] for m in keys]

    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False,
                    medianprops=dict(color='black', lw=1.8))
    for patch, m in zip(bp['boxes'], keys):
        patch.set_facecolor(PALETTE[m])
        patch.set_alpha(0.85 if m == 'SSL-RainNet-G' else 0.55)
        patch.set_edgecolor('#333333')
    for i, (d, m) in enumerate(zip(data, keys), start=1):
        ax.text(i, np.median(d) + 0.035, '%.2f' % np.median(d), ha='center',
                fontsize=10.5, fontweight='bold' if m == 'SSL-RainNet-G' else 'normal')
    ax.set_xticklabels([DISPLAY.get(m, m) for m in keys], rotation=30, ha='right')
    ax.set_ylabel('Spatial Pearson $r$ within an hour')
    ax.axhline(0, color='#999999', lw=0.8, ls=':')
    ax.set_title('%d hours with at least 8 held-out gauges and 3 wet' % n_hours,
                 fontsize=11.5, loc='left')
    fig.tight_layout(pad=0.4)
    save(fig, 'unused_spatial_r_boxplot')


# --------------------------------------------------------------------------- #
def parse_args(argv):
    """(figures wanted, arrays folder or None, output folder or None)."""
    import argparse
    ap = argparse.ArgumentParser(description='Manuscript figures from the prediction arrays.')
    ap.add_argument('figures', nargs='*')
    ap.add_argument('--arrays')
    ap.add_argument('--out')
    a = ap.parse_args(argv)
    unknown = set(a.figures) - {'5', '6', '7', 'mae', 'r'}
    if unknown:
        ap.error('unknown figure(s) %s; choose from 5 6 7 mae r' % ' '.join(sorted(unknown)))
    return set(a.figures) or {'5', '6', '7'}, a.arrays, a.out


def main(argv=None):
    global FIG
    wanted, arrays, out = parse_args(sys.argv[1:] if argv is None else argv)
    if arrays:
        mhr.ARRAYS = arrays
    if out:
        os.makedirs(out, exist_ok=True)
        FIG = out
    paper_style()
    coords = station_coords()
    preds, y, sids, times, folds = sample()
    dist = nearest_supplied_km(sids, folds, coords)

    if '5' in wanted:
        print('Figure 5'); fig05(preds, y, sids)
    if '6' in wanted:
        print('Figure 6'); fig06(preds, y, sids, folds, dist)
    if '7' in wanted:
        print('Figure 7'); fig07(preds, y, sids, coords)
    if 'mae' in wanted:
        print('per-station MAE panel'); fig08(preds, y, sids, coords)
    if 'r' in wanted:
        print('spatial-correlation panel'); fig09(preds, y, sids, times)


if __name__ == '__main__':
    main()
