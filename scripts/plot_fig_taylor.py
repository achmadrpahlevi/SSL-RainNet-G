# -*- coding: utf-8 -*-
"""Figure 4 -- Taylor diagram, compact layout for the manuscript.

Rebuilds the diagram outside Colab by reading the held-out prediction arrays in
Result/figures/arrays/ through make_heavy_rain_table.aligned_sample(), so the
statistics come from exactly the same sample as Tables 4 and 5.

Two changes from the notebook version: the panel is smaller with larger type, and
IDW is drawn as an open marker because it and SSL-RainNet-G almost coincide
(they differ by 0.010 in correlation and 0.019 in normalised standard deviation).

Usage: python scripts/plot_fig_taylor.py [--arrays DIR] [--out DIR]
       (defaults: Result/figures/arrays on Drive, Result/paper)
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_heavy_rain_table import METHODS, aligned_sample  # noqa: E402
import make_heavy_rain_table as mhr                        # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'Result', 'paper', 'fig04_taylor_diagram')

# colour, marker, filled
STYLE = {
    'SSL-RainNet-G':    ('#1f6fb4', '*', True),
    'IDW':              ('#7f7f7f', '^', False),
    'Ordinary Kriging': ('#8c4ea8', 'X', False),
    'SSIN':             ('#5aa9e6', 'D', False),
    'Moraux CNN':       ('#11a579', 'p', False),
    'GeoFNA':           ('#d6b400', 'h', False),
    'GPM LR':           ('#e8871a', 'o', False),
}
LABEL = {'GPM LR': 'GPM-IMERG', 'SSL-RainNet-G': 'SSL-RainNet-G'}
R_MAX = 1.75


def taylor_stats(pred, obs):
    cc = float(np.corrcoef(pred, obs)[0, 1])
    return cc, float(np.std(pred, ddof=1) / np.std(obs, ddof=1))


def main(argv=None):
    global OUT
    ap = argparse.ArgumentParser(description='Figure 4, Taylor diagram.')
    ap.add_argument('--arrays')
    ap.add_argument('--out')
    a = ap.parse_args(argv)
    if a.arrays:
        mhr.ARRAYS = a.arrays
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        OUT = os.path.join(a.out, 'fig04_taylor_diagram')
    preds, y = aligned_sample()
    entries = [(m, ) + taylor_stats(preds[m], y) for m, _ in METHODS]

    plt.rcParams.update({'font.size': 11, 'axes.linewidth': 0.8})
    fig, ax = plt.subplots(figsize=(5.4, 4.5))
    th = np.linspace(0, np.pi / 2, 400)

    # normalised standard deviation arcs
    for r, ls, lw, col in [(0.5, ':', 0.7, '#cccccc'), (1.0, '-', 1.3, '#555555'),
                           (1.5, ':', 0.7, '#cccccc')]:
        ax.plot(r * np.cos(th), r * np.sin(th), ls=ls, color=col, lw=lw, zorder=1)
        ax.text(0.012, r, '%.1f' % r, fontsize=9.5, color='#777777',
                ha='left', va='bottom')

    # correlation spokes
    for cc_val in (0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99):
        ang = np.arccos(cc_val)
        ax.plot([0, R_MAX * np.cos(ang)], [0, R_MAX * np.sin(ang)],
                ':', color='#dddddd', lw=0.6, zorder=1)
        ax.text((R_MAX + 0.11) * np.cos(ang), (R_MAX + 0.11) * np.sin(ang),
                '%.2f' % cc_val, fontsize=9.5, ha='center', va='center',
                color='#555555', rotation=-np.degrees(ang))

    # centred-RMSE arcs about the reference point
    for crmse in (0.5, 1.0):
        cx = 1.0 + crmse * np.cos(np.pi - th)
        cy = crmse * np.sin(th)
        ok = (cx >= 0) & (np.sqrt(cx ** 2 + cy ** 2) <= R_MAX)
        if ok.any():
            ax.plot(cx[ok], cy[ok], '-', color='#9dc3de', lw=0.7, alpha=0.9, zorder=1)
            # label high on the arc, clear of the marker cluster near y < 0.55
            j = np.where(ok)[0][int(0.12 * ok.sum())]
            ax.text(cx[j] + 0.03, cy[j], '%.1f' % crmse, fontsize=8.5,
                    color='#5080a0', ha='left', va='center')
    # legend handles for the two kinds of arc, so every curve on the diagram is named
    ax.plot([], [], '-', color='#555555', lw=1.3,
            label=r'Normalised std. dev. = 1')
    ax.plot([], [], '-', color='#9dc3de', lw=1.2,
            label='Centred RMSE (normalised)')

    ax.axhline(0, color='#888888', lw=0.8)
    ax.axvline(0, color='#888888', lw=0.8)

    ax.scatter([1.0], [0.0], s=150, marker='*', color='black', zorder=6,
               label='Observed', edgecolors='none')

    for name, cc, sr in entries:
        col, mk, filled = STYLE[name]
        x, ypt = sr * cc, sr * np.sqrt(max(0.0, 1.0 - cc ** 2))
        if filled:
            ax.scatter([x], [ypt], s=150, marker=mk, color=col, zorder=6,
                       label=LABEL.get(name, name), edgecolors='white', linewidths=0.6)
        else:
            ax.scatter([x], [ypt], s=115, marker=mk, facecolors='none',
                       edgecolors=col, linewidths=1.6, zorder=5,
                       label=LABEL.get(name, name))

    ax.set_xlim(-0.06, R_MAX + 0.30)
    ax.set_ylim(-0.06, R_MAX + 0.30)
    ax.set_aspect('equal')
    ax.set_xticks([0.0, 0.5, 1.0, 1.5])
    ax.set_yticks([0.0, 0.5, 1.0, 1.5])
    ax.tick_params(labelsize=10)
    ax.set_xlabel(r'Normalised standard deviation ($\sigma_{pred}/\sigma_{obs}$)',
                  fontsize=11.5)
    ax.set_ylabel(r'Normalised std. dev. ($\sigma_{pred}/\sigma_{obs}$)',
                  fontsize=11.5)
    # sits at 45 degrees, radially outside the spoke labels so it clears them
    ax.text(2.02 * np.cos(np.radians(45)), 2.02 * np.sin(np.radians(45)),
            'Correlation', fontsize=11, ha='center', va='center',
            color='#333333', style='italic', rotation=-45)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)

    # below the axes, so it hides none of the correlation or standard-deviation labels
    # and the figure stays about as wide as it is tall (it is set at 0.62 of the text width)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=9,
              framealpha=0.95, borderpad=0.4, labelspacing=0.45, columnspacing=1.0,
              handletextpad=0.4, markerscale=0.85)

    fig.tight_layout(pad=0.3)
    for ext in ('png', 'pdf'):
        fig.savefig('%s.%s' % (OUT, ext), dpi=400, bbox_inches='tight')
    plt.close(fig)
    print('wrote %s.png and %s.pdf' % (OUT, OUT))
    for name, cc, sr in entries:
        print('  %-18s CC=%.4f  sigma_ratio=%.3f' % (name, cc, sr))


if __name__ == '__main__':
    main()
