# -*- coding: utf-8 -*-
"""Numbers quoted in the response to the BDCC reviewers.

Every statistic is computed from the held-out prediction arrays in Result/figures/arrays. Section 1
scores each method on its own held-out gauge-hours, as Table 4 does; sections 2-7 use the gauge-hours
that all seven methods cover (paper_figures.sample(), the same sample as Table 5 and Figures 4, 6
and 7). Prints:

  1. Table 4: mean and SD of per-fold R2, CC, RMSE and MAE, and the paired t-test p-values of each
     baseline against SSL-RainNet-G (the p-value rows of Table 4), with the Wilcoxon p for reference
  2. per-gauge R2 of SSL-RainNet-G against IDW (all hours and wet hours) with a Wilcoxon test
  3. R2 and CSI at 1 mm/h by test month (season), for every method (panel c of Table 5)
  4. what every method estimated at the largest observed gauge-hour
  5. held-out gauges and gauge-hours per distance bin, with R2 per bin
  6. rank of the Figure 8 hour among the test hours of fold 0
  7. hour-fold cases in which kriging gives the same value at every held-out gauge
  8. time alignment: correlation of the hourly mean gauge reading with IMERG at the same gauges,
     IMERG shifted by L hours (each method's own gauge-hours, as in section 1)

Usage: python scripts/review_response_numbers.py [--arrays DIR]
"""
import argparse
import datetime as dt
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_heavy_rain_table as mhr  # noqa: E402
import paper_figures as pf           # noqa: E402

WET = 0.1
BINS = [(0, 5), (5, 10), (10, 15), (15, 25), (25, 1000)]
FIG8_HOUR = dt.datetime(2025, 4, 18, 12)
SEASON = {1: 'January (summer)', 4: 'April (autumn)', 7: 'July (winter)', 10: 'October (spring)'}


def r2(p, y):
    return 1.0 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def scores(p, y):
    return {'R2': r2(p, y), 'CC': float(np.corrcoef(p, y)[0, 1]),
            'RMSE': float(np.sqrt(((p - y) ** 2).mean())), 'MAE': float(np.abs(p - y).mean())}


def csi(p, y, thr):
    o, f = y >= thr, p >= thr
    tp, fp, fn = (o & f).sum(), (~o & f).sum(), (o & ~f).sum()
    return tp / (tp + fp + fn) if tp + fp + fn else np.nan


def hour_of(t):
    return dt.datetime(1970, 1, 1) + dt.timedelta(hours=int(t))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--arrays')
    a = ap.parse_args(argv)
    if a.arrays:
        mhr.ARRAYS = a.arrays
    preds, y, sids, times, folds = pf.sample()
    times = times // 3600          # sample() returns epoch seconds; work in epoch hours
    names = [m for m in pf.ORDER]
    base = [m for m in names if m != 'SSL-RainNet-G']
    print('Sample: %d gauge-hours common to all methods, %s to %s UTC'
          % (len(y), hour_of(times.min()), hour_of(times.max())))

    print('\n1. Table 4: per-fold scores on each method\'s own gauge-hours, and paired tests')
    metrics = ('R2', 'CC', 'RMSE', 'MAE')
    per = {}
    for m, tag in mhr.METHODS:
        per[m] = []
        for k in range(mhr.N_FOLDS):
            _, p, t = mhr.load(tag, k)
            per[m].append(scores(p, t))
    for m in names:
        print('  %-18s ' % m + '  '.join('%s %.4f +- %.4f' % (s, np.mean([f[s] for f in per[m]]),
                                                             np.std([f[s] for f in per[m]]))
                                         for s in metrics))
    print('  per-fold R2: ' + ' | '.join('%s %s' % (m, ' '.join('%.3f' % f['R2'] for f in per[m]))
                                         for m in ('SSL-RainNet-G', 'IDW')))
    for b in base:
        out = []
        for s in metrics:
            a_ = np.array([f[s] for f in per['SSL-RainNet-G']])
            b_ = np.array([f[s] for f in per[b]])
            d = a_ - b_
            better = int((d < 0).sum() if s in ('RMSE', 'MAE') else (d > 0).sum())
            out.append('%s %d/5 t p=%.4f W p=%.4f' % (s, better, stats.ttest_rel(a_, b_).pvalue,
                                                       stats.wilcoxon(d).pvalue))
        print('  vs %-15s %s' % (b, ' | '.join(out)))

    print('\n2. Per-gauge R2, SSL-RainNet-G vs IDW')
    for label, mask in (('all hours', np.ones_like(y, bool)), ('wet hours (obs >= 0.1)', y >= WET)):
        d = []
        for s in np.unique(sids):
            sel = mask & (sids == s)
            if sel.sum() > 10 and y[sel].std() > 0:
                d.append(r2(preds['SSL-RainNet-G'][sel], y[sel]) - r2(preds['IDW'][sel], y[sel]))
        d = np.array(d)
        print('  %-24s %d of %d gauges better, Wilcoxon p=%.2g' % (label, (d > 0).sum(), len(d),
                                                                   stats.wilcoxon(d).pvalue))

    print('\n3. By test month: R2 and CSI at 1 mm/h (best two methods per metric)')
    months = np.array([hour_of(t).month for t in times])
    for mo, label in SEASON.items():
        sel = months == mo
        rr = sorted(((r2(preds[m][sel], y[sel]), m) for m in names), reverse=True)
        cc = sorted(((csi(preds[m][sel], y[sel], 1.0), m) for m in names), reverse=True)
        print('  %-17s n=%6d  R2: %s %.3f, %s %.3f | CSI: %s %.3f, %s %.3f | SSL R2 %.3f CSI %.3f'
              % (label, sel.sum(), rr[0][1], rr[0][0], rr[1][1], rr[1][0], cc[0][1], cc[0][0],
                 cc[1][1], cc[1][0], r2(preds['SSL-RainNet-G'][sel], y[sel]),
                 csi(preds['SSL-RainNet-G'][sel], y[sel], 1.0)))
    print('  Table 5(c), every method: R2 then CSI at 1 mm/h for %s'
          % ', '.join(SEASON[mo].split()[0] for mo in SEASON))
    for m in names:
        sels = [months == mo for mo in SEASON]
        print('    %-18s R2 %s | CSI %s' % (m, ' '.join('%.3f' % r2(preds[m][s], y[s]) for s in sels),
                                            ' '.join('%.3f' % csi(preds[m][s], y[s], 1.0) for s in sels)))

    print('\n4. Largest observed gauge-hour')
    i = int(np.argmax(y))
    print('  station %d at %s UTC, observed %.2f mm/h' % (sids[i], hour_of(times[i]), y[i]))
    for m in names:
        print('    %-18s %.2f' % (m, preds[m][i]))
    heavy = y >= 10
    days = np.unique(times[heavy] // 24)
    print('  gauge-hours >= 10 mm/h: %d, from %d distinct hours on %d distinct days (UTC)'
          % (heavy.sum(), len(np.unique(times[heavy])), len(days)))

    print('\n5. Distance from held-out gauge to nearest supplied gauge')
    dist = pf.nearest_supplied_km(sids, folds, pf.station_coords())
    dgh = np.array([dist.get(int(s), np.nan) for s in sids])
    for lo, hi in BINS:
        sel = (dgh >= lo) & (dgh < hi)
        print('  %2d-%-4s km: %2d gauges, %6d gauge-hours | %s' % (
            lo, hi if hi < 1000 else '', len(np.unique(sids[sel])), sel.sum(),
            ', '.join('%s %.3f' % (m, r2(preds[m][sel], y[sel])) for m in ('SSL-RainNet-G', 'IDW', 'SSIN'))))

    print('\n6. Figure 8 hour among fold-0 test hours')
    h8 = int((FIG8_HOUR - dt.datetime(1970, 1, 1)).total_seconds() // 3600)
    f0 = folds == 0
    hrs = np.unique(times[f0])
    mean_obs = np.array([y[f0 & (times == h)].mean() for h in hrs])
    n_wet1 = np.array([(y[f0 & (times == h)] >= 1).sum() for h in hrs])
    j = int(np.where(hrs == h8)[0][0])
    print('  %d test hours; Figure 8 hour ranks %d by mean held-out rainfall (%.2f mm/h), '
          '%d by number of held-out gauges >= 1 mm/h (%d gauges)'
          % (len(hrs), 1 + (mean_obs > mean_obs[j]).sum(), mean_obs[j],
             1 + (n_wet1 > n_wet1[j]).sum(), n_wet1[j]))

    print('\n7. Kriging: hour-fold cases with one value at every held-out gauge')
    flat = wet = 0
    for k in range(5):
        for h in np.unique(times[folds == k]):
            sel = (folds == k) & (times == h)
            p = preds['Ordinary Kriging'][sel]
            if p.max() > 0:
                wet += 1
                flat += int(np.ptp(p) < 1e-6)
    print('  %d of %d hour-fold cases with any kriged rain (%.0f%%)' % (flat, wet, 100.0 * flat / wet))

    print('\n8. Time alignment: hourly mean gauge reading against IMERG at the same gauges, IMERG shifted by L h')
    gauge_h, imerg_h = {}, {}
    for k in range(mhr.N_FOLDS):
        key, p, t = mhr.load(dict(mhr.METHODS)['GPM LR'], k)
        for kk, pp, tt in zip(key.tolist(), p, t):
            hr = (kk % 10 ** 11) // 3600          # load() keys are station * 1e11 + epoch seconds
            gauge_h.setdefault(hr, []).append(tt)
            imerg_h.setdefault(hr, []).append(pp)
    gauge_h = {h: np.mean(v) for h, v in gauge_h.items()}
    imerg_h = {h: np.mean(v) for h, v in imerg_h.items()}

    def lag_r(lag):
        pairs = np.array([(gauge_h[h], imerg_h[h + lag]) for h in gauge_h if h + lag in imerg_h])
        return np.corrcoef(pairs.T)[0, 1]

    lags = range(-15, 16)
    rs = {lag: lag_r(lag) for lag in lags}
    print('  ' + ', '.join('%+d h %.3f' % (lag, rs[lag]) for lag in (-13, -12, -1, 0, 1, 12, 13)))
    print('  highest at %+d h' % max(rs, key=rs.get))


if __name__ == '__main__':
    main()
