# -*- coding: utf-8 -*-
"""Categorical and heavy-rainfall metrics for every method, pooled over the K=5 folds.

Reads the held-out gauge prediction arrays written by the evaluation notebook
(Result/figures/arrays/<method>_fold<k>.npz, each holding preds_mm, targets_mm,
station_ids and timestamps) and writes Result/tables/heavy_rain_metrics.{md,csv}.

Methods are aligned on the (station, hour) pairs that all of them predict, so
every score below is computed on an identical sample. Pooled hits, misses and
false alarms are accumulated across folds before POD, FAR and CSI are formed,
which is not the same as averaging per-fold ratios.

Timestamps are stored as hours since the epoch for some methods and as seconds
for others; both are normalised to seconds here.
"""
import contextlib
import csv
import io
import os

import numpy as np


@contextlib.contextmanager
def open_out(path, **kwargs):
    """Open an output file, skipping it if Excel (or anything else) holds a lock."""
    try:
        fh = io.open(path, 'w', **kwargs)
    except PermissionError:
        print('SKIPPED %s (file is open in another program)' % path)
        yield None
        return
    try:
        yield fh
    finally:
        fh.close()
        print('wrote %s' % path)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The held-out prediction arrays written by notebook 03; set SSL_RAINNET_ARRAYS to read another folder.
ARRAYS = os.environ.get('SSL_RAINNET_ARRAYS', r'G:/My Drive/SSL-RainNet-G/Result/figures/arrays')
OUT_MD = os.path.join(ROOT, 'Result', 'tables', 'heavy_rain_metrics.md')
OUT_CSV = os.path.join(ROOT, 'Result', 'tables', 'heavy_rain_metrics.csv')
OUT_TAB5 = os.path.join(ROOT, 'Result', 'tables', 'tab5_heavy_rain.csv')

METHODS = [
    ('SSL-RainNet-G', 'ssl'),
    ('IDW', 'idw'),
    ('Ordinary Kriging', 'kriging'),
    ('SSIN', 'ssin'),
    ('Moraux CNN', 'moraux'),
    ('GeoFNA', 'geofna'),
    ('GPM LR', 'gpm_lr'),
]
THRESHOLDS = (1.0, 5.0, 10.0)
CONDITIONAL = (5.0, 10.0)
N_FOLDS = 5


def load(tag, fold):
    d = np.load(os.path.join(ARRAYS, '%s_fold%d.npz' % (tag, fold)), allow_pickle=True)
    t = d['timestamps'].astype(np.int64)
    if t.max() < 10 ** 9:
        t = t * 3600
    key = d['station_ids'].astype(np.int64) * 10 ** 11 + t
    return key, d['preds_mm'].astype(np.float64), d['targets_mm'].astype(np.float64)


def aligned_sample():
    """Concatenate all folds on the (station, hour) pairs common to every method."""
    preds = {name: [] for name, _ in METHODS}
    truth = []
    for fold in range(N_FOLDS):
        data = {name: load(tag, fold) for name, tag in METHODS}
        common = None
        for name, _ in METHODS:
            keys = set(data[name][0].tolist())
            common = keys if common is None else (common & keys)
        common = sorted(common)
        for name, _ in METHODS:
            key, p, y = data[name]
            pos = {k: i for i, k in enumerate(key.tolist())}
            sel = np.array([pos[c] for c in common])
            preds[name].append(p[sel])
            if name == METHODS[0][0]:
                truth.append(y[sel])
    return ({k: np.concatenate(v) for k, v in preds.items()}, np.concatenate(truth))


def contingency(y, p, thr):
    obs, fcst = y >= thr, p >= thr
    tp = int((obs & fcst).sum())
    fp = int((~obs & fcst).sum())
    fn = int((obs & ~fcst).sum())
    pod = tp / (tp + fn) if tp + fn else float('nan')
    far = fp / (tp + fp) if tp + fp else float('nan')
    csi = tp / (tp + fp + fn) if tp + fp + fn else float('nan')
    return pod, far, csi, tp, fn, fp


def main():
    preds, y = aligned_sample()
    rows = []
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

    for thr in THRESHOLDS:
        for name, _ in METHODS:
            pod, far, csi, tp, fn, fp = contingency(y, preds[name], thr)
            rows.append(dict(block='categorical', threshold=thr, method=name,
                             n=int((y >= thr).sum()), pod=pod, far=far, csi=csi,
                             hits=tp, misses=fn, false_alarms=fp))

    for thr in CONDITIONAL:
        sel = y >= thr
        obs_mean = y[sel].mean()
        for name, _ in METHODS:
            p = preds[name][sel]
            rows.append(dict(block='conditional', threshold=thr, method=name,
                             n=int(sel.sum()), observed_mean=obs_mean,
                             predicted_mean=p.mean(),
                             bias_pct=100 * (p.mean() - obs_mean) / obs_mean,
                             rmse=float(np.sqrt(((y[sel] - p) ** 2).mean())),
                             mae=float(np.abs(y[sel] - p).mean())))

    for name in ['Observed'] + [m for m, _ in METHODS]:
        s = y if name == 'Observed' else preds[name]
        rows.append(dict(block='tail', method=name, n=len(s),
                         p95=float(np.percentile(s, 95)),
                         p99=float(np.percentile(s, 99)),
                         p999=float(np.percentile(s, 99.9)),
                         maximum=float(s.max())))

    fields = ['block', 'threshold', 'method', 'n', 'pod', 'far', 'csi', 'hits',
              'misses', 'false_alarms', 'observed_mean', 'predicted_mean',
              'bias_pct', 'rmse', 'mae', 'p95', 'p99', 'p999', 'maximum']
    with open_out(OUT_CSV, encoding='utf-8', newline='') as fh:
        if fh is not None:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow(r)

    with open_out(OUT_MD, encoding="utf-8") as fh:
        if fh is not None:
            fh.write('# Heavy-rainfall and categorical metrics (K=5 pooled)\n\n')
            fh.write('All methods evaluated on the same %d held-out gauge-hours.\n'
                     'Hits, misses and false alarms are pooled across folds before '
                     'POD, FAR and CSI are formed.\n\n' % len(y))
            for thr in THRESHOLDS:
                n_obs = int((y >= thr).sum())
                fh.write('## Detection at %g mm/h (n observed = %d)\n\n' % (thr, n_obs))
                fh.write('| Method | POD | FAR | CSI |\n|---|---|---|---|\n')
                for name, _ in METHODS:
                    pod, far, csi, _, _, _ = contingency(y, preds[name], thr)
                    fh.write('| %s | %.3f | %.3f | %.3f |\n' % (name, pod, far, csi))
                fh.write('\n')
            for thr in CONDITIONAL:
                sel = y >= thr
                fh.write('## Conditional on observed >= %g mm/h (n = %d, observed mean = %.2f mm/h)\n\n'
                         % (thr, sel.sum(), y[sel].mean()))
                fh.write('| Method | Predicted mean | Bias (%) | RMSE | MAE |\n|---|---|---|---|---|\n')
                for name, _ in METHODS:
                    p = preds[name][sel]
                    fh.write('| %s | %.2f | %.1f | %.2f | %.2f |\n'
                             % (name, p.mean(), 100 * (p.mean() - y[sel].mean()) / y[sel].mean(),
                                np.sqrt(((y[sel] - p) ** 2).mean()), np.abs(y[sel] - p).mean()))
                fh.write('\n')
            fh.write('## Distribution tail\n\n')
            fh.write('| Series | p95 | p99 | p99.9 | Max |\n|---|---|---|---|---|\n')
            for name in ['Observed'] + [m for m, _ in METHODS]:
                s = y if name == 'Observed' else preds[name]
                fh.write('| %s | %.2f | %.2f | %.2f | %.2f |\n'
                         % (name, np.percentile(s, 95), np.percentile(s, 99),
                            np.percentile(s, 99.9), s.max()))

    write_table5(preds, y)


def write_table5(preds, y):
    """The paper-ready layout: one row per method, panels stacked in one sheet."""
    with open_out(OUT_TAB5, encoding='utf-8-sig', newline='') as fh:
        if fh is None:
            return
        w = csv.writer(fh)

        w.writerow(['Panel A. Detection skill (K=5 pooled)'])
        w.writerow(['', '>=1 mm/h (n=%d)' % int((y >= 1).sum()), '', '',
                    '>=5 mm/h (n=%d)' % int((y >= 5).sum()), '', '',
                    '>=10 mm/h (n=%d)' % int((y >= 10).sum()), '', ''])
        w.writerow(['Method'] + ['POD', 'FAR', 'CSI'] * 3)
        for name, _ in METHODS:
            row = [name]
            for thr in THRESHOLDS:
                pod, far, csi, _, _, _ = contingency(y, preds[name], thr)
                row += ['%.3f' % pod, '%.3f' % far, '%.3f' % csi]
            w.writerow(row)

        w.writerow([])
        w.writerow(['Panel B. Intensity conditional on observed rainfall (mm/h)'])
        w.writerow(['', 'observed >=5 mm/h (n=%d)' % int((y >= 5).sum()), '', '',
                    'observed >=10 mm/h (n=%d)' % int((y >= 10).sum()), '', ''])
        w.writerow(['Method', 'Mean', 'Bias (%)', 'RMSE', 'Mean', 'Bias (%)', 'RMSE'])
        obs = ['Observed']
        for thr in CONDITIONAL:
            obs += ['%.2f' % y[y >= thr].mean(), '', '']
        w.writerow(obs)
        for name, _ in METHODS:
            row = [name]
            for thr in CONDITIONAL:
                sel = y >= thr
                p = preds[name][sel]
                om = y[sel].mean()
                row += ['%.2f' % p.mean(), '%.1f' % (100 * (p.mean() - om) / om),
                        '%.2f' % np.sqrt(((y[sel] - p) ** 2).mean())]
            w.writerow(row)

        w.writerow([])
        w.writerow(['Panel C. Distribution tail (mm/h)'])
        w.writerow(['Series', 'p95', 'p99', 'p99.9', 'Max'])
        for name in ['Observed'] + [m for m, _ in METHODS]:
            s = y if name == 'Observed' else preds[name]
            w.writerow([name] + ['%.2f' % v for v in
                                 (np.percentile(s, 95), np.percentile(s, 99),
                                  np.percentile(s, 99.9), s.max())])


if __name__ == '__main__':
    main()
