#!/usr/bin/env python3
"""ResNet AUROC per training seed and mean +- SD over seeds, per arm: overall / FST I-III /
FST IV-VI, on validation and test. Seeds = OUT/<arm>/resnet (seed 42, lib.sh) and
OUT/<arm>/resnet_seed<S> (resnet_seeds.sh). Same patient-level groups as the table
(median ITA of the patient's healthy patches IN THAT SPLIT; I-III = ITA > 28).

Compare arms by the mean over seeds, and choose between designs on validation, not test.
Validation caveat: it has few diseased dark-skin patients (its IV-VI AUROC may be undefined).

  python final_paper/seed_summary.py OUT ARM [ARM ...]
"""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from quick_ci import CUT, ROOT, auroc, norm


def light_map(metadata, split):
    rows = [r for r in csv.DictReader(open(metadata, newline='')) if r['split'] == split]
    healthy, allp = defaultdict(list), defaultdict(list)
    for r in rows:
        allp[r['patient_id']].append(float(r['ita']))
        if r['label'] == '0':
            healthy[r['patient_id']].append(float(r['ita']))
    med = {p: statistics.median(healthy[p] or allp[p]) for p in allp}
    return {r['image']: med[r['patient_id']] > CUT for r in rows}


def three(pred, light):
    P = [(light[norm(r['image'])], int(r['true_label']), float(r['prob_erythema']))
         for r in csv.DictReader(open(pred, newline=''))]
    out = []
    for keep in (lambda l: True, lambda l: l, lambda l: not l):
        q = [(y, s) for l, y, s in P if keep(l)]
        out.append(auroc(np.array([y for y, _ in q]), np.array([s for _, s in q])) if q else np.nan)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('arms', nargs='+')
    ap.add_argument('--metadata', default=f'{ROOT}/XXXX-34')
    a = ap.parse_args()
    lights = {s: light_map(a.metadata, s) for s in ('val', 'test')}
    f = lambda v: '   —  ' if not np.isfinite(v) else f'{v:.3f} '
    for split in ('val', 'test'):
        print(f'\n{split.upper()} AUROC   overall  I–III  IV–VI')
        for arm in a.arms:
            runs = sorted(Path(a.out, arm).glob('resnet*/'))
            res = {}
            for d in runs:
                p = d / f'{split}_predictions.csv'
                if p.exists():
                    res['42' if d.name == 'resnet' else d.name.replace('resnet_seed', '')] = three(p, lights[split])
            if not res:
                print(f'{arm}: no predictions')
                continue
            print(arm)
            for s, v in res.items():
                print(f'  seed {s:>3s}        ' + ' '.join(f(x) for x in v))
            M = np.array(list(res.values()), float)
            mean = [np.nanmean(c) if np.isfinite(c).any() else np.nan for c in M.T]
            sd = [np.nanstd(c, ddof=1) if np.isfinite(c).sum() > 1 else np.nan for c in M.T]
            print(f'  mean ± SD (n={len(res)}) ' + ' '.join(
                f'{m:.3f}±{s:.3f}' if np.isfinite(s) else f(m) for m, s in zip(mean, sd)))


if __name__ == '__main__':
    main()
