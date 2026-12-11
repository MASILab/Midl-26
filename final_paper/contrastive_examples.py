#!/usr/bin/env python3
"""Patches to fill the disease / pigmentation contrastive-learning diagram (try9 rules).

Pairs follow the losses in try9/utils.py (train split by default, where they act):
  disease   (disease_contrastive)  anchor diseased; positive = another diseased patch
            with |coverage difference| <= 0.20 (another patient preferred, for the
            figure); negatives = healthy patches (one light, one mid, one dark tone).
  pig       (pig_contrastive, positives='healthy')  anchor = any patch (a diseased one,
            as in the figure); positive = a HEALTHY patch of the same set_id (same
            patient & body site); negatives = patches of OTHER patients (one diseased,
            one lighter and one darker healthy patch).
Diseased patches are the obviously red ones (lesion a* minus surrounding a*, as in
try9_recon_examples.py). Lesions outlined. --n alternative sets of each, to choose from.

Out: disease/NN_{anchor,positive,neg1,neg2,neg3}.png, pig/NN_{...}.png, grid.png and
sets.csv in each.

  python final_paper/contrastive_examples.py
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from try9_recon_examples import ROOT, W, grid, load, load_mask, redness, save_png, write_csv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--metadata', default=f'{ROOT}/XXXX-34')
    ap.add_argument('--split', default='train')
    ap.add_argument('--out', default=f'{W}/final_paper/contrastive_examples')
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--lesion_frac', type=float, nargs=2, default=[0.05, 0.6])
    ap.add_argument('--coverage_tol', type=float, default=0.20, help='as disease_contrastive')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    P = lambda r, k='image': Path(a.root) / r[k]

    meta = [r for r in csv.DictReader(open(a.metadata, newline='')) if r['split'] == a.split]
    lo, hi = a.lesion_frac
    dis = [r for r in meta if r['label'] == '1' and lo <= float(r['erythema_fraction']) <= hi]
    hea = [r for r in meta if r['label'] == '0' and np.isfinite(float(r['ita'] or 'nan'))]
    for r in dis:
        r['redness'] = redness(P(r), load_mask(P(r, 'mask')))
    dis.sort(key=lambda r: -r['redness'])
    red = dis[:max(4 * a.n, 1)]                        # the reddest, to draw from
    hea.sort(key=lambda r: -float(r['ita']))           # light -> dark
    light, mid, dark = np.array_split(np.arange(len(hea)), 3)
    print(f'{a.split}: {len(dis)} diseased, {len(hea)} healthy; anchors from the {len(red)} reddest '
          f'(red a* contrast {red[-1]["redness"]:.1f}-{red[0]["redness"]:.1f})')
    one = lambda idx: hea[int(rng.choice(idx))]

    # anchors: reddest, one per patient first
    anchors, seen = [], set()
    for r in red:
        if r['patient_id'] not in seen:
            anchors.append(r)
            seen.add(r['patient_id'])
    anchors += [r for r in red if r not in anchors]

    sets = {'disease': [], 'pig': []}
    for anc in anchors:
        if len(sets['disease']) < a.n:
            cov = float(anc['erythema_fraction'])
            ok = [r for r in red if r is not anc and abs(float(r['erythema_fraction']) - cov) <= a.coverage_tol]
            other = [r for r in ok if r['patient_id'] != anc['patient_id']]
            if ok:
                pos = (other or ok)[0]
                sets['disease'].append({'anchor': anc, 'positive': pos,
                                        'neg1': one(light), 'neg2': one(mid), 'neg3': one(dark),
                                        'note': 'positive from another patient' if other else 'positive same patient'})
        if len(sets['pig']) < a.n:
            same = [r for r in meta if r['set_id'] == anc['set_id'] and r['label'] == '0']
            others = [r for r in red if r['patient_id'] != anc['patient_id']]
            if same and others:
                hl = [i for i in light if hea[i]['patient_id'] != anc['patient_id']]
                hd = [i for i in dark if hea[i]['patient_id'] != anc['patient_id']]
                sets['pig'].append({'anchor': anc, 'positive': same[int(rng.integers(len(same)))],
                                    'neg1': others[int(rng.integers(len(others)))],
                                    'neg2': one(hl), 'neg3': one(hd), 'note': ''})

    titles = ['anchor', 'positive', 'neg1', 'neg2', 'neg3']
    for kind, rows in sets.items():
        out = Path(a.out) / kind
        out.mkdir(parents=True, exist_ok=True)
        imgs, masks, csv_rows = [], [], []
        for i, s in enumerate(rows, 1):
            row_i, row_m = [], []
            for t in titles:
                r = s[t]
                x, m = load(P(r)), (load_mask(P(r, 'mask')) if r['label'] == '1' else None)
                save_png(out / f'{i:02d}_{t}.png', x, m)
                row_i.append(x)
                row_m.append(m)
            imgs.append(row_i)
            masks.append(row_m)
            csv_rows.append({'n': i, 'note': s['note'], **{f'{t}_{k}': s[t][k] for t in titles
                             for k in ('image', 'patient_id', 'set_id', 'label', 'ita', 'erythema_fraction')}})
        if not rows:
            print(f'{kind}: no sets found')
            continue
        write_csv(out / 'sets.csv', csv_rows)
        names = (['diseased anchor', 'also diseased', 'healthy (light)', 'healthy (mid)', 'healthy (dark)']
                 if kind == 'disease' else
                 ['anchor', 'healthy, same set', 'other patient (diseased)', 'other patient (light)',
                  'other patient (dark)'])
        grid(out / 'grid.png', imgs, names, masks)
        print(f'{kind}: {len(rows)} sets -> {out}')


if __name__ == '__main__':
    main()
