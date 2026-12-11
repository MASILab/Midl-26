#!/usr/bin/env python3
"""Fitzpatrick-stratified evaluation of every existing ResNet run.

Joins each run's test_predictions.csv (per-patch) with the per-patch ITA from
gvhd_ita/XXXX-34, assigns Fitzpatrick I-VI via the Chardon ITA boundaries,
groups 1-3 vs 4-6, and writes AUROC/AUPRC per group plus a summary markdown.

Validation: ITA distribution for the 3 patients with ISIC Fitzpatrick labels
(NIH-000007 I, NIH-000008 I, NIH-000013 IV).
"""
import csv
import glob
import json
import os

from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = '/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease'
ITA_CSV = '/XXXX-31/XXXX-11/XXXX-5/gvhd_ita/XXXX-34'
OUT_DIR = '/XXXX-31/XXXX-11/XXXX-5/comparison_midl/fitz_stratified'
GLOBS = ['/XXXX-31/XXXX-11/XXXX-5/comparison_midl/disease_resnet_aug20_*_256',
         '/XXXX-31/XXXX-11/XXXX-5/comparison_midl/seedchk_*']


def fitz_from_ita(ita):
    """Chardon ITA boundaries -> Fitzpatrick I-VI."""
    if ita > 55:
        return 'I'
    if ita > 41:
        return 'II'
    if ita > 26:
        return 'III'
    if ita > 10:
        return 'IV'
    if ita > -30:
        return 'V'
    return 'VI'


def group_of(fitz):
    return '1-3' if fitz in ('I', 'II', 'III') else '4-6'


def auroc(y, p):
    y, p = list(y), list(p)
    if len(set(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def main():
    ita_by_image = {}
    fitz_by_patient = {}
    for r in csv.DictReader(open(ITA_CSV)):
        ita_by_image[os.path.join(ROOT, r['image'])] = float(r['ita'])
        fitz_by_patient.setdefault(r['patient_id'], []).append(float(r['ita']))

    print('== ITA validation vs ISIC Fitzpatrick labels ==')
    for pat, labeled in [('NIH-000007', 'I'), ('NIH-000008', 'I'), ('NIH-000013', 'IV')]:
        v = fitz_by_patient.get(pat, [])
        if v:
            import statistics as st
            print(f'{pat} labeled {labeled}: n={len(v)} ITA mean {st.mean(v):.1f} '
                  f'range [{min(v):.1f},{max(v):.1f}] '
                  f'frac>26 (grp 1-3): {sum(1 for x in v if x > 26) / len(v):.2f}')

    os.makedirs(OUT_DIR, exist_ok=True)
    summary = []
    for d in sorted(sum([glob.glob(g) for g in GLOBS], [])):
        pcsv = os.path.join(d, 'test_predictions.csv')
        if not os.path.exists(pcsv):
            continue
        rows = list(csv.DictReader(open(pcsv)))
        joined = []
        nmiss = 0
        for r in rows:
            img = r['image']
            if not img.startswith('/'):
                img = os.path.join(ROOT, img)
            ita = ita_by_image.get(img)
            if ita is None:
                nmiss += 1
                continue
            joined.append((group_of(fitz_from_ita(ita)), int(r['true_label']),
                           float(r['prob_erythema']), fitz_from_ita(ita)))
        res = {'run': os.path.basename(d), 'n_test': len(rows),
               'n_unjoined': nmiss, 'groups': {}}
        for g in ('1-3', '4-6'):
            sub = [j for j in joined if j[0] == g]
            y = [j[1] for j in sub]
            p = [j[2] for j in sub]
            res['groups'][g] = {
                'n': len(sub),
                'pos': sum(y),
                'auroc': auroc(y, p),
                'auprc': (float(average_precision_score(y, p))
                          if len(set(y)) >= 2 else None),
            }
        # exact-type detail
        types = {}
        for f in ('I', 'II', 'III', 'IV', 'V', 'VI'):
            sub = [j for j in joined if j[3] == f]
            if sub:
                types[f] = {'n': len(sub),
                            'auroc': auroc([j[1] for j in sub],
                                           [j[2] for j in sub])}
        res['by_type'] = types
        with open(os.path.join(OUT_DIR, res['run'] + '.json'), 'w') as f:
            json.dump(res, f, indent=1)
        g13, g46 = res['groups']['1-3'], res['groups']['4-6']
        summary.append((res['run'], g13['n'], g13['auroc'], g46['n'], g46['auroc'],
                        res['n_unjoined']))

    lines = ['# Fitzpatrick-stratified ResNet eval (ITA-based, Chardon bounds)',
             '',
             'group 1-3 = ITA>26 (I/II/III), 4-6 = ITA<=26 (IV/V/VI)', '',
             '| run | n(1-3) | AUROC 1-3 | n(4-6) | AUROC 4-6 | unjoined |',
             '|---|---|---|---|---|---|']
    for run, n13, a13, n46, a46, nmiss in summary:
        lines.append(f'| {run} | {n13} | '
                     f'{a13 if a13 is None else round(a13, 4)} | {n46} | '
                     f'{a46 if a46 is None else round(a46, 4)} | {nmiss} |')
    with open(os.path.join(OUT_DIR, 'summary.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print()
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
