#!/usr/bin/env python3
"""Test-set ITA / Fitzpatrick breakdown for every arm in OUT (classification AUROC +
segmentation Dice), in the layout of XXXX-5's docs/ita_fitzpatrick_breakdown.md.

ITA bins (Chardon et al. 1991; Del Bino & Bernerd 2013), used as a Fitzpatrick proxy:
  I >55, II 41-55, III 28-41, IV 10-28, V -30-10, VI <-30;  groups I-III = ITA > 28.
  patch-level bin   : the patch's own ITA (metadata `ita`)
  patient-level bin : median ITA of the patient's healthy test patches (fallback: all)
95% CIs: percentile bootstrap over patches, 1000 resamples, numpy default_rng(0) per
CI (reproduces the existing report's CIs exactly).

Reads OUT/<arm>/resnet/test_predictions.csv, OUT/<arm>/dice.json and
OUT/<arm>/nnUNet/raw/Dataset600_GVHD/case_mapping.csv; writes OUT/breakdown.{json,md}.
"""
import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

FITZ = ('1', '2', '3', '4', '5', '6')
ROMAN = dict(zip(FITZ, ('I', 'II', 'III', 'IV', 'V', 'VI')))
GROUPS = ('1-3', '4-6')


def fitz(v):
    return '1' if v > 55 else '2' if v > 41 else '3' if v > 28 else '4' if v > 10 else '5' if v > -30 else '6'


def group(f):
    return '1-3' if f in ('1', '2', '3') else '4-6'


def r4(x):
    return None if x is None else round(float(x), 4)


def auroc_block(y, p, n_boot=1000):
    from sklearn.metrics import average_precision_score, roc_auc_score   # only needed here
    y, p = np.asarray(y, int), np.asarray(p, float)
    out = {'n': int(len(y)), 'pos': int(y.sum()), 'auroc': None, 'auprc': None, 'auroc_ci': [None, None]}
    if len(np.unique(y)) < 2:
        return out
    out['auroc'], out['auprc'] = r4(roc_auc_score(y, p)), r4(average_precision_score(y, p))
    rng, v = np.random.default_rng(0), []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            v.append(roc_auc_score(y[i], p[i]))
    out['auroc_ci'] = [r4(np.percentile(v, 2.5)), r4(np.percentile(v, 97.5))]
    return out


def mean_block(x, n_boot=1000):
    x = np.asarray(x, float)
    if not len(x):
        return {'n': 0, 'mean': None, 'ci': [None, None]}
    rng = np.random.default_rng(0)
    v = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)]
    return {'n': len(x), 'mean': r4(x.mean()), 'ci': [r4(np.percentile(v, 2.5)), r4(np.percentile(v, 97.5))]}


def rel(p, root):
    p = str(p)
    return p[len(root) + 1:] if p.startswith(root + '/') else p


def test_patients(metadata):
    """Test-set patch ITA {image: ita} and patient bins {patient: {..., 'fitzpatrick'}}."""
    test = [r for r in csv.DictReader(open(metadata, newline='')) if r['split'] == 'test']
    ita = {r['image']: float(r['ita']) for r in test}
    per = defaultdict(lambda: {'h': [], 'a': [], 'n': 0, 'pos': 0})
    for r in test:
        b = per[r['patient_id']]
        b['a'].append(float(r['ita'])); b['n'] += 1
        if r['label'] == '0':
            b['h'].append(float(r['ita']))
        else:
            b['pos'] += 1
    patients = {}
    for pid, b in per.items():
        med = statistics.median(b['h'] or b['a'])
        patients[pid] = {'healthy_median_ita': round(med, 2), 'fitzpatrick': fitz(med),
                         'n_test': b['n'], 'n_pos': b['pos']}
    return ita, patients


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True, help='pipeline output dir (one subdir per arm)')
    ap.add_argument('--metadata', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--arms', nargs='+', help='arm order (default: every subdir with results)')
    a = ap.parse_args()
    out = Path(a.out)

    ita, patients = test_patients(a.metadata)
    pf = {p: v['fitzpatrick'] for p, v in patients.items()}

    arms = a.arms or sorted(d.name for d in out.iterdir() if (d / 'dice.json').exists()
                            or (d / 'resnet' / 'test_predictions.csv').exists())
    res = {'test_patients': patients, 'classification': {}, 'segmentation': {}}
    for arm in arms:
        pred = out / arm / 'resnet' / 'test_predictions.csv'
        if pred.exists():
            rows = [(rel(r['image'], a.root), r['patient_id'], int(r['true_label']), float(r['prob_erythema']))
                    for r in csv.DictReader(open(pred, newline=''))]
            if any(r[0] not in ita for r in rows):
                sys.exit(f'{arm}: test predictions do not match the metadata test set')
            y, p = [r[2] for r in rows], [r[3] for r in rows]
            pfz, qfz = [fitz(ita[r[0]]) for r in rows], [pf[r[1]] for r in rows]
            sub = lambda keys, ok: auroc_block([y[i] for i, k in enumerate(keys) if ok(k)],
                                               [p[i] for i, k in enumerate(keys) if ok(k)])
            res['classification'][arm] = {
                'overall': auroc_block(y, p),
                'by_patch_ita': {f: sub(pfz, lambda k, f=f: k == f) for f in FITZ},
                'by_patch_group': {g: sub(pfz, lambda k, g=g: group(k) == g) for g in GROUPS},
                'by_patient_ita': {f: sub(qfz, lambda k, f=f: k == f) for f in FITZ},
                'by_patient_group': {g: sub(qfz, lambda k, g=g: group(k) == g) for g in GROUPS}}
        dj = out / arm / 'dice.json'
        if dj.exists():
            d = json.load(open(dj))
            img = {r['case_id']: r['image'] for r in csv.DictReader(open(out / arm / 'nnUNet' / 'raw' / 'Dataset600_GVHD' / 'case_mapping.csv'))}
            pp = d['per_patch']
            dice = [e['dice'] for e in pp]
            pfz = [fitz(ita[img[e['case_id']]]) for e in pp]
            qfz = [pf[e['patient_id']] for e in pp]
            micro = {k: r4(v) for k, v in sorted(d['per_patient_micro'].items())}
            res['segmentation'][arm] = {
                'overall_mean_dice': r4(np.mean(dice)), 'n': len(pp),
                'by_patch_ita': {f: mean_block([x for x, k in zip(dice, pfz) if k == f]) for f in FITZ},
                'by_patch_group': {g: mean_block([x for x, k in zip(dice, pfz) if group(k) == g]) for g in GROUPS},
                'by_patient_ita': {f: mean_block([x for x, k in zip(dice, qfz) if k == f]) for f in FITZ},
                'patient_micro': micro,
                'by_patient_group': {g: {'mean_patient_dice': r4(np.mean(v)) if v else None, 'n_patients': len(v)}
                                     for g in GROUPS
                                     for v in [[m for q, m in micro.items() if group(pf[q]) == g]]}}
    (out / 'breakdown.json').write_text(json.dumps(res, indent=1))

    # ------------------------------------------------------------ markdown
    f4 = lambda x: '—' if x is None else f'{x:.4f}'
    ci = lambda b, k: '—' if b[k] is None else f"{b[k]:.4f} [{f4(b['auroc_ci'][0] if 'auroc_ci' in b else b['ci'][0])}, {f4(b['auroc_ci'][1] if 'auroc_ci' in b else b['ci'][1])}]"
    C, S = res['classification'], res['segmentation']
    L = ['# Test-set ITA / Fitzpatrick breakdown', '',
         'ITA bins (Chardon 1991; Del Bino & Bernerd 2013): I >55, II 41–55, III 28–41, IV 10–28, '
         'V −30–10, VI <−30; F1–3 = ITA > 28. Patch bin = patch ITA; patient bin = median ITA of the '
         "patient's healthy test patches. 95% bootstrap CIs in brackets.", '',
         '## Test patients', '', '| patient | healthy median ITA | F | patches | positive |', '|---|---:|---:|---:|---:|']
    for q in sorted(patients, key=lambda q: (patients[q]['fitzpatrick'], q)):
        v = patients[q]
        L.append(f"| {q} | {v['healthy_median_ita']:.1f} | {ROMAN[v['fitzpatrick']]} | {v['n_test']} | {v['n_pos']} |")
    if C:
        for lvl, title in (('patch', 'patch-level ITA bins'), ('patient', 'patient-level bins (healthy-patch median)')):
            L += ['', f'## Classification AUROC — F1–3 vs F4–6, {title}', '',
                  '| arm | overall | F1–3 | F4–6 | gap (pt) |', '|---|---:|---:|---:|---:|']
            for k, v in C.items():
                g = v[f'by_{lvl}_group']
                gap = '—' if None in (g['1-3']['auroc'], g['4-6']['auroc']) else f"{round(100 * (g['1-3']['auroc'] - g['4-6']['auroc']) + 1e-9, 1):.1f}"
                L.append(f"| {k} | {ci(v['overall'], 'auroc')} | {ci(g['1-3'], 'auroc')} | {ci(g['4-6'], 'auroc')} | {gap} |")
            any_arm = next(iter(C.values()))[f'by_{lvl}_ita']
            L += ['', f'Per Fitzpatrick, {title}:', '',
                  '| arm | ' + ' | '.join(f"F{f} (n{any_arm[f]['n']}, +{any_arm[f]['pos']})" for f in FITZ) + ' |',
                  '|---|' + '---:|' * 6]
            for k, v in C.items():
                L.append(f'| {k} | ' + ' | '.join(f4(v[f'by_{lvl}_ita'][f]['auroc']) for f in FITZ) + ' |')
    if S:
        L += ['', '## Segmentation mean patch Dice — F1–3 vs F4–6, patch-level ITA bins', '',
              '| arm | overall | F1–3 | F4–6 | gap |', '|---|---:|---:|---:|---:|']
        for k, v in S.items():
            g = v['by_patch_group']
            gap = '—' if None in (g['1-3']['mean'], g['4-6']['mean']) else f4(g['1-3']['mean'] - g['4-6']['mean'])
            L.append(f"| {k} | {f4(v['overall_mean_dice'])} | {ci(g['1-3'], 'mean')} | {ci(g['4-6'], 'mean')} | {gap} |")
        L += ['', '## Segmentation — patient-level bins (mean of patient-micro Dice)', '',
              '| arm | F1–3 | F4–6 | gap |', '|---|---:|---:|---:|']
        for k, v in S.items():
            g = v['by_patient_group']
            a13, a46 = g['1-3']['mean_patient_dice'], g['4-6']['mean_patient_dice']
            gap = '—' if None in (a13, a46) else f4(a13 - a46)
            L.append(f"| {k} | {f4(a13)} ({g['1-3']['n_patients']} pts) | {f4(a46)} ({g['4-6']['n_patients']} pts) | {gap} |")
        for key, title in (('by_patch_ita', 'patch-level ITA bins'), ('by_patient_ita', 'patient-level bins')):
            any_arm = next(iter(S.values()))[key]
            L += ['', f'Per Fitzpatrick (mean patch Dice), {title}:', '',
                  '| arm | ' + ' | '.join(f"F{f} (n{any_arm[f]['n']})" for f in FITZ) + ' |', '|---|' + '---:|' * 6]
            for k, v in S.items():
                L.append(f'| {k} | ' + ' | '.join(f4(v[key][f]['mean']) for f in FITZ) + ' |')
        pids = sorted(next(iter(S.values()))['patient_micro'], key=lambda q: (pf[q], q))
        L += ['', '## Per-patient micro Dice', '', '| patient | F | ' + ' | '.join(S) + ' |',
              '|---|---:|' + '---:|' * len(S)]
        for q in pids:
            L.append(f'| {q} | {ROMAN[pf[q]]} | ' + ' | '.join(f4(S[k]['patient_micro'].get(q)) for k in S) + ' |')
    (out / 'breakdown.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
    print('wrote', out / 'breakdown.md', 'and', out / 'breakdown.json')


if __name__ == '__main__':
    main()
