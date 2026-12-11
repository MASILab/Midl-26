#!/usr/bin/env python3
"""Existing test results regrouped as Fitzpatrick I-IV vs V-VI (ITA > 10 vs <= 10),
at patient level and patch level. Reads the same files as aug_pipeline/stats.py and
changes no shared code: stats.load is called with its group() swapped, in memory and
for this process only, for one that splits at IV/V.

  patient level  median ITA of the patient's healthy test patches (breakdown.py rule)
  patch level    the patch's own ITA. Caveat: erythema lowers a patch's ITA, so diseased
                 patches lean towards the darker group.

Per level x metric (AUROC; mean per-patch Dice): group sizes, each arm's value for
I-IV, V-VI, overall and gap (I-IV minus V-VI), and Ours (last arm) minus each other
arm with the two bootstraps of stats.py: patch bootstrap (resample patches within
group) and patient-cluster bootstrap (resample patients within group; at patch level a
patient's patches in each group are separate clusters, as stats.cluster_weights does). B resamples, default_rng(0),
95% percentile CI, p = 2 min(#<=0 + 1, #>=0 + 1)/(B + 1), nominal. A group with fewer
than 2 patients is flagged: its cluster bootstrap cannot vary, so it is not reported.

  python final_paper/fst_regroup.py OUT          (OUT = run.sh output dir)
Writes OUT/fst_I-IV_vs_V-VI.md and prints it.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'aug_pipeline'))
import stats                                                                    # noqa: E402
from breakdown import test_patients                                             # noqa: E402
from stats import GROUPS, boot, cluster_weights, patch_weights, summarise       # noqa: E402

ROOT = '/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease'
DEFAULT_ARMS = ['none', 'scci_balanced_anylabel', 'try9_soft_dice_rmmd_balanced_anylabel']
# stats.Metric only knows the group keys '1-3' and '4-6'; here they MEAN I-IV and V-VI.
LIGHT, DARK = GROUPS
NAME = {LIGHT: 'I–IV', DARK: 'V–VI', 'overall': 'overall', 'gap': 'gap (I–IV − V–VI)'}


def regroup(f):
    return LIGHT if f in ('1', '2', '3', '4') else DARK


def f4(x):
    return '—' if x is None or not np.isfinite(x) else f'{x:.4f}'


def fp(p):
    return '—' if p is None else 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--arms', nargs='+', default=DEFAULT_ARMS)
    ap.add_argument('--metadata', default=f'{ROOT}/XXXX-34')
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--n_boot', type=int, default=10000)
    a = ap.parse_args()
    out = Path(a.out)
    ita, patients = test_patients(a.metadata)
    pf = {q: v['fitzpatrick'] for q, v in patients.items()}
    stats.group = regroup          # stats.load bins patients and patches with this
    metrics = stats.load(out, a.arms, a.root, ita, pf)
    ours = a.arms[-1]

    L = ['# Test results, Fitzpatrick I–IV vs V–VI', '',
         'I–IV = ITA > 10, V–VI = ITA ≤ 10 (Chardon 1991 bins). Patient level: median ITA of the '
         "patient's healthy test patches. Patch level: the patch's own ITA (erythema lowers ITA, so "
         f'diseased patches lean darker). Bootstraps as stats.py, B = {a.n_boot}, default_rng(0); '
         'nominal p.', '']
    for (level, name), M in sorted(metrics.items()):
        arms = [x for x in a.arms if x in M.vals]
        if ours not in arms:
            continue
        ones = np.ones((1, len(M.y)))
        full = {x: {s: float(v[0]) for s, v in M.stat(x, ones).items()} for x in arms}
        pb = boot(M, arms, lambda rng, b: patch_weights(M.grp, rng, b), a.n_boot)
        cb = boot(M, arms, lambda rng, b: cluster_weights(M.pid, M.grp, rng, b), a.n_boot)
        npat = {g: len(set(M.pid[M.grp == g])) for g in GROUPS}
        L += [f'## {name.upper()}, {level} level', '',
              '| group | patients | patients with erythema | items |', '|---|---:|---:|---:|']
        for g in GROUPS:
            L.append(f'| {NAME[g]} | {npat[g]} | {len(set(M.pid[(M.grp == g) & (M.y == 1)]))} | '
                     f'{int((M.grp == g).sum())} |')
        L += ['', '| arm | I–IV | V–VI | overall | gap |', '|---|---:|---:|---:|---:|']
        for x in arms:
            L.append(f'| {x} | ' + ' | '.join(f4(full[x][s]) for s in (LIGHT, DARK, 'overall', 'gap')) + ' |')
        L += ['', f'Δ = {ours} − arm', '', '| vs | subgroup | Δ | patch 95% CI | patch p | cluster 95% CI | cluster p |',
              '|---|---|---:|---|---|---|---|']
        for x in arms[:-1]:
            for s in (LIGHT, DARK, 'overall', 'gap'):
                d = full[ours][s] - full[x][s]
                p, c = summarise(pb[ours][s] - pb[x][s]), summarise(cb[ours][s] - cb[x][s])
                few = [NAME[g] for g in GROUPS if npat[g] < 2 and (s == g or s in ('gap',))]
                ci = lambda r: '—' if r['ci'][0] is None else f'[{r["ci"][0]:.4f}, {r["ci"][1]:.4f}]'
                cc, cp = (f'n/a: {", ".join(few)} has < 2 patients', '—') if few else (ci(c), fp(c['p']))
                L.append(f'| {x} | {NAME[s]} | {f4(d)} | {ci(p)} | {fp(p["p"])} | {cc} | {cp} |')
        L.append('')
    text = '\n'.join(L)
    (out / 'fst_I-IV_vs_V-VI.md').write_text(text)
    print(text)
    print('wrote', out / 'fst_I-IV_vs_V-VI.md')


if __name__ == '__main__':
    main()
