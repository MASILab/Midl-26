#!/usr/bin/env python3
"""Paired comparisons between arms on the test set, with sensitivity analyses.

Every arm is evaluated on the same test patches, so arms are compared PAIRED: each
resample is applied to both arms of a contrast. Metrics (same bins as breakdown.py):
  AUROC  ResNet test predictions, 1049 patches
  Dice   mean per-patch nnU-Net Dice, 342 erythema patches
for overall, F1-3, F4-6 and the gap (F1-3 minus F4-6), at patient-level bins (primary:
median ITA of the patient's healthy test patches) and patch-level bins.
Delta = metric(A) - metric(B); for the gap, Delta < 0 means A has the smaller gap.

Primary test: paired percentile bootstrap over test patches (Efron & Tibshirani 1993;
the bootstrap AUROC comparison of pROC, Robin et al. 2011), resampling patches within
each skin-tone group, B resamples, numpy default_rng(0). 95% CI = 2.5/97.5 percentiles
of Delta*; two-sided p = 2 * min(#(Delta* <= 0) + 1, #(Delta* >= 0) + 1) / (B + 1),
capped at 1 (the smallest alpha whose percentile interval excludes 0; +1 as in
Davison & Hinkley 1997). Resamples where a metric is undefined (no positive or no
negative patch) are dropped and counted. Holm (1979) adjustment over all contrasts in
one table (same metric, subgroup and binning).

Sensitivity analyses (they do not replace the primary test; reported unadjusted):
  cluster bootstrap  resample test PATIENTS with replacement within each tone group and
                     keep all their patches (Field & Welsh 2007). Patches of one patient
                     are correlated, so the patch bootstrap is optimistic; with 9 test
                     patients this one is very coarse.
  leave-one-patient-out  Delta recomputed with each test patient removed: range, and
                     how many removals flip its sign (or leave it undefined).
Neither covers training randomness (one training seed per arm).

Contrasts (only those whose two arms both have results):
  vs none         every arm vs `none`
  generator       <model>_S vs scci_S, same sampling S
  balanced/random X_balanced vs X_random
  donor label     X_balanced vs X_balanced_anylabel
  vs duplicates   X_balanced vs dup_balanced
  disease only    X_disease vs X_balanced; generator: <model>_disease vs scci_disease
  (X = scci and each model; scci_unlab = SCCI retrained with unlabeled patches,
  run_scci_unlab.sh, counts as a model, so generator includes scci_unlab_S vs scci_S)
  vs SCCI + unlab <model>_S vs scci_unlab_S (S incl. disease)
  swap factors    (run_swaps.sh) <model>_balanced_anylabel_ptd and <model>_balanced_healthy_pt
                  vs <model>_balanced_anylabel; <model>_balanced_anylabel_ptd vs _balanced_healthy_pt;
                  the same for <model>_random_ptd / _random_healthy_pt vs <model>_random;
                  each balanced swap arm vs its random counterpart
                  <model>_balanced_anylabel_pt vs _balanced_anylabel, vs _balanced_healthy_pt
                  (donor label), and _balanced_anylabel_ptd vs it (adding mu, same donors);
                  v2 arms (_balanced_anylabel_ptd_v2, _balanced_anylabel_pt_v2) vs
                  <model>_balanced_anylabel, vs each other, and each vs its v1 arm

Writes OUT/stats.{json,md}.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

from breakdown import fitz, group, rel, test_patients

GROUPS = ('1-3', '4-6')
SUBS = ('4-6', '1-3', 'overall', 'gap')
SUB_TITLE = {'4-6': 'F4–6', '1-3': 'F1–3', 'overall': 'overall', 'gap': 'gap (F1–3 − F4–6)'}
STRATS = ('balanced_anylabel', 'balanced', 'random')      # longest first for name matching


def contrasts(arms):
    gens = ['scci'] + sorted({m.group(1) for a in arms
                              for m in [re.fullmatch(r'(.+?)_(balanced_anylabel|balanced|random)', a)]
                              if m and m.group(1) not in ('scci', 'dup')})
    c = [('vs none', a, 'none') for a in arms if a != 'none']
    c += [('generator', f'{g}_{s}', f'scci_{s}') for g in gens[1:] for s in reversed(STRATS)]
    c += [('balanced/random', f'{g}_balanced', f'{g}_random') for g in gens]
    c += [('donor label', f'{g}_balanced', f'{g}_balanced_anylabel') for g in gens]
    c += [('vs duplicates', f'{g}_balanced', 'dup_balanced') for g in gens]
    c += [('disease only', f'{g}_disease', f'{g}_balanced') for g in gens]      # run_disease.sh
    c += [(q, f'{g}_{x}', f'{g}_{y}') for g in gens for q, x, y in (            # run_swaps.sh
        ('P/T/mu swaps', 'balanced_anylabel_ptd', 'balanced_anylabel'),
        ('P/T swaps, healthy donors', 'balanced_healthy_pt', 'balanced_anylabel'),
        ('adding mu swaps', 'balanced_anylabel_ptd', 'balanced_healthy_pt'),
        ('P/T/mu swaps', 'random_ptd', 'random'),
        ('P/T swaps, healthy donors', 'random_healthy_pt', 'random'),
        ('adding mu swaps', 'random_ptd', 'random_healthy_pt'),
        ('balanced/random', 'balanced_anylabel_ptd', 'random_ptd'),
        ('balanced/random', 'balanced_healthy_pt', 'random_healthy_pt'),
        ('P/T/mu swaps v2', 'balanced_anylabel_ptd_v2', 'balanced_anylabel'),
        ('P/T swaps, any-label donors', 'balanced_anylabel_pt', 'balanced_anylabel'),
        ('donor label (P/T swaps)', 'balanced_anylabel_pt', 'balanced_healthy_pt'),
        ('adding mu swaps, same donors', 'balanced_anylabel_ptd', 'balanced_anylabel_pt'),
        ('P/T swaps v2', 'balanced_anylabel_pt_v2', 'balanced_anylabel'),
        ('adding mu swaps v2', 'balanced_anylabel_ptd_v2', 'balanced_anylabel_pt_v2'),
        ('v2 vs v1', 'balanced_anylabel_ptd_v2', 'balanced_anylabel_ptd'),
        ('v2 vs v1', 'balanced_anylabel_pt_v2', 'balanced_anylabel_pt'))]
    c += [('generator', f'{g}_disease', 'scci_disease') for g in gens[1:]]
    c += [('vs SCCI + unlab', f'{g}_{s}', f'scci_unlab_{s}') for g in gens[1:] if g != 'scci_unlab'
          for s in list(reversed(STRATS)) + ['disease']]                         # run_scci_unlab.sh
    for a in arms:                                   # run_blend.sh arms: <base>_blend<lambda>
        m = re.fullmatch(r'(.+)_blend([0-9.]+)', a)
        if m:
            c.append(('blend vs full swap', a, m.group(1)))
            g = re.fullmatch(r'(.+?)_(balanced_anylabel|balanced|random)', m.group(1))
            if g and g.group(1) != 'scci':
                c.append(('generator (same lambda)', a, f'scci_{g.group(2)}_blend{m.group(2)}'))
    return [x for x in c if x[1] in arms and x[2] in arms]


def auc_w(y, s, W):
    """AUROC for each row of weights W (b, n): P(score_pos > score_neg) + 0.5 P(tie),
    each patch counted W times. Equals the ordinary AUROC when W is all ones."""
    o = np.argsort(s, kind='stable')
    s, y, W = s[o], y[o], W[:, o]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])          # tie blocks
    neg = np.add.reduceat(W * (y == 0), starts, axis=1)
    pos = np.add.reduceat(W * (y == 1), starts, axis=1)
    below = np.cumsum(neg, axis=1) - neg
    num = (pos * (below + 0.5 * neg)).sum(1)
    den = pos.sum(1) * neg.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / den, np.nan)


def mean_w(x, W):
    n = W.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(n > 0, W @ x / n, np.nan)


class Metric:
    """One metric on one item set: values per arm, labels, patients, tone groups."""

    def __init__(self, name, vals, y, pid, grp):
        self.name, self.vals, self.y, self.pid, self.grp = name, vals, y, pid, grp

    def stat(self, arm, W):
        """{sub: (b,) array} for weight rows W (b, n)."""
        out = {}
        for sub in ('overall',) + GROUPS:
            m = np.ones(len(self.y), bool) if sub == 'overall' else self.grp == sub
            if self.name == 'auroc':
                out[sub] = auc_w(self.y[m], self.vals[arm][m], W[:, m])
            else:
                out[sub] = mean_w(self.vals[arm][m], W[:, m])
        out['gap'] = out['1-3'] - out['4-6']
        return out


def patch_weights(grp, rng, b):
    W = np.zeros((b, len(grp)))
    for g in GROUPS:
        idx = np.flatnonzero(grp == g)
        if len(idx):
            W[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=b)
    return W


def cluster_weights(pid, grp, rng, b):
    """Resample patients within each tone group. The cluster is a patient's patches IN
    that group: at patch level a patient can have patches in both groups, and each
    group's draw sets only its own patches (identical to per-patient clusters at patient
    level, where a patient is in one group)."""
    W = np.zeros((b, len(pid)))
    for g in GROUPS:
        pts = sorted(set(pid[grp == g]))
        if not pts:
            continue
        c = rng.multinomial(len(pts), np.full(len(pts), 1 / len(pts)), size=b)
        for j, q in enumerate(pts):
            W[:, (pid == q) & (grp == g)] = c[:, [j]]
    return W


def boot(metric, arms, make_w, n_boot, chunk=500):
    """{arm: {sub: (n_boot,) array}}, the same resamples for every arm."""
    rng = np.random.default_rng(0)
    res = {a: {s: [] for s in SUBS} for a in arms}
    for start in range(0, n_boot, chunk):
        W = make_w(rng, min(chunk, n_boot - start))
        for a in arms:
            for s, v in metric.stat(a, W).items():
                res[a][s].append(v)
    return {a: {s: np.concatenate(v) for s, v in d.items()} for a, d in res.items()}


def summarise(d):
    d = d[np.isfinite(d)]
    if not len(d):
        return {'ci': [None, None], 'p': None, 'n_valid': 0}
    p = min(1.0, 2 * min((d <= 0).sum() + 1, (d >= 0).sum() + 1) / (len(d) + 1))
    return {'ci': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], 'p': float(p),
            'n_valid': int(len(d))}


def holm(ps):
    idx = [i for i, p in enumerate(ps) if p is not None]
    out, run = [None] * len(ps), 0.0
    for r, i in enumerate(sorted(idx, key=lambda i: ps[i])):
        run = max(run, min(1.0, (len(idx) - r) * ps[i]))
        out[i] = run
    return out


def load(out, arms, root, ita, pf):
    """Classification and segmentation Metric objects at both binnings."""
    cls, seg = {}, {}
    for arm in arms:
        pred = out / arm / 'resnet' / 'test_predictions.csv'
        if pred.exists():
            cls[arm] = {rel(r['image'], root): (r['patient_id'], int(r['true_label']), float(r['prob_erythema']))
                        for r in csv.DictReader(open(pred, newline=''))}
        dj = out / arm / 'dice.json'
        if dj.exists():
            img = {r['case_id']: r['image'] for r in csv.DictReader(
                open(out / arm / 'nnUNet' / 'raw' / 'Dataset600_GVHD' / 'case_mapping.csv', newline=''))}
            seg[arm] = {rel(img[e['case_id']], root): (e['patient_id'], 1, float(e['dice']))
                        for e in json.load(open(dj))['per_patch']}
    metrics = {}
    for name, data in (('auroc', cls), ('dice', seg)):
        if not data:
            continue
        images = sorted(next(iter(data.values())))
        for arm, d in data.items():
            if sorted(d) != images:
                sys.exit(f'{arm}: {name} test items differ from the other arms')
        if any(i not in ita for i in images):
            sys.exit(f'{name}: test items do not match the metadata test set')
        first = next(iter(data.values()))
        pid = np.array([first[i][0] for i in images])
        y = np.array([first[i][1] for i in images])
        vals = {a: np.array([d[i][2] for i in images]) for a, d in data.items()}
        for level in ('patient', 'patch'):
            grp = np.array([group(pf[q]) if level == 'patient' else group(fitz(ita[i]))
                            for q, i in zip(pid, images)])
            metrics[(level, name)] = Metric(name, vals, y, pid, grp)
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--metadata', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--n_boot', type=int, default=10000)
    a = ap.parse_args()
    out = Path(a.out)
    ita, patients = test_patients(a.metadata)
    pf = {q: v['fitzpatrick'] for q, v in patients.items()}
    arms = sorted(d.name for d in out.iterdir()
                  if (d / 'dice.json').exists() or (d / 'resnet' / 'test_predictions.csv').exists())
    metrics = load(out, arms, a.root, ita, pf)

    res = {'n_boot': a.n_boot, 'tables': []}
    for (level, name), M in metrics.items():
        marms = sorted(M.vals)
        C = contrasts(marms)
        if not C:
            continue
        ones = np.ones((1, len(M.y)))
        full = {arm: {s: float(v[0]) for s, v in M.stat(arm, ones).items()} for arm in marms}
        pb = boot(M, marms, lambda rng, b: patch_weights(M.grp, rng, b), a.n_boot)
        cb = boot(M, marms, lambda rng, b: cluster_weights(M.pid, M.grp, rng, b), a.n_boot)
        lopo = {}
        for q in sorted(set(M.pid)):
            W = ones * (M.pid != q)
            lopo[q] = {arm: {s: float(v[0]) for s, v in M.stat(arm, W).items()} for arm in marms}
        groups = {g: {'patients': len(set(M.pid[M.grp == g])),
                      'diseased_patients': len(set(M.pid[(M.grp == g) & (M.y == 1)])),
                      'items': int((M.grp == g).sum())} for g in GROUPS}
        for sub in SUBS:
            rows = []
            for question, A, B in C:
                delta = full[A][sub] - full[B][sub]
                lo = [v[A][sub] - v[B][sub] for v in lopo.values()]
                flips = sum(1 for x in lo if not np.isfinite(x) or np.sign(x) != np.sign(delta))
                fin = [x for x in lo if np.isfinite(x)]
                rows.append({'question': question, 'A': A, 'B': B,
                             'A_value': full[A][sub], 'B_value': full[B][sub], 'delta': delta,
                             'patch_bootstrap': summarise(pb[A][sub] - pb[B][sub]),
                             'cluster_bootstrap': summarise(cb[A][sub] - cb[B][sub]),
                             'lopo_range': [min(fin), max(fin)] if fin else [None, None],
                             'lopo_sign_flips': flips, 'lopo_n': len(lo),
                             'lopo': {q: x for q, x in zip(lopo, lo)}})
            for r, h in zip(rows, holm([r['patch_bootstrap']['p'] for r in rows])):
                r['patch_bootstrap']['p_holm'] = h
            res['tables'].append({'level': level, 'metric': name, 'subgroup': sub,
                                  'groups': groups, 'rows': rows})
    (out / 'stats.json').write_text(json.dumps(res, indent=1, default=float))

    # ------------------------------------------------------------ markdown
    f = lambda x, k=4: '—' if x is None or not np.isfinite(x) else f'{x:+.{k}f}'
    v4 = lambda x: '—' if x is None or not np.isfinite(x) else f'{x:.4f}'
    fp = lambda p: '—' if p is None else ('<0.001' if p < 0.001 else f'{p:.3f}')
    ci = lambda c: '—' if c[0] is None else f'[{c[0]:+.4f}, {c[1]:+.4f}]'
    L = ['# Paired arm comparisons (test set)', '',
         f'Δ = metric(A) − metric(B), same test patches. Primary: paired patch bootstrap '
         f'stratified by tone group ({a.n_boot} resamples), percentile 95% CI, two-sided p, Holm '
         'over the rows of each table. Sensitivity: patient cluster bootstrap (CI, p) and '
         'leave-one-patient-out (LOPO range of Δ; flips = removals that change its sign or '
         'leave it undefined). Gap rows: Δ < 0 means A has the smaller F1–3 − F4–6 gap. '
         'AUROC = ResNet; Dice = mean per-patch nnU-Net Dice. None of this covers training '
         'randomness (one seed per arm). See stats.py for methods and references.']
    for level in ('patient', 'patch'):
        L += ['', f'## {level.capitalize()}-level skin-tone bins' + (' (primary)' if level == 'patient' else '')]
        for t in res['tables']:
            if t['level'] != level:
                continue
            g = t['groups']
            L += ['', f"### {t['metric'].upper() if t['metric'] == 'auroc' else 'Dice'} — {SUB_TITLE[t['subgroup']]}", '',
                  f"Test {t['metric'] == 'auroc' and 'patches' or 'erythema patches'}: "
                  + '; '.join(f"F{k}: {v['items']} from {v['patients']} patients "
                              f"({v['diseased_patients']} with erythema)" for k, v in g.items()), '',
                  '| question | A | B | value A | value B | Δ | 95% CI | p | p Holm | cluster CI | cluster p | LOPO Δ range | flips |',
                  '|---|---|---|---:|---:|---:|---|---:|---:|---|---:|---|---:|']
            for r in t['rows']:
                pbs, cbs = r['patch_bootstrap'], r['cluster_bootstrap']
                lr = r['lopo_range']
                L.append(f"| {r['question']} | {r['A']} | {r['B']} | {v4(r['A_value'])} | {v4(r['B_value'])} | "
                         f"{f(r['delta'])} | {ci(pbs['ci'])} | {fp(pbs['p'])} | {fp(pbs['p_holm'])} | "
                         f"{ci(cbs['ci'])} | {fp(cbs['p'])} | "
                         f"{'—' if lr[0] is None else f'{lr[0]:+.4f} to {lr[1]:+.4f}'} | "
                         f"{r['lopo_sign_flips']}/{r['lopo_n']} |")
    (out / 'stats.md').write_text('\n'.join(L) + '\n')
    print('wrote', out / 'stats.md', 'and', out / 'stats.json')


if __name__ == '__main__':
    main()
