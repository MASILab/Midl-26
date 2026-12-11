#!/usr/bin/env python3
"""How much one augmentation arm improves on No Augmentation: AUROC (ResNet) and mean
per-patch Dice (nnU-Net), overall / F I-III / F IV-VI / gap, with the paper's test.

  python final_paper/arm_vs_none.py --out OUT --metadata ROOT/XXXX-34 --root ROOT \
      [--arm try9_soft_dice_rmmd_balanced_anylabel] [--ref none] [--n_boot 10000] [--level patient]

Same test and code as aug_pipeline/stats.py (its functions are imported, not copied):
  primary  paired percentile bootstrap over test patches, resampled within each skin-tone
           group, B resamples, numpy default_rng(0); Delta = arm - ref; 95% CI = 2.5/97.5
           percentiles of Delta*; two-sided p = 2 min(#Delta*<=0 + 1, #Delta*>=0 + 1)/(B+1).
           The resamples depend only on the patches' groups, not on which arms are loaded,
           so Delta, CI and p equal the 'vs none' row of stats.json (unadjusted p, which
           decides the table marks).
  sensitivity  patient cluster bootstrap (CI, p) and leave-one-patient-out range of Delta.
Bins: --level patient (default, the paper's) = median ITA of the patient's healthy test
patches > 28 -> I-III; --level patch = each patch's own ITA.
Also writes OUT/<arm>_vs_<ref>.csv (full precision).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'aug_pipeline'))
from breakdown import test_patients                                         # noqa: E402
from stats import GROUPS, SUBS, boot, cluster_weights, load, patch_weights, summarise  # noqa: E402

ROOT = '/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease'
OUT = '/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/gvhd_augmentation'
LABEL = {'overall': 'Overall', '1-3': 'F I-III', '4-6': 'F IV-VI', 'gap': 'gap (I-III - IV-VI)'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--metadata', default=None, help='default ROOT/XXXX-34')
    ap.add_argument('--arm', default='try9_soft_dice_rmmd_balanced_anylabel')
    ap.add_argument('--ref', default='none')
    ap.add_argument('--n_boot', type=int, default=10000)
    ap.add_argument('--level', choices=('patient', 'patch'), default='patient')
    a = ap.parse_args()
    out = Path(a.out)
    ita, patients = test_patients(a.metadata or str(Path(a.root) / 'XXXX-34'))
    pf = {q: v['fitzpatrick'] for q, v in patients.items()}
    for arm in (a.arm, a.ref):
        if not (out / arm).is_dir():
            sys.exit(f'no arm directory {out / arm}')
    metrics = load(out, [a.arm, a.ref], a.root, ita, pf)

    rows = []
    for name in ('auroc', 'dice'):
        M = metrics.get((a.level, name))
        if M is None or a.arm not in M.vals or a.ref not in M.vals:
            missing = [x for x in (a.arm, a.ref) if M is None or x not in M.vals]
            print(f'\n{name.upper()}: skipped, no results for {", ".join(missing)}')
            continue
        arms = [a.arm, a.ref]
        ones = np.ones((1, len(M.y)))
        full = {x: {s: float(v[0]) for s, v in M.stat(x, ones).items()} for x in arms}
        pb = boot(M, arms, lambda rng, b: patch_weights(M.grp, rng, b), a.n_boot)
        cb = boot(M, arms, lambda rng, b: cluster_weights(M.pid, M.grp, rng, b), a.n_boot)
        lopo = []
        for q in sorted(set(M.pid)):
            W = ones * (M.pid != q)
            st = {x: M.stat(x, W) for x in arms}
            lopo.append({s: float(st[a.arm][s][0] - st[a.ref][s][0]) for s in SUBS})
        n = {'overall': (len(M.y), len(set(M.pid)))}
        n.update({g: (int((M.grp == g).sum()), len(set(M.pid[M.grp == g]))) for g in GROUPS})
        what = 'test patches' if name == 'auroc' else 'erythema patches'
        print(f"\n{'AUROC (ResNet)' if name == 'auroc' else 'Dice (nnU-Net, mean per patch)'}: "
              f"{a.arm} vs {a.ref}, {a.level}-level bins, {a.n_boot} paired resamples")
        print('  ' + '; '.join(f'{LABEL[g]}: {k} {what} / {p} patients' for g, (k, p) in n.items()))
        print(f"  {'':20s} {a.ref:>9.9s} {'arm':>9s} {'delta':>9s} {'95% CI':>22s} {'p':>7s}"
              f" {'cluster 95% CI':>22s} {'cl. p':>6s} {'LOPO delta range':>20s}")
        for s in ('overall', '1-3', '4-6', 'gap'):
            d = full[a.arm][s] - full[a.ref][s]
            p, c = summarise(pb[a.arm][s] - pb[a.ref][s]), summarise(cb[a.arm][s] - cb[a.ref][s])
            lo = [x[s] for x in lopo if np.isfinite(x[s])]
            ci = lambda r: '—' if r['ci'][0] is None else f"[{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]"
            fp = lambda r: '—' if r['p'] is None else ('<0.001' if r['p'] < 0.001 else f"{r['p']:.3f}")
            print(f"  {LABEL[s]:20s} {full[a.ref][s]:9.4f} {full[a.arm][s]:9.4f} {d:+9.4f} {ci(p):>22s}"
                  f" {fp(p):>7s} {ci(c):>22s} {fp(c):>6s}"
                  f" {(f'{min(lo):+.4f} to {max(lo):+.4f}' if lo else '—'):>20s}")
            rows.append({'metric': name, 'fst': s, 'level': a.level, 'arm': a.arm, 'ref': a.ref,
                         'ref_value': full[a.ref][s], 'arm_value': full[a.arm][s], 'delta': d,
                         'relative_change_pct': 100 * d / full[a.ref][s] if s != 'gap' and full[a.ref][s] else None,
                         'ci_low': p['ci'][0], 'ci_high': p['ci'][1], 'p': p['p'], 'n_valid': p['n_valid'],
                         'cluster_ci_low': c['ci'][0], 'cluster_ci_high': c['ci'][1], 'cluster_p': c['p'],
                         'lopo_min': min(lo) if lo else None, 'lopo_max': max(lo) if lo else None,
                         'n_items': n[s][0] if s in n else None, 'n_patients': n[s][1] if s in n else None})
    print('\n  delta = arm - ref; p = two-sided paired patch bootstrap (unadjusted); '
          'gap: delta < 0 means the arm has the smaller I-III - IV-VI gap.')
    if rows:
        path = out / f'{a.arm}_vs_{a.ref}.csv'
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print('wrote', path)


if __name__ == '__main__':
    main()
