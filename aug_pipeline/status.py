#!/usr/bin/env python3
"""Print what each arm of an augmentation run has so far. Read-only; needs only numpy.

  python aug_pipeline/status.py [OUT] [--level patient|patch]
  (default OUT: /XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/gvhd_augmentation)

1. Progress per arm: current step (OUT/logs/<arm>.log; for an arm linked from another
   output, that output's log), last nnU-Net epoch, VALIDATION ResNet AUROC and nnU-Net
   Dice (choose settings such as the blend strength on these), then overall test
   AUROC / AUPRC (resnet/metrics.json) and Dice (dice.json).
2. Skin tone, for every arm with results: AUROC and mean patch Dice for F1-3 and F4-6,
   the gap (F1-3 minus F4-6), and the difference from `none`. Same ITA bins and code
   as breakdown.py / stats.py (patient-level bins by default: median ITA of the
   patient's healthy test patches; --level patch uses each patch's own ITA).
   Point estimates only: CIs and p-values are in OUT/stats.md (or run stats.py on the
   arms finished so far).
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from breakdown import test_patients
from stats import load

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('out', nargs='?', default='/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/gvhd_augmentation')
ap.add_argument('--root', default='/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease')
ap.add_argument('--metadata', help='default: ROOT/XXXX-34')
ap.add_argument('--level', choices=['patient', 'patch'], default='patient')
a = ap.parse_args()
out = Path(a.out)
arms = sorted(d.name for d in out.iterdir()
              if d.is_dir() and d.name not in ('logs', 'plans')
              and ((d / 'generator.txt').exists() or (out / 'logs' / f'{d.name}.log').exists()))


def f4(x, sign=False):
    if x is None or not np.isfinite(x):
        return '—'
    return f'{x:+.4f}' if sign else f'{x:.4f}'


def jload(p):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------ 1. progress
print(f'{out}\n')
print(f'{"":44s} {"":28s} {"":6s} {"--- validation --":>15s} {"------------- test -------------":>31s}')
print(f'{"arm":44s} {"step":28s} {"nnU ep":>6s} {"AUROC":>7s} {"Dice":>7s} '
      f'{"AUROC":>7s} {"AUPRC":>7s} {"Dice":>7s} {"Dice pt":>7s}')
finished = []
for arm in arms:
    d_ = out / arm
    log = d_.resolve().parent / 'logs' / f'{arm}.log'              # linked arm: its own output's log
    text = log.read_text(errors='replace') if log.exists() else ''
    steps = re.findall(r'=+ \[[^\]]+\] \S+ \(GPU [^)]*\): (.+?) =+', text)
    nn = text.rsplit('nnunet train', 1)[1] if 'nnunet train' in text else ''
    epochs = re.findall(r'Epoch (\d+)', nn)                          # nnU-Net epochs only
    step = steps[-1] if steps else ('no log' if not text else '?')
    if 'Traceback' in text.split('===========')[-1]:
        step += ' (ERROR?)'
    m = jload(d_ / 'resnet' / 'metrics.json')
    t = (m or {}).get('results', {}).get('test', {})
    v = (m or {}).get('results', {}).get('val', {})
    vs = sorted(d_.glob('nnUNet/results/*/*/fold_0/validation/summary.json'))
    vdice = ((jload(vs[0]) or {}).get('foreground_mean') or {}).get('Dice') if vs else None
    d = jload(d_ / 'dice.json') or {}
    if m and d:
        finished.append(arm)
    print(f'{arm:44s} {step[:28]:28s} {epochs[-1] if epochs else "—":>6s} '
          f'{f4(v.get("auroc")):>7s} {f4(vdice):>7s} '
          f'{f4(t.get("auroc")):>7s} {f4(t.get("auprc")):>7s} '
          f'{f4(d.get("test_patch_dice_mean")):>7s} {f4(d.get("test_patient_dice_micro_mean")):>7s}')
print(f'\n{len(finished)}/{len(arms)} arms finished (ResNet + Dice).')
for f in ('breakdown.md', 'stats.md'):
    print(f'{f}: {"yes" if (out / f).exists() else "not yet"}')

# ------------------------------------------------------------------ 2. skin tone
ita, patients = test_patients(a.metadata or str(Path(a.root) / 'XXXX-34'))
pf = {q: v['fitzpatrick'] for q, v in patients.items()}
metrics = load(out, arms, a.root, ita, pf)
for name, title in (('auroc', 'ResNet AUROC'), ('dice', 'nnU-Net mean patch Dice')):
    M = metrics.get((a.level, name))
    if M is None:
        continue
    ones = np.ones((1, len(M.y)))
    v = {arm: {s: float(x[0]) for s, x in M.stat(arm, ones).items()} for arm in sorted(M.vals)}
    n = {g: (int((M.grp == g).sum()), len(set(M.pid[M.grp == g]))) for g in ('1-3', '4-6')}
    print(f'\n{title}, {a.level}-level Fitzpatrick bins '
          f'(F1-3: {n["1-3"][0]} patches / {n["1-3"][1]} patients; '
          f'F4-6: {n["4-6"][0]} / {n["4-6"][1]}). gap = F1-3 - F4-6; Δ = arm - none')
    print(f'{"arm":44s} {"overall":>8s} {"F1-3":>8s} {"F4-6":>8s} {"gap":>8s} '
          f'{"Δ F1-3":>8s} {"Δ F4-6":>8s} {"Δ gap":>8s}')
    ref = v.get('none')
    for arm, r in v.items():
        dl = {s: (r[s] - ref[s]) if ref and arm != 'none' else None for s in ('1-3', '4-6', 'gap')}
        print(f'{arm:44s} {f4(r["overall"]):>8s} {f4(r["1-3"]):>8s} {f4(r["4-6"]):>8s} '
              f'{f4(r["gap"], True):>8s} {f4(dl["1-3"], True):>8s} {f4(dl["4-6"], True):>8s} '
              f'{f4(dl["gap"], True):>8s}')
    if ref is None:
        print('(no `none` arm with results yet: Δ columns empty)')
