#!/usr/bin/env python3
"""Do synthetic patches labelled HEALTHY come out red (erythema-like)?

Redness = mean CIELAB a* of the patch (higher = redder). For each arm: mean a* of its
synthetic patches per cell (tone group / label), next to the REAL training patches of
that cell. If SCCI's colour code carries the donor's erythema, SCCI's light/healthy
patches in scci_balanced_anylabel (donors of any label) sit above real light/healthy
and closer to real light/diseased, and above scci_balanced (same-label donors).

  python final_paper/redness_check.py OUT            # OUT = the aug run output dir

SCCI draws its own donor from the pool, so the actual donor per patch is unknown;
this compares groups of patches, not donor by donor.
"""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quick_ci import SECTIONS                                   # noqa: E402

ROOT = Path('/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease')
ARMS = [a for _, rows in SECTIONS for a, _ in rows]             # the arms of the paper tables


def a_star(path):
    x = np.asarray(Image.open(path).convert('RGB'), dtype=np.float64) / 255
    x = np.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)         # sRGB -> linear
    X = x @ np.array([0.4124, 0.3576, 0.1805]) / 0.95047
    Y = x @ np.array([0.2126, 0.7152, 0.0722])
    f = lambda t: np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16 / 116)
    return float((500 * (f(X) - f(Y))).mean())


out = Path(sys.argv[1])
meta = list(csv.DictReader(open(ROOT / 'XXXX-34', newline='')))
train = [r for r in meta if r['split'] == 'train']
ita = defaultdict(lambda: ([], []))
for r in train:
    ita[r['patient_id']][1].append(float(r['ita']))
    if r['label'] == '0':
        ita[r['patient_id']][0].append(float(r['ita']))
group = {p: 'light' if statistics.median(h or a) > 28 else 'dark' for p, (h, a) in ita.items()}

rng = np.random.default_rng(0)
print(f'{"":42s} {"cell":10s} {"n":>5s} {"mean a*":>8s}')
real = defaultdict(list)
for r in train:
    real[f'{group[r["patient_id"]]}/{r["label"]}'].append(r['image'])
for cell in sorted(real):
    pick = rng.choice(real[cell], min(300, len(real[cell])), replace=False)
    print(f'{"REAL training patches":42s} {cell:10s} {len(pick):5d} {np.mean([a_star(ROOT / p) for p in pick]):8.2f}')

for arm in ARMS:
    f = out / arm / 'aug' / 'aug_list.csv'
    if not f.exists():
        print(f'{arm:42s} (no {f})')
        continue
    cells = defaultdict(list)
    for r in csv.DictReader(open(f, newline='')):
        cells[r['cell'] or f'?/{r["label"]}'].append(r['path'])
    for cell in sorted(cells):
        print(f'{arm:42s} {cell:10s} {len(cells[cell]):5d} {np.mean([a_star(p) for p in cells[cell]]):8.2f}')
