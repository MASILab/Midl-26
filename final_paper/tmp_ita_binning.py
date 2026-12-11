#!/usr/bin/env python3
"""TEMPORARY, print-only: how do the test results look under other skin-tone binnings?
Re-reads saved predictions; trains nothing, writes nothing.

  python final_paper/tmp_ita_binning.py --metadata META --root ROOT \
      --old_cm /XXXX-31/XXXX-11/XXXX-5/comparison_midl --old_raw /XXXX-31/XXXX-11/XXXX-5/nnUNet/raw \
      --out /XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/gvhd_augmentation [more OUT dirs]

Binnings (light = ITA > 28, the Chardon 1991 / Del Bino & Bernerd 2013 III/IV boundary):
  patch_whole      the patch's own ITA, whole patch (metadata `ita`; the old table)
  patch_outside    the patch's own ITA from pixels outside its (dilated) lesion mask;
                   patches with < MIN_FRAC such pixels fall back to photo_outside
  patient_median   patient: median whole-patch ITA of their healthy patches (stats.md now)
  patient_outside  patient: ITA of the mean L*, b* of every pixel outside the dilated
                   lesion masks, over all their test patches
  region_outside   the same per patient x body region (fallback: patient)
  photo_outside    the same per source photo (fallback: region, then patient)
"Outside" pools pixels (mean L*, mean b*, then ITA), like the whole-patch ITA. A unit
needs MIN_FRAC of one patch's pixels, else it falls back to the next coarser unit.
Lesion masks are dilated by --margin px (at 256 x 256) to drop the perilesional rim.

Arms: --old_cm: XXXX-5's old-table rows (none, scci_random, try10 dis_grad random);
--old_all: also every other old run there (ResNet dirs -> AUROC-only rows, dice_5*.json ->
Dice-only rows, incl. the nnU-Net replicates); --out: every arm subdir with results whose
name matches --arms.
Per binning: group sizes, P(erythema | group) (a label/tone confound shows up here),
then per arm AUROC (ResNet) and mean patch Dice (nnU-Net) for light, dark and the gap
light - dark, with a 95% percentile bootstrap CI for the gap (patches resampled within
each group, --n_boot). One training run per arm: CIs do not include training randomness.
"""
import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

CUT = 28.0
SIZE = 256
MIN_FRAC = 0.25
M = np.array([[0.4124564, 0.3575761, 0.1804375],
              [0.2126729, 0.7151522, 0.0721750],
              [0.0193339, 0.1191920, 0.9503041]])
WHITE = np.array([0.95047, 1.0, 1.08883])
OLD_DS = {'501': 'none', '502': 'SCCI', '503': 'try7', '504': 'try4', '505': 'try4 lpips',
          '506': 'try4 lpips lam', '507': 'try4 orig lam', '508': 'try4 lpips dtrans',
          '509': 'try7 lam', '510': 'try9 rmmd', '511': 'try10 dis_grad'}     # XXXX-5's nnU-Net datasets
DEFAULT_ARMS = r'(none|(scci|try10_soft_dice_rmmd_dis_grad|try7_tcons_lesion_pooled_dis)_(random|balanced|balanced_anylabel)(_blend[0-9.]+)?)'


def norm(p):
    return '/'.join(str(p).split('/')[-2:])


def lab_Lb(rgb):
    """sRGB in [0, 1], (H, W, 3) -> CIELAB L*, b* (the same formula as generate.ita)."""
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = lin @ M.T / WHITE
    f = np.where(xyz > 216 / 24389, np.cbrt(np.clip(xyz, 1e-8, None)), (24389 / 27 * xyz + 16) / 116)
    return 116 * f[..., 1] - 16, 200 * (f[..., 1] - f[..., 2])


def ita(L, b):
    return math.degrees(math.atan2(L - 50, b))


def dilate(m, r):
    """Square dilation of a boolean mask by r pixels (box filter via cumulative sums)."""
    if r <= 0:
        return m
    p = np.pad(m.astype(np.int32), r)
    c = p.cumsum(0).cumsum(1)
    c = np.pad(c, ((1, 0), (1, 0)))
    k = 2 * r + 1
    s = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    return s > 0


def pixel_sums(root, r, margin):
    """(sum L*, sum b*, n) over the patch's pixels outside its dilated lesion mask."""
    with Image.open(root / r['image']) as im:
        im = im.convert('RGB')
        if im.size != (SIZE, SIZE):
            im = im.resize((SIZE, SIZE), Image.BILINEAR)
        x = np.asarray(im, dtype=np.float64) / 255
    keep = np.ones((SIZE, SIZE), bool)
    if r['label'] == '1' and r.get('mask'):
        with Image.open(root / r['mask']) as mk:
            mk = mk.convert('L')
            if mk.size != (SIZE, SIZE):
                mk = mk.resize((SIZE, SIZE), Image.NEAREST)
            keep = ~dilate(np.asarray(mk) > 127, margin)
    L, b = lab_Lb(x)
    return float(L[keep].sum()), float(b[keep].sum()), int(keep.sum())


def binnings(test, root, margin):
    sums = {r['image']: pixel_sums(root, r, margin) for r in test}
    need = MIN_FRAC * SIZE * SIZE

    def pooled(key):
        acc = defaultdict(lambda: [0.0, 0.0, 0])
        for r in test:
            s, t = sums[r['image']], acc[key(r)]
            t[0] += s[0]; t[1] += s[1]; t[2] += s[2]
        return {k: (ita(v[0] / v[2], v[1] / v[2]) if v[2] >= need else None) for k, v in acc.items()}

    pat, reg, pho = (pooled(lambda r: r['patient_id']),
                     pooled(lambda r: (r['patient_id'], r['body_region'])),
                     pooled(lambda r: r['source_photo']))
    healthy, allp = defaultdict(list), defaultdict(list)
    for r in test:
        allp[r['patient_id']].append(float(r['ita']))
        if r['label'] == '0':
            healthy[r['patient_id']].append(float(r['ita']))
    med = {p: statistics.median(healthy[p] or allp[p]) for p in allp}

    def first(*v):
        return next(x for x in v if x is not None)

    B, fb = {}, defaultdict(int)
    for r in test:
        i, p = r['image'], r['patient_id']
        g = (p, r['body_region'])
        s = sums[i]
        own = ita(s[0] / s[2], s[1] / s[2]) if s[2] >= need else None
        pho_v = first(pho[r['source_photo']], reg[g], pat[p])
        fb['patch_outside -> photo'] += own is None
        fb['region_outside -> patient'] += reg[g] is None
        fb['photo_outside -> coarser'] += pho[r['source_photo']] is None
        B.setdefault('patch_whole', {})[i] = float(r['ita'])
        B.setdefault('patch_outside', {})[i] = own if own is not None else pho_v
        B.setdefault('patient_median', {})[i] = med[p]
        B.setdefault('patient_outside', {})[i] = pat[p]
        B.setdefault('region_outside', {})[i] = first(reg[g], pat[p])
        B.setdefault('photo_outside', {})[i] = pho_v
    return B, dict(fb), med, pat


def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    if n1 == 0 or n0 == 0:
        return float('nan')
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]           # average ranks, ties shared
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def gap_ci(fn, light, dark, n_boot, rng):
    """95% percentile CI of fn(*light) - fn(*dark): each group's patches are resampled
    (one index per patch, shared by its columns, e.g. label and score)."""
    light, dark = [np.asarray(c) for c in light], [np.asarray(c) for c in dark]

    def draw(cols):
        if not len(cols[0]):
            return np.nan
        i = rng.integers(0, len(cols[0]), len(cols[0]))
        return fn(*[c[i] for c in cols])

    v = np.asarray([draw(light) - draw(dark) for _ in range(n_boot)], float)
    v = v[np.isfinite(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)


def load_arms(a, test_images):
    arms = []          # (label, {image: (y, prob)} or None, {image: dice} or None)

    def preds(path):
        if not Path(path).exists():
            return None
        d = {norm(r['image']): (int(r['true_label']), float(r['prob_erythema']))
             for r in csv.DictReader(open(path, newline=''))}
        assert set(d) == test_images, f'{path}: predictions are not the metadata test set'
        return d

    def dice(path, mapping):
        if not (Path(path).exists() and Path(mapping).exists()):
            return None
        img = {r['case_id']: norm(r.get('image') or r.get('source_image')) for r in csv.DictReader(open(mapping, newline=''))}
        d = {img[e['case_id']]: float(e['dice']) for e in json.load(open(path))['per_patch']}
        assert set(d) <= test_images, f'{path}: Dice cases outside the metadata test set'
        return d

    if a.old_cm:
        m501 = Path(a.old_raw) / 'Dataset501_GVHD_Erythema' / 'case_mapping.csv'
        for name, res, dj in (('none', 'disease_resnet_more_disease_256', 'dice_501.json'),
                              ('scci_random', 'disease_resnet_aug20_scci_256', 'dice_502.json'),
                              ('try10_soft_dice_rmmd_dis_grad_random', 'disease_resnet_aug20_try10_256', 'dice_511.json')):
            arms.append((f'old:{name}', preds(Path(a.old_cm) / res / 'test_predictions.csv'),
                         dice(Path(a.old_cm) / dj, m501)))
        if a.old_all:                  # every other old run: ResNet rows (AUROC) and nnU-Net rows (Dice)
            table = {'disease_resnet_more_disease_256', 'disease_resnet_aug20_scci_256',
                     'disease_resnet_aug20_try10_256', 'dice_501.json', 'dice_502.json', 'dice_511.json'}
            for f in sorted(Path(a.old_cm).glob('*/test_predictions.csv')):
                if f.parent.name in table:
                    continue
                try:
                    arms.append((f'old resnet:{f.parent.name}', preds(f), None))
                except AssertionError as e:
                    print(f'note: skipped {f.parent.name}: {e}')
            for f in sorted(Path(a.old_cm).glob('dice_5*.json')):
                if f.name in table:
                    continue
                ds = f.stem[5:8]
                own = sorted(Path(a.old_raw).glob(f'Dataset{ds}_*/case_mapping.csv'))
                ids = {e['case_id'] for e in json.load(open(f))['per_patch']}
                mapping = own[0] if own and ids <= {r['case_id'] for r in csv.DictReader(open(own[0], newline=''))} else m501
                try:
                    arms.append((f'old nnU-Net:{f.stem} ({OLD_DS.get(ds, "?")}; ids {mapping.parent.name[7:10]})', None, dice(f, mapping)))
                except (AssertionError, KeyError) as e:
                    print(f'note: skipped {f.name}: {e!r}')
    seen = set()                       # run_blend.sh links main-study arms: print each once
    for out in a.out or []:
        out = Path(out)
        if not out.is_dir():
            print(f'note: no {out}; skipped')
            continue
        for d in sorted(out.iterdir()):
            if not d.is_dir() or not re.fullmatch(a.arms, d.name) or d.resolve() in seen:
                continue
            seen.add(d.resolve())
            p = preds(d / 'resnet' / 'test_predictions.csv')
            q = dice(d / 'dice.json', d / 'nnUNet' / 'raw' / 'Dataset600_GVHD' / 'case_mapping.csv')
            if p or q:
                arms.append((f'{out.name}:{d.name}', p, q))
    return arms


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--metadata', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--old_cm', help="XXXX-5's comparison_midl (old-table rows)")
    ap.add_argument('--old_raw', default='/XXXX-31/XXXX-11/XXXX-5/nnUNet/raw')
    ap.add_argument('--old_all', action='store_true',
                    help="also every other old run in --old_cm: each disease_resnet_*/ (AUROC rows) "
                         "and each dice_5*.json (Dice rows: replicates, try4/try7/try9, lambda sweeps)")
    ap.add_argument('--out', nargs='*', help='run.sh / run_blend.sh output dirs')
    ap.add_argument('--arms', default=DEFAULT_ARMS, help='regex for arm names in --out')
    ap.add_argument('--margin', type=int, default=8, help='lesion mask dilation (px at 256)')
    ap.add_argument('--n_boot', type=int, default=1000)
    a = ap.parse_args()
    root = Path(a.root)
    test = [r for r in csv.DictReader(open(a.metadata, newline='')) if r['split'] == 'test']
    imgs = {r['image'] for r in test}
    y = {r['image']: int(r['label']) for r in test}
    pid = {r['image']: r['patient_id'] for r in test}

    print(f'test: {len(test)} patches, {sum(y.values())} erythema, {len(set(pid.values()))} patients; '
          f'lesion masks dilated by {a.margin} px; light = ITA > {CUT}')
    B, fb, med, pat = binnings(test, root, a.margin)
    print('fallbacks (patches):', fb)
    print('\npatient tone:  healthy-patch median ITA | outside-lesion pooled ITA | erythema patches')
    for p in sorted(med, key=med.get):
        print(f'  {p:12s} {med[p]:7.1f} {"light" if med[p] > CUT else "dark ":5s} | '
              f'{pat[p]:7.1f} {"light" if pat[p] > CUT else "dark ":5s} | '
              f'{sum(1 for i in imgs if pid[i] == p and y[i])}')

    arms = load_arms(a, imgs)
    print(f'\narms: {len(arms)}  ' + ', '.join(l for l, _, _ in arms))
    for name, tone in B.items():
        light = {i for i in imgs if tone[i] > CUT}
        dark = imgs - light
        print(f'\n=== {name}')
        for g, S in (('light', light), ('dark', dark)):
            pos = [i for i in S if y[i]]
            print(f'  {g:5s} patches {len(S):4d}  erythema {len(pos):3d}  P(erythema) {len(pos) / max(len(S), 1):.2f}  '
                  f'patients {len({pid[i] for i in S})} (with erythema {len({pid[i] for i in pos})})')
        lp = [tone[i] for i in imgs if y[i]]
        ln = [tone[i] for i in imgs if not y[i]]
        print(f'  mean tone ITA: erythema patches {np.mean(lp):.1f}, healthy {np.mean(ln):.1f} '
              f'(a large difference = tone partly tracks the label)')
        print(f'  {"arm":70s} {"AUROC light":>11s} {"dark":>6s} {"gap [95% CI]":>24s} | {"Dice light":>10s} {"dark":>6s} {"gap [95% CI]":>24s}')
        for label, P, D in arms:
            rng = np.random.default_rng(0)
            cells = []
            if P:
                cl = [[P[i][0] for i in light], [P[i][1] for i in light]]
                cd = [[P[i][0] for i in dark], [P[i][1] for i in dark]]
                al, ad = auroc(*cl), auroc(*cd)
                lo, hi = gap_ci(auroc, cl, cd, a.n_boot, rng)
                cells.append(f'{al:11.4f} {ad:6.4f} {al - ad:+8.4f} [{lo:+.3f}, {hi:+.3f}]')
            else:
                cells.append(f'{"-":>11s} {"-":>6s} {"-":>24s}')
            if D:
                dl = [[D[i] for i in light if i in D]]
                dd = [[D[i] for i in dark if i in D]]
                ml, md = (np.mean(dl[0]) if dl[0] else np.nan), (np.mean(dd[0]) if dd[0] else np.nan)
                lo, hi = gap_ci(np.mean, dl, dd, a.n_boot, rng)
                cells.append(f'{ml:10.4f} {md:6.4f} {ml - md:+8.4f} [{lo:+.3f}, {hi:+.3f}]')
            else:
                cells.append(f'{"-":>10s} {"-":>6s} {"-":>24s}')
            print(f'  {label:70s} {cells[0]} | {cells[1]}')


if __name__ == '__main__':
    main()
