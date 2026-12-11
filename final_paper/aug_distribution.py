#!/usr/bin/env python3
"""How far does each arm's synthetic data sit from the real training data it joins?

A distribution comparison meant to explain tab:fst_stratified (arms: quick_ci.SECTIONS).
Every synthetic patch is compared with the REAL training patches of the cell it is added
to (tone group x label). dup_balanced (real copies) is the control: ~0 shift, AUROC ~0.5.

Per patch, five interpretable measures (CIELAB, 256 x 256):
  ita        ITA of the skin (outside the mask on lesion patches): skin tone
  skin_a     mean a* of the skin (outside the mask): redness of the surrounding skin
  lesion_a   mean a* inside the mask - outside: how visible the lesion is (lesion patches)
  coverage   mask fraction (lesion patches; a pig / tex swap keeps the source's mask)
  texture    SD of fine luminance detail (L* minus its 8 x 8 block mean): skin texture

  1 shift     per arm x cell x swap mode and measure: synthetic mean - real mean, and the
              1-D Wasserstein distance, both in units of the real cell's SD
  2 separable 5-fold out-of-fold AUROC of a logistic regression telling synthetic from real
              on all measures of the cell (healthy cells: ita, skin_a, texture).
              0.5 = same distribution; 1 = fully separable
  3 redness   darker-skin lesions (dark/1) of SCCI (P) vs Ours (P), per sampling strategy:
              lesion_a mean +- SD vs real dark/1 training lesions (permutation p), the same
              source lesion swapped by both methods (paired sign-flip p), and which is closer
              to the real distribution (W1 difference, bootstrap CI and p)
  4 test      per test lesion patch, Dice(arm) - Dice(No Aug.) from each arm's dice.json,
              by tone group, against the test lesion's lesion_a: which real lesions an arm
              stops segmenting

Cell of a synthetic patch: balanced arms = the plan's target cell. Our random arms = the
donor's patient group for pig rows, the source's for tex / dis. SCCI random draws its own
donor, so its tone is the output's skin ITA <= 28 (the report says how often that rule
agrees with the patient group on the sources). Tone groups: patient median ITA of healthy
patches in the split, light > 28. Needs numpy + Pillow only, no GPU.

  python final_paper/aug_distribution.py OUT          (OUT = run.sh output dir)
  writes OUT/aug_distribution/: features.csv, shift.csv, separable.csv, test_change*.csv,
  report.md
"""
import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from quick_ci import CUT, NONE, ROOT, SCCI, SECTIONS, auroc   # noqa: E402

TABLE_ARMS = [NONE[0]] + [a for _, rows in SECTIONS for a, _ in rows]
D = 'Dataset600_GVHD'
ALL = ['ita', 'skin_a', 'lesion_a', 'coverage', 'texture']
HEALTHY = ['ita', 'skin_a', 'texture']


# ------------------------------------------------------------------ measures
def lab(x):
    """CIELAB (L, a, b) maps of an sRGB float image (H, W, 3) in [0, 1]; same as generate.lab."""
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(np.clip(xyz, 1e-8, None)), (24389 / 27 * xyz + 16) / 116)
    return 116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])


def load_mask(path):
    im = Image.open(path).convert('L').resize((256, 256), Image.Resampling.NEAREST)
    m = np.asarray(im, np.float32)
    return m > 0.5 if m.max() <= 1.0 else m > 127


def measures(img, mask=None):
    with Image.open(img) as im:
        x = np.asarray(im.convert('RGB').resize((256, 256), Image.Resampling.BILINEAR), np.float64) / 255
    L, A, B = lab(x)
    m = load_mask(mask) if mask else None
    skin = ~m if m is not None and (~m).any() else np.ones_like(L, bool)
    blk = L.reshape(32, 8, 32, 8).mean((1, 3)).repeat(8, 0).repeat(8, 1)
    out = {'ita': math.degrees(math.atan2(L[skin].mean() - 50, B[skin].mean())), 'skin_a': A[skin].mean(),
           'texture': float((L - blk).std()), 'lesion_a': np.nan, 'coverage': np.nan}
    if m is not None:
        out['coverage'] = float(m.mean())
        if m.any() and (~m).any():
            out['lesion_a'] = float(A[m].mean() - A[~m].mean())
    return out


# ------------------------------------------------------------------ statistics
def wasserstein(s, r):
    """1-D Wasserstein-1 distance between two samples (quantile form)."""
    q = np.linspace(0.005, 0.995, 199)
    return float(np.mean(np.abs(np.quantile(s, q) - np.quantile(r, q))))


def c2st(Xs, Xr, rng, folds=5, l2=1e-2):
    """Out-of-fold AUROC of L2 logistic regression (Newton), synthetic (1) vs real (0); equal n."""
    n = min(len(Xs), len(Xr))
    if n < 10:
        return np.nan
    Xs, Xr = Xs[rng.choice(len(Xs), n, replace=False)], Xr[rng.choice(len(Xr), n, replace=False)]
    X, y = np.vstack([Xs, Xr]), np.r_[np.ones(n), np.zeros(n)]
    idx, score = rng.permutation(2 * n), np.zeros(2 * n)
    for k in range(folds):
        te = idx[k::folds]
        tr = np.setdiff1d(idx, te)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Z = np.c_[np.ones(len(tr)), (X[tr] - mu) / sd]
        w = np.zeros(Z.shape[1])
        for _ in range(50):
            p = 1 / (1 + np.exp(-Z @ w))
            H = Z.T @ (Z * (p * (1 - p))[:, None]) + l2 * np.eye(len(w))
            w -= np.linalg.solve(H, Z.T @ (p - y[tr]) + l2 * w)
        score[te] = np.c_[np.ones(len(te)), (X[te] - mu) / sd] @ w
    return float(auroc(y, score))


def perm_p(x, y, rng, n=10000):
    """Two-sided permutation p for a difference in means of two independent samples."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    z, k, obs = np.r_[x, y], len(x), abs(x.mean() - y.mean())
    hits = sum(abs((q := rng.permutation(z))[:k].mean() - q[k:].mean()) >= obs - 1e-12 for _ in range(n))
    return (hits + 1) / (n + 1)


def signflip_p(d, rng, n=10000):
    """Two-sided sign-flip permutation p for the mean of paired differences d."""
    d = np.asarray(d, float)
    obs = abs(d.mean())
    hits = (np.abs((rng.choice([-1, 1], (n, len(d))) * d).mean(1)) >= obs - 1e-12).sum()
    return (hits + 1) / (n + 1)


def w1_diff(a, b, r, rng, n=2000):
    """W1(a, real) - W1(b, real), bootstrap 95% CI and two-sided p (resampling a, b and real)."""
    obs = wasserstein(a, r) - wasserstein(b, r)
    bs = np.array([wasserstein(rng.choice(a, len(a)), rr := rng.choice(r, len(r))) -
                   wasserstein(rng.choice(b, len(b)), rr) for _ in range(n)])
    return obs, np.percentile(bs, [2.5, 97.5]), min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()) + 1 / n)


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return np.nan

    def rank(v):                                    # average ranks (ties)
        _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        return (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    return float(np.corrcoef(rank(x[ok]), rank(y[ok]))[0, 1])


# ------------------------------------------------------------------ io
def groups_of(rows):
    h, every = defaultdict(list), defaultdict(list)
    for r in rows:
        every[r['patient_id']].append(float(r['ita']))
        if r['label'] == '0':
            h[r['patient_id']].append(float(r['ita']))
    return {p: 'light' if statistics.median(h[p] or every[p]) > CUT else 'dark' for p in every}


def fnum(v, f):
    return '—' if v is None or (isinstance(v, float) and not np.isfinite(v)) else f.format(v)


def table(rows, cols, fmt):
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for r in rows:
        out.append('| ' + ' | '.join(fnum(r.get(c), fmt[c]) if c in fmt else str(r.get(c, ''))
                                     for c in cols) + ' |')
    return out


def write(path, rows):
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys, restval='')
            w.writeheader()
            w.writerows(rows)


def mode_of(r):
    return r.get('mode') or ('pig' if r.get('donor_image') else 'dup')


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--arms', nargs='+', default=TABLE_ARMS)
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--metadata')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    out, root = Path(a.out), Path(a.root)
    rng = np.random.default_rng(a.seed)
    dst = out / 'aug_distribution'
    dst.mkdir(exist_ok=True)
    meta = list(csv.DictReader(open(a.metadata or root / 'XXXX-34', newline='')))
    arms = [x for x in a.arms if (out / x).is_dir()]
    for x in a.arms:
        if x not in arms:
            print('missing arm, skipped:', out / x)

    grp = {}
    for sp in ('train', 'val', 'test'):
        rows = [r for r in meta if r['split'] == sp]
        g = groups_of(rows)
        grp.update({r['image']: g[r['patient_id']] for r in rows})
    pid = {r['image']: r['patient_id'] for r in meta}

    # ---- measures of real patches (train: reference; test lesions: part 3)
    feats = []
    use = [r for r in meta if r['split'] == 'train' or (r['split'] == 'test' and r['label'] == '1' and r['mask'])]
    print(f'measuring {len(use)} real patches', flush=True)
    real_m = {}
    for r in use:
        real_m[r['image']] = measures(root / r['image'], root / r['mask'] if r['mask'] else None)
        feats.append({'arm': f'real {r["split"]}', 'cell': f'{grp[r["image"]]}/{r["label"]}', 'mode': 'real',
                      'image': r['image'], **real_m[r['image']]})
    real_cells = defaultdict(list)
    for r in meta:
        if r['split'] == 'train':
            real_cells[f'{grp[r["image"]]}/{r["label"]}'].append(r['image'])

    # ---- measures of synthetic patches, with the cell they join
    syn, agree = [], {}
    for arm in arms:
        f = out / arm / 'aug' / 'aug_list.csv'
        if arm == NONE[0] or not f.exists():
            continue
        rows = list(csv.DictReader(open(f, newline='')))
        print(f'measuring {len(rows)} synthetic patches of {arm}', flush=True)
        scci_random = 'scci' in arm and 'random' in arm
        hits = []
        for r in rows:
            m = mode_of(r)
            ms = measures(r['path'], root / r['mask'] if r.get('mask') else None)
            if 'random' not in arm:
                tone = r['cell'].split('/')[0]
            elif scci_random:
                tone = 'light' if ms['ita'] > CUT else 'dark'
                src = real_m.get(r['source_image'])
                if src is not None:
                    hits.append((src['ita'] > CUT) == (r['cell'].split('/')[0] == 'light'))
            elif m == 'pig':
                tone = grp[r['donor_image']]
            else:
                tone = r['cell'].split('/')[0]
            s = {'arm': arm, 'cell': f'{tone}/{r["label"]}', 'mode': m, 'image': r['path'],
                 'source_image': r['source_image'], **ms}
            syn.append(s)
            feats.append(s)
        if scci_random:
            agree[arm] = (float(np.mean(hits)) if hits else np.nan, len(hits))
    write(dst / 'features.csv', feats)

    R = ['# Synthetic vs real training data, per cell', '', f'Output: `{out}`. Arms: ' + ', '.join(arms), '',
         'Each synthetic patch is compared with the real TRAINING patches of the cell it joins. '
         'dup_balanced (real copies) is the control.', '']
    if agree:
        R += ['SCCI random: cell tone from the output\'s skin ITA; on the sources that rule matches the patient '
              'group for ' + ', '.join(f'{arm} {v:.0%} of {n}' for arm, (v, n) in agree.items()) + '.', '']
    R += ['Real training cells (mean ± SD):', '']
    ref = {c: {k: np.array([real_m[i][k] for i in ims if i in real_m]) for k in ALL} for c, ims in real_cells.items()}
    R += table([{'cell': c, 'n': len(real_cells[c]),
                 **{k: f'{np.nanmean(v):.2f} ± {np.nanstd(v):.2f}' if np.isfinite(v).any() else '—'
                    for k, v in ref[c].items()}} for c in sorted(ref)], ['cell', 'n'] + ALL, {})

    # ---- 1 + 2: shift and separability per arm x cell x mode (and all modes of the cell)
    shift, sep = [], []
    keys = set()
    for s in syn:
        keys |= {(s['arm'], s['cell'], s['mode']), (s['arm'], s['cell'], 'all')}
    multi = {(arm, cell) for arm, cell, m in keys if m != 'all'}
    multi = {k for k in multi if len({m for a_, c_, m in keys if (a_, c_) == k and m != 'all'}) > 1}
    keys = [k for k in keys if k[2] != 'all' or k[:2] in multi]
    for arm, cell, mode in sorted(keys, key=lambda k: (arms.index(k[0]), k[1], k[2] == 'all', k[2])):
        c = [s for s in syn if s['arm'] == arm and s['cell'] == cell and (mode == 'all' or s['mode'] == mode)]
        if cell not in ref:
            continue
        names = ALL if cell.endswith('/1') else HEALTHY
        row_s = {'arm': arm, 'cell': cell, 'mode': mode, 'n': len(c)}
        for k in names:
            v, rv = np.array([s[k] for s in c]), ref[cell][k]
            v, rv = v[np.isfinite(v)], rv[np.isfinite(rv)]
            sd = rv.std() if len(rv) > 1 and rv.std() > 0 else np.nan
            row_s[f'{k} shift'] = (v.mean() - rv.mean()) / sd if len(v) and len(rv) else np.nan
            row_s[f'{k} W1'] = wasserstein(v, rv) / sd if len(v) and len(rv) else np.nan
        shift.append(row_s)
        srcs = {s['source_image'] for s in c}
        Xr = np.array([[real_m[i][k] for k in names] for i in real_cells[cell] if i in real_m and i not in srcs],
                      float).reshape(-1, len(names))
        Xs = np.array([[s[k] for k in names] for s in c], float).reshape(-1, len(names))
        Xr, Xs = Xr[np.isfinite(Xr).all(1)], Xs[np.isfinite(Xs).all(1)]
        sep.append({'arm': arm, 'cell': cell, 'mode': mode, 'n': len(c), 'measures': ', '.join(names),
                    'auroc': c2st(Xs, Xr, rng)})
    write(dst / 'shift.csv', shift)
    write(dst / 'separable.csv', sep)
    sfmt = {f'{k} {t}': '{:+.2f}' if t == 'shift' else '{:.2f}' for k in ALL for t in ('shift', 'W1')}
    R += ['', '## 1. Shift from the real cell, in real-cell SDs', '',
          'shift = (synthetic mean − real mean) / real SD; W1 = 1-D Wasserstein distance / real SD. '
          '"all" = every mode of that cell together.', '']
    R += table(shift, ['arm', 'cell', 'mode', 'n'] + [f'{k} {t}' for k in ALL for t in ('shift', 'W1')], sfmt)
    R += ['', '## 2. Can a classifier tell synthetic from real? (5-fold out-of-fold AUROC)', '',
          '0.5 = same distribution of these measures; 1 = fully separable. Real side excludes the synthetic '
          'patches\' own sources; equal n on both sides.', '']
    R += table(sep, ['arm', 'cell', 'mode', 'n', 'measures', 'auroc'], {'auroc': '{:.3f}'})

    # ---- 4: lesion redness on darker skin, for the paper (SCCI vs Ours (P), same plan)
    red = lambda arm: {s['source_image']: s['lesion_a'] for s in syn
                       if s['arm'] == arm and s['cell'] == 'dark/1' and np.isfinite(s['lesion_a'])}
    rr = ref['dark/1']['lesion_a']
    rr = rr[np.isfinite(rr)]
    R += ['', '## 3. Lesion redness (lesion_a) of darker-skin lesions: SCCI (P) vs Ours (P)', '',
          f'Real dark/1 training lesions: {rr.mean():.2f} ± {rr.std(ddof=1):.2f} (n={len(rr)}). '
          'vs real: two-sided permutation test of the mean (10,000 permutations). '
          'paired: the same source lesion swapped by both methods (same plan), sign-flip permutation test. '
          'W1 diff: W1(SCCI, real) − W1(Ours, real) in lesion_a units, bootstrap 95% CI and p; > 0 = Ours closer. '
          'Patches are not independent (several per patient), so these p are optimistic.', '']
    lines, rows4 = [], []
    for sec, members in SECTIONS:
        lab_ = dict((lbl, arm) for arm, lbl in members)
        sc, ou = lab_.get(SCCI), lab_.get('Ours (P)')
        if not (sc in arms and ou in arms):
            continue
        rs, ro = red(sc), red(ou)
        out_, pv = {}, {}
        for name, arm, v in (('SCCI (P)', sc, rs), ('Ours (P)', ou, ro)):
            v = np.array(list(v.values()))
            if len(v) < 2:
                continue
            out_[name] = v
            pv[name] = perm_p(v, rr, rng)
            rows4.append({'section': sec, 'method': name, 'arm': arm, 'n': len(v), 'mean': v.mean(),
                          'sd': v.std(ddof=1), 'diff vs real': v.mean() - rr.mean(),
                          'p vs real': pv[name], 'W1 / real SD': wasserstein(v, rr) / rr.std(ddof=1)})
        common = sorted(set(rs) & set(ro))
        if len(common) >= 5 and len(out_) == 2:
            d = np.array([ro[k] - rs[k] for k in common])
            wd, ci, pw = w1_diff(out_['SCCI (P)'], out_['Ours (P)'], rr, rng)
            pd = signflip_p(d, rng)
            rows4.append({'section': sec, 'method': 'Ours − SCCI (paired)', 'n': len(common), 'mean': d.mean(),
                          'sd': d.std(ddof=1), 'p paired': pd, 'W1 diff': wd,
                          'W1 diff CI': f'[{ci[0]:.2f}, {ci[1]:.2f}]', 'p W1': pw})
            s_, o_ = out_['SCCI (P)'], out_['Ours (P)']
            lines.append(f'{sec}: SCCI {s_.mean():.2f} ± {s_.std(ddof=1):.2f} vs real {rr.mean():.2f} ± '
                         f'{rr.std(ddof=1):.2f} (p={pv['SCCI (P)']:.3g}); Ours {o_.mean():.2f} ± '
                         f'{o_.std(ddof=1):.2f} (p={pv['Ours (P)']:.3g}); same sources, Ours − SCCI '
                         f'{d.mean():+.2f} (p={pd:.3g}, n={len(common)}); W1 to real SCCI '
                         f'{wasserstein(s_, rr):.2f} vs Ours {wasserstein(o_, rr):.2f} (diff p={pw:.3g}).')
    write(dst / 'redness_dark.csv', rows4)
    R += table(rows4, ['section', 'method', 'arm', 'n', 'mean', 'sd', 'diff vs real', 'p vs real', 'W1 / real SD',
                       'p paired', 'W1 diff', 'W1 diff CI', 'p W1'],
               {'mean': '{:.2f}', 'sd': '{:.2f}', 'diff vs real': '{:+.2f}', 'p vs real': '{:.3g}',
                'W1 / real SD': '{:.2f}', 'p paired': '{:.3g}', 'W1 diff': '{:+.2f}', 'p W1': '{:.3g}'})
    R += [''] + [f'- {x}' for x in lines]

    # ---- 3: which test lesions lose Dice
    def test_dice(arm):
        dj, cm = out / arm / 'dice.json', out / arm / 'nnUNet' / 'raw' / D / 'case_mapping.csv'
        if not (dj.exists() and cm.exists()):
            return None
        img = {r['case_id']: r['image'] for r in csv.DictReader(open(cm, newline=''))}
        return {img[x['case_id']]: x['dice'] for x in json.loads(dj.read_text())['per_patch']}

    base = test_dice(NONE[0])
    rows, per = [], []
    if base:
        terc = {g: np.nanpercentile([real_m[i]['lesion_a'] for i in base if grp[i] == g], [100 / 3, 200 / 3])
                for g in ('light', 'dark')}
        for arm in arms:
            dd = test_dice(arm) if arm != NONE[0] else None
            if not dd:
                continue
            for g in ('light', 'dark'):
                ims = [i for i in base if grp[i] == g and i in dd]
                ch = np.array([dd[i] - base[i] for i in ims])
                red = np.array([real_m[i]['lesion_a'] for i in ims])
                t = np.digitize(red, terc[g])
                row = {'arm': arm, 'tone': g, 'n': len(ims), 'change': ch.mean(), 'rho_lesion_a': spearman(ch, red)}
                for k, name in enumerate(('low', 'mid', 'high')):
                    row[f'{name} lesion_a'] = ch[t == k].mean() if (t == k).any() else np.nan
                rows.append(row)
                per += [{'arm': arm, 'tone': g, 'image': i, 'patient_id': pid[i], 'dice_none': base[i],
                         'dice_arm': dd[i], 'change': dd[i] - base[i], 'lesion_a': real_m[i]['lesion_a']}
                        for i in ims]
    write(dst / 'test_change.csv', rows)
    write(dst / 'test_change_per_image.csv', per)
    R += ['', '## 4. Test lesions: Dice(arm) − Dice(No Aug.), by tone group and lesion visibility', '',
          'rho = Spearman of the per-patch change with the test lesion\'s lesion_a. low / mid / high = '
          'lesion_a tertiles of that tone group\'s test lesions. Patches, not patients: descriptive only.', '']
    R += table(rows, ['arm', 'tone', 'n', 'change', 'rho_lesion_a', 'low lesion_a', 'mid lesion_a',
                      'high lesion_a'],
               {k: '{:+.3f}' for k in ('change', 'rho_lesion_a', 'low lesion_a', 'mid lesion_a',
                                       'high lesion_a')}) if rows else ['(no dice.json for none)']
    (dst / 'report.md').write_text('\n'.join(R) + '\n')
    print('\n'.join(R))
    print('wrote', dst)


if __name__ == '__main__':
    main()
