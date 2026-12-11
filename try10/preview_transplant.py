"""Preview try10 lesion transplantation before training.

Picks representative (donor, recipient) pairs with the same rules as training -- a
diseased donor of the SAME set (same patient and body part) whose mask coverage is in
TRANSPLANT_COVERAGE and which passes the donor checks, and a healthy recipient whose
skin colour is close to the donor's skin (chromaticity and brightness, see
transplant.py) -- blends
them with transplant.blend, and saves grids of

    diseased donor | donor lesion mask | healthy recipient | blended
        [| previous blend (--compare_old)] | mean |blended - recipient|

(the change column can be dropped with --no_change_col). Examples come from distinct
patients where possible and are spread over the allowed coverage range.

Pairs the rules REJECT are drawn too (transplant_rejected_*.png, reason under each
blended image), so you can see whether the rules catch the bad cases and spare the
good ones; the thresholds are constants at the top of transplant.py.

--compare_old adds the first try10 blend (multiplicative log-offset for everything,
clipped): white scale multiplied the recipient by 2-3x, saturating red and green first,
which gave flat pale-yellow patches.

Per-example checks (transplant_preview.csv, summarised on stdout):
  outside_max_change  max |blended - recipient| where alpha is 0: must be exactly 0
  changed_frac        fraction of pixels the transplant touches at all
  spill_ratio         mean change in the feather OUTSIDE the lesion mask / mean change
                      inside it (how much donor skin rides along at the edge; low = good)
  seam_ratio          edge strength (log-luminance gradient) along the transplanted
                      lesion border / along the donor's own lesion border
                      (~1: as sharp as the real edge; >>1: a visible seam)
  bright_frac         fraction of lesion pixel-channels transferred as brightening
                      (scale-like); the rest are darkening (erythema / pigment-like)
  clip_frac           fraction of lesion pixels that hit 0 or 1 in a channel where the
                      recipient did not (should be ~0; old_clip_frac for the old blend)
  d_chroma            distance of donor-skin vs recipient (log R/G, log B/G)
  bright_ratio        brighter / darker mean skin luminance
  d_ita               |ITA of donor skin - ITA of recipient|, degrees (information only:
                      within a set ITA gaps are mostly exposure)
  bg_resid, sat_frac  the donor checks (see transplant.py)

It also estimates, for the training split and the batch settings given, the realised
transplant rate per --inject_ratio, with all the rules applied (transplantation needs
an eligible same-set donor IN the batch, so the realised rate can fall below the ratio).

Example:
    python preview_transplant.py --data_root /path/256_patches_more_disease \
        --out ./transplant_preview --n 24 --split train --compare_old
"""
import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import math

from transplant import (TRANSPLANT_COVERAGE, FEATHER, BG_CELL, EPS, MAX_CHROMA_DIFF,
                        MAX_BRIGHT_RATIO, MAX_BG_RESID, MAX_SAT_FRAC, blend,
                        lesion_transfer, skin_ita, skin_colour, skin_background,
                        donor_skin, dihedral, _gaussian_blur)


# --------------------------------------------------------------------------- #
# loading (same resizing as utils.Sets._read)
# --------------------------------------------------------------------------- #
def load_rgb(path, size):
    with Image.open(path) as im:
        im = im.convert('RGB').resize((size, size), Image.BILINEAR)
        a = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(a.copy()).permute(2, 0, 1).contiguous()


def load_mask(path, size):
    with Image.open(path) as mk:
        mk = mk.convert('L').resize((size, size), Image.NEAREST)
        a = np.asarray(mk, dtype=np.float32) / 255.0
    return torch.from_numpy((a > 0.5).astype(np.float32))[None]


def read_groups(root, split):
    groups = defaultdict(list)
    with (Path(root) / 'XXXX-34').open(newline='') as f:
        for r in csv.DictReader(f):
            if r['split'] == split:
                groups[r['set_id']].append(r)
    return groups


class PatchInfo:
    """Per-patch quantities the rules need, computed once per image."""
    def __init__(self, root, size, coverage=TRANSPLANT_COVERAGE):
        self.root, self.size, self.coverage = Path(root), size, coverage
        self._cov, self._donor, self._col = {}, {}, {}

    def cov(self, r):
        if not r.get('mask'):
            return float('nan')
        if r['mask'] not in self._cov:
            self._cov[r['mask']] = float(load_mask(self.root / r['mask'], self.size).mean())
        return self._cov[r['mask']]

    def donor(self, r):
        """{'reason': None if usable else 'coverage'/'bg_resid'/'saturated', ...}"""
        if r['image'] in self._donor:
            return self._donor[r['image']]
        lo, hi = self.coverage
        c = self.cov(r) if int(r['label']) == 1 else float('nan')
        if not (np.isfinite(c) and lo <= c <= hi):
            out = {'reason': 'coverage', 'cov': c}
        else:
            x = load_rgb(self.root / r['image'], self.size)[None]
            m = load_mask(self.root / r['mask'], self.size)[None]
            _, _, info = lesion_transfer(x, m)
            out = {k: (v[0].tolist() if v.dim() > 1 else float(v[0]))
                   for k, v in info.items()}
            out['cov'] = c
            out['reason'] = ('bg_resid' if out['bg_resid'] > MAX_BG_RESID else
                             'saturated' if out['sat_frac'] > MAX_SAT_FRAC else None)
        self._donor[r['image']] = out
        return out

    def colour(self, r):
        """Skin colour of a healthy patch (whole patch): chroma, loglum, ita."""
        if r['image'] not in self._col:
            x = load_rgb(self.root / r['image'], self.size)[None]
            w = torch.ones_like(x[:, :1])
            chroma, loglum = skin_colour(x, w)
            self._col[r['image']] = {'chroma': chroma[0].tolist(), 'loglum': float(loglum[0]),
                                     'ita': float(skin_ita(x, w)[0])}
        return self._col[r['image']]


def tone_gap(donor_info, rec_colour):
    """(chroma distance, brightness ratio, ITA gap, reject reason or None)."""
    dc = float(np.linalg.norm(np.subtract(donor_info['chroma'], rec_colour['chroma'])))
    br = math.exp(abs(donor_info['loglum'] - rec_colour['loglum']))
    reason = (f'colour gap {dc:.2f}' if dc > MAX_CHROMA_DIFF else
              f'brightness {br:.1f}x' if br > MAX_BRIGHT_RATIO else None)
    return dc, br, abs(donor_info['ita'] - rec_colour['ita']), reason


# --------------------------------------------------------------------------- #
# picking examples
# --------------------------------------------------------------------------- #
def pick_examples(groups, info, n, rng, pool, n_rej, max_try=8):
    """One accepted pair per set, up to `pool` candidates; then one per patient where
    possible, spread over coverage. Also collects rejected pairs and rejection counts."""
    keys = sorted(groups)
    rng.shuffle(keys)
    cands, rejected, counts = [], defaultdict(list), Counter()
    for key in keys:
        rows = groups[key]
        healthy = [r for r in rows if int(r['label']) == 0]
        masked = [r for r in rows if int(r['label']) == 1 and r.get('mask')]
        if not healthy or not masked:
            continue
        rng.shuffle(masked)
        found = None
        for d in masked[:max_try]:
            di = info.donor(d)
            counts['donor_' + (di['reason'] or 'ok')] += 1
            if di['reason'] == 'coverage':
                continue
            rec = rng.choice(healthy)
            if di['reason']:
                rejected[di['reason']].append({'set_id': key, 'donor': d, 'recipient': rec,
                                               'reason': di['reason'], **di})
                continue
            hs = healthy[:]
            rng.shuffle(hs)
            for h in hs[:max_try]:
                dc, br, d_ita, why = tone_gap(di, info.colour(h))
                kind = None if why is None else why.split()[0]
                counts['pair_ok' if why is None else 'pair_' + kind] += 1
                ex = {'set_id': key, 'donor': d, 'recipient': h, **di,
                      'd_chroma': dc, 'bright_ratio': br, 'd_ita': d_ita}
                if why is None:
                    found = ex
                    break
                rejected[kind].append({**ex, 'reason': why})
            if found:
                break
        if found:
            cands.append(found)
        if len(cands) >= pool:
            break
    seen, first, rest = set(), [], []
    for c in cands:
        (rest if c['donor']['patient_id'] in seen else first).append(c)
        seen.add(c['donor']['patient_id'])
    chosen = first if len(first) >= n else first + rest
    chosen = sorted(chosen, key=lambda c: c['cov'])
    if len(chosen) > n:                       # evenly spaced over coverage
        idx = np.unique(np.linspace(0, len(chosen) - 1, n).round().astype(int))
        chosen = [chosen[i] for i in idx]
    rej = []                                  # round-robin over reasons
    lists = [v for v in rejected.values()]
    while len(rej) < n_rej and any(lists):
        for v in lists:
            if v and len(rej) < n_rej:
                rej.append(v.pop(0))
    return chosen, rej, counts


# --------------------------------------------------------------------------- #
# the first try10 blend, for comparison only
# --------------------------------------------------------------------------- #
def legacy_blend(recipient, donor, mask, k):
    """x' = clip(x * exp(alpha * (log donor - log bg)), 0, 1) for every pixel."""
    lx = donor.clamp(EPS, 1).log()
    cell = max(1, int(round(BG_CELL * donor.shape[-1] / 256)))
    off = lx - skin_background(lx, donor_skin(mask), cell)
    off = torch.stack([dihedral(off[i], int(k[i])) for i in range(len(k))])
    m = torch.stack([dihedral(mask[i], int(k[i])) for i in range(len(k))])
    alpha = _gaussian_blur(m, FEATHER * recipient.shape[-1] / 256).clamp(0, 1)
    out = (recipient.clamp(EPS, 1).log() + alpha * off).exp().clamp(0, 1)
    return torch.where(alpha > 1e-3, out, recipient)


# --------------------------------------------------------------------------- #
# checks
# --------------------------------------------------------------------------- #
def _log_lum_grad(img):
    lum = (0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]).clamp(1e-3, 1).log()
    gx = torch.zeros_like(lum); gy = torch.zeros_like(lum)
    gx[:, 1:] = (lum[:, 1:] - lum[:, :-1]).abs()
    gy[1:, :] = (lum[1:, :] - lum[:-1, :]).abs()
    return (gx ** 2 + gy ** 2).sqrt()


def _clip_frac(out, recipient, inside):
    new = (((out >= 0.999) | (out <= 0.001)) & ~((recipient >= 0.999) | (recipient <= 0.001)))
    return new.any(0)[inside].float().mean().item() if inside.any() else 0.0


def checks(donor, d_mask, recipient, out, m, alpha, k):
    size = recipient.shape[-1]
    diff = (out - recipient).abs()
    untouched = alpha[0] <= 1e-3
    inside = m[0] > 0.5
    spill_px = (~inside) & ~untouched
    d_in = diff[:, inside].mean().item() if inside.any() else float('nan')
    d_spill = diff[:, spill_px].mean().item() if spill_px.any() else 0.0
    d_alpha = _gaussian_blur(d_mask[None], FEATHER * size / 256)[0]
    band_t = (alpha[0] > 0.1) & (alpha[0] < 0.9)
    band_d = (d_alpha[0] > 0.1) & (d_alpha[0] < 0.9)
    g_t, g_d = _log_lum_grad(out), _log_lum_grad(donor)
    seam = (g_t[band_t].mean() / g_d[band_d].mean().clamp(min=1e-6)).item() \
        if band_t.any() and band_d.any() else float('nan')
    _, log_q, _ = lesion_transfer(donor[None], d_mask[None])
    lesion = d_mask[0] > 0.5
    return {
        'outside_max_change': diff[:, untouched].max().item() if untouched.any() else 0.0,
        'changed_frac': (~untouched).float().mean().item(),
        'spill_ratio': d_spill / d_in if d_in and np.isfinite(d_in) else float('nan'),
        'seam_ratio': seam,
        'bright_frac': (log_q[0][:, lesion] < 0).float().mean().item() if lesion.any() else 0.0,
        'clip_frac': _clip_frac(out, recipient, inside),
    }


# --------------------------------------------------------------------------- #
# realised in-batch rate (mirrors Sets.set_epoch + DataLoader(shuffle=True))
# --------------------------------------------------------------------------- #
def realised_rates(groups, info, set_size, batch_sets, ratios, epochs, seed):
    rows = [r for rs in groups.values() for r in rs]
    print(f'[train rate] reading {len(rows)} training patches for the rules ...')
    d_info, h_col = {}, {}
    for r in rows:
        if int(r['label']) == 1:
            di = info.donor(r)
            if di['reason'] is None:
                d_info[id(r)] = di
        else:
            h_col[id(r)] = info.colour(r)
    res = {q: [0, 0] for q in ratios}          # transplanted, healthy
    elig_tot = h_tot = 0
    for ep in range(epochs):
        rng = random.Random(seed + ep)
        chunks = []
        for key in sorted(groups):
            rs = groups[key]
            pos = [r for r in rs if int(r['label'])]
            neg = [r for r in rs if not int(r['label'])]
            rng.shuffle(pos); rng.shuffle(neg)
            ordered = []
            while pos or neg:
                if pos: ordered.append(pos.pop())
                if neg: ordered.append(neg.pop())
            chunks.extend((key, ordered[i:i + set_size])
                          for i in range(0, len(ordered), set_size))
        rng.shuffle(chunks)
        for b in range(0, len(chunks), batch_sets):
            batch = chunks[b:b + batch_sets]
            donors = defaultdict(list)
            for k, rs in batch:
                donors[k].extend(d_info[id(r)] for r in rs if id(r) in d_info)
            nh = ne = 0
            for k, rs in batch:
                for r in rs:
                    if int(r['label']) == 0:
                        nh += 1
                        ne += any(tone_gap(t, h_col[id(r)])[3] is None for t in donors[k])
            elig_tot += ne; h_tot += nh
            for q in ratios:
                res[q][0] += min(int(round(q * nh)), ne); res[q][1] += nh
    return {q: t / max(h, 1) for q, (t, h) in res.items()}, elig_tot / max(h_tot, 1)


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #
def save_page(rows, path, change_col, compare_old, vmax, rejected=False):
    cols = ['diseased donor', 'donor lesion mask', 'healthy recipient', 'blended']
    if compare_old:
        cols.append('previous blend')
    if change_col:
        cols.append(f'mean |blended - recipient| (0-{vmax:g})')
    fig, axes = plt.subplots(len(rows), len(cols), squeeze=False,
                             figsize=(2.6 * len(cols), 2.8 * len(rows)))
    for i, ex in enumerate(rows):
        ims = [ex['donor_img'], ex['donor_mask'], ex['recipient_img'], ex['blended']]
        if compare_old:
            ims.append(ex['old_blended'])
        for j, im in enumerate(ims):
            if im.shape[0] == 1:
                axes[i, j].imshow(im[0].numpy(), cmap='gray', vmin=0, vmax=1)
            else:
                axes[i, j].imshow(im.permute(1, 2, 0).numpy())
        if change_col:
            axes[i, -1].imshow((ex['blended'] - ex['recipient_img']).abs().mean(0).numpy(),
                               cmap='magma', vmin=0, vmax=vmax)
        d = ex['donor']
        axes[i, 0].set_ylabel(f"{d['patient_id']}\n{d['body_region']}", fontsize=8)
        axes[i, 1].set_xlabel(f"cov {ex['cov']:.2f}  bg_resid {ex.get('bg_resid', float('nan')):.2f}",
                              fontsize=8)
        if 'd_chroma' in ex:
            axes[i, 2].set_xlabel(f"colour gap {ex['d_chroma']:.2f}  bright {ex['bright_ratio']:.2f}x"
                                  f"  ITA gap {ex['d_ita']:.0f}", fontsize=8)
        lab = (f"REJECTED: {ex['reason']}" if rejected else
               f"k={ex['k']}  seam {ex['seam_ratio']:.2f}  bright {ex['bright_frac']:.0%}")
        axes[i, 3].set_xlabel(lab, fontsize=8, color='crimson' if rejected else 'black')
        if compare_old:
            axes[i, 4].set_xlabel(f"clipped {ex['old_clip_frac']:.0%} of lesion", fontsize=8)
        for ax in axes[i]:
            ax.set_xticks([]); ax.set_yticks([])
    for j, c in enumerate(cols):
        axes[0, j].set_title(c, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def render(exs, root, size, gen, k_arg, compare_old):
    for ex in exs:
        don = load_rgb(root / ex['donor']['image'], size)
        rec = load_rgb(root / ex['recipient']['image'], size)
        dmk = load_mask(root / ex['donor']['mask'], size)
        k = int(torch.randint(8, (1,), generator=gen)) if k_arg == 'random' else int(k_arg)
        img, m, alpha = blend(rec[None], don[None], dmk[None], [k])
        ex.update(donor_img=don, recipient_img=rec, donor_mask=dmk, k=k,
                  blended=img[0], mask_t=m[0], alpha=alpha[0])
        ex.update(checks(don, dmk, rec, img[0], m[0], alpha[0], k))
        if compare_old:
            old = legacy_blend(rec[None], don[None], dmk[None], [k])[0]
            ex['old_blended'] = old
            ex['old_clip_frac'] = _clip_frac(old, rec, m[0][0] > 0.5)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--data_root', required=True)
    p.add_argument('--out', default='transplant_preview')
    p.add_argument('--split', default='train', choices=['train', 'val', 'test'])
    p.add_argument('--size', type=int, default=256)
    p.add_argument('--n', type=int, default=24, help='accepted examples to show')
    p.add_argument('--n_rejected', type=int, default=12,
                   help='rejected pairs to show (0 = none)')
    p.add_argument('--per_page', type=int, default=6, help='rows per figure')
    p.add_argument('--pool', type=int, default=0,
                   help='candidates to draw before spreading over coverage '
                        '(default 5 * n)')
    p.add_argument('--k', default='random',
                   help="flip/rotation: 'random' (as in training) or 0-7 "
                        "(0 = same orientation as the donor)")
    p.add_argument('--compare_old', action='store_true',
                   help='add a column with the first try10 (clipping) blend')
    p.add_argument('--no_change_col', action='store_true')
    p.add_argument('--change_vmax', type=float, default=0.3)
    p.add_argument('--seed', type=int, default=0)
    # realised-rate estimate (training split)
    p.add_argument('--skip_rate_check', action='store_true')
    p.add_argument('--inject_ratios', type=float, nargs='+', default=[0.25, 0.5, 1.0])
    p.add_argument('--set_size', type=int, default=8)
    p.add_argument('--batch_sets', type=int, default=16)
    p.add_argument('--rate_epochs', type=int, default=3)
    a = p.parse_args()

    root, out = Path(a.data_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    info = PatchInfo(root, a.size)
    groups = read_groups(root, a.split)
    if not groups:
        raise SystemExit(f'no {a.split} rows in {root / "XXXX-34"}')

    exs, rej, counts = pick_examples(groups, info, a.n, rng, a.pool or 5 * a.n,
                                     a.n_rejected)
    if not exs:
        raise SystemExit('no set has a healthy patch and a donor that passes the rules '
                         f'(coverage {TRANSPLANT_COVERAGE}, bg_resid <= {MAX_BG_RESID}, '
                         f'sat_frac <= {MAX_SAT_FRAC}, colour gap <= {MAX_CHROMA_DIFF}, '
                         f'brightness <= {MAX_BRIGHT_RATIO}x)')
    render(exs, root, a.size, gen, a.k, a.compare_old)
    render(rej, root, a.size, gen, a.k, a.compare_old)

    for i in range(0, len(exs), a.per_page):
        save_page(exs[i:i + a.per_page], out / f'transplant_preview_{i // a.per_page:02d}.png',
                  not a.no_change_col, a.compare_old, a.change_vmax)
    for i in range(0, len(rej), a.per_page):
        save_page(rej[i:i + a.per_page], out / f'transplant_rejected_{i // a.per_page:02d}.png',
                  not a.no_change_col, a.compare_old, a.change_vmax, rejected=True)

    fields = ['status', 'reason', 'set_id', 'patient_id', 'body_region', 'donor_image',
              'donor_mask', 'recipient_image', 'cov', 'k', 'd_chroma', 'bright_ratio', 'd_ita',
              'bg_resid', 'sat_frac',
              'outside_max_change', 'changed_frac', 'spill_ratio', 'seam_ratio',
              'bright_frac', 'clip_frac', 'old_clip_frac']
    with (out / 'transplant_preview.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(fields)
        for status, lst in (('accepted', exs), ('rejected', rej)):
            for ex in lst:
                d = ex['donor']
                row = {'status': status, 'reason': ex.get('reason') or '',
                       'set_id': ex['set_id'], 'patient_id': d['patient_id'],
                       'body_region': d['body_region'], 'donor_image': d['image'],
                       'donor_mask': d['mask'], 'recipient_image': ex['recipient']['image']}
                for k in fields[fields.index('cov'):]:
                    v = ex.get(k, '')
                    row[k] = f'{v:.4f}' if isinstance(v, float) else v
                w.writerow([row[k] for k in fields])

    def med(key, lst=exs):
        return float(np.nanmedian([e[key] for e in lst]))
    print(f'[{a.split}] {len(exs)} accepted examples from '
          f"{len({e['donor']['patient_id'] for e in exs})} patients, "
          f"coverage {exs[0]['cov']:.2f}-{exs[-1]['cov']:.2f}; {len(rej)} rejected shown")
    print('  scanned: ' + ', '.join(f'{k} {v}' for k, v in sorted(counts.items())))
    print(f"  max change outside the lesion (must be 0): "
          f"{max(e['outside_max_change'] for e in exs):.2e}")
    print(f"  median changed fraction {med('changed_frac'):.3f}, spill ratio "
          f"{med('spill_ratio'):.3f}, seam ratio {med('seam_ratio'):.2f}, "
          f"bright fraction {med('bright_frac'):.2f}, clipped {med('clip_frac'):.3f}"
          + (f" (previous blend: {med('old_clip_frac'):.3f})" if a.compare_old else ''))
    worst = sorted(exs, key=lambda e: -np.nan_to_num(e['seam_ratio']))[:3]
    print('  highest seam ratios (check these rows): ' + ', '.join(
        f"{e['donor']['patient_id']} {e['seam_ratio']:.2f}" for e in worst))
    print(f'  figures + csv in {out}')

    if not a.skip_rate_check:
        tgroups = groups if a.split == 'train' else read_groups(root, 'train')
        rates, elig = realised_rates(tgroups, info, a.set_size, a.batch_sets,
                                     a.inject_ratios, a.rate_epochs, a.seed)
        print(f'[train rate] set_size {a.set_size}, batch_sets {a.batch_sets}: '
              f'{elig:.3f} of healthy patches have an eligible same-set donor in their batch')
        for q, r in rates.items():
            print(f'  --inject_ratio {q:g} -> realised {r:.3f} of healthy patches')


if __name__ == '__main__':
    main()
