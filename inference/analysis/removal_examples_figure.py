#!/usr/bin/env python3
"""Publication figures: where our removal beats the inpainting baseline, and where it loses.

For every diseased patch that BOTH runs produced, this scores the pseudo-healthy
output against the pixel-aligned clean reference with the two inside-lesion
metrics from analysis/compare_runs.py -- LPIPS and GMSD, both mask-weighted,
computed with the same kernels -- then picks the patches where our run wins on
BOTH by the randomly selected qualifying margins, and the patches where it loses on both,
also randomly selected. Each patch becomes its own PNG:

    input | healthy reference (clean ground truth) | ours | baseline

Selection rule: a patch is a candidate only when the sign agrees on both
metrics, and candidates must exceed the minimum relative margin on BOTH metrics.
Qualifying candidates are randomly sampled with a reproducible seed. The per-image numbers of every
matched patch are written alongside, so the choice can be audited.

Pixels come from the saved PNGs of both runs (no checkpoint, no decode), so the
per-image values sit within 8-bit rounding of the float-decode numbers in
comparison.csv. Ranking is unaffected; absolute values may differ in the 3rd
decimal.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

import metric_kernels as mk


def read_manifest(path):
    with (Path(path) / 'manifest.csv').open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def matched_rows(ours_dir, other_dir, other_column, split, data_root, frac_range):
    """Patches present in both runs with a mask, a reference and both outputs."""
    lo, hi = frac_range
    data_root = Path(data_root)
    other = {}
    for r in read_manifest(other_dir):
        out = (r.get(other_column) or '').strip()
        if r['split'] == split and out and (Path(other_dir) / out).is_file():
            other[r['pair_id']] = (r, out)

    rows = []
    for r in read_manifest(ours_dir):
        if r['split'] != split or r.get('label') != '1':
            continue
        if r['status'] not in ('generated', 'reused') or r['pair_id'] not in other:
            continue
        mask, ref = (r.get('mask') or '').strip(), (r.get('healthy_reference') or '').strip()
        if not mask or not ref:
            continue
        if not (data_root / mask).is_file() or not (data_root / ref).is_file():
            continue
        if not (Path(ours_dir) / r['base_output']).is_file():
            continue
        try:
            frac = float(r.get('erythema_fraction') or 'nan')
        except ValueError:
            frac = float('nan')
        if not (lo <= frac <= hi):
            continue
        other_row, other_out = other[r['pair_id']]
        rows.append({'pair_id': r['pair_id'], 'patient_id': r['patient_id'],
                     'erythema_fraction': frac,
                     'image': r['image'], 'mask': mask, 'ref': ref,
                     'ours_output': r['base_output'], 'other_output': other_out})
    if not rows:
        raise SystemExit(f'no patch of split {split} is usable in both runs')
    return rows


class Pairs(Dataset):
    """input / reference / mask / our output / baseline output, at one size."""

    def __init__(self, rows, ours_dir, other_dir, data_root, size):
        self.rows = rows
        self.ours_dir, self.other_dir = Path(ours_dir), Path(other_dir)
        self.data_root, self.size = Path(data_root), int(size)

    def __len__(self):
        return len(self.rows)

    def _rgb(self, path):
        with Image.open(path) as im:
            return TF.to_tensor(TF.resize(im.convert('RGB'), [self.size, self.size]))

    def __getitem__(self, i):
        r = self.rows[i]
        with Image.open(self.data_root / r['mask']) as im:
            arr = np.asarray(im.convert('L').resize((self.size, self.size),
                                                    Image.Resampling.NEAREST))
        return {'i': i,
                'x': self._rgb(self.data_root / r['image']),
                'ref': self._rgb(self.data_root / r['ref']),
                'ours': self._rgb(self.ours_dir / r['ours_output']),
                'other': self._rgb(self.other_dir / r['other_output']),
                'mask': torch.from_numpy((arr > 0).astype(np.float32)).unsqueeze(0)}


def texture_energy(images, mask):
    """Mean gradient magnitude of the REFERENCE inside the lesion.

    Some references are near-featureless fields of colour -- no pores, creases
    or hair. On those an inpainter's flat fill is trivially near-perfect, so
    they dominate the worst-case ranking while telling the reader nothing about
    skin. This measures how much real texture a reference has, so such patches
    can be excluded from the figure pool.
    """
    y = images.mean(1, keepdim=True)
    gx = torch.zeros_like(y)
    gy = torch.zeros_like(y)
    gx[..., :, 1:] = y[..., :, 1:] - y[..., :, :-1]
    gy[..., 1:, :] = y[..., 1:, :] - y[..., :-1, :]
    magnitude = (gx.square() + gy.square()).sqrt()
    return mk.masked_mean(magnitude, mask)


@torch.no_grad()
def score(rows, ours_dir, other_dir, data_root, size, device, args, lpips):
    """Per-image inside-lesion LPIPS and GMSD for both runs."""
    loader = DataLoader(Pairs(rows, ours_dir, other_dir, data_root, size),
                        batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    out = {k: np.full(len(rows), np.nan) for k in
           ('ours_lpips', 'ours_gmsd', 'other_lpips', 'other_gmsd', 'ref_texture')}
    done = 0
    for batch in loader:
        idx = batch['i'].numpy()
        ref = batch['ref'].to(device, non_blocking=True)
        mask = batch['mask'].to(device, non_blocking=True)
        out['ref_texture'][idx] = texture_energy(ref, mask).cpu().numpy()
        for tag in ('ours', 'other'):
            img = batch[tag].to(device, non_blocking=True)
            out[f'{tag}_lpips'][idx] = mk.masked_mean(lpips.maps(img, ref), mask).cpu().numpy()
            out[f'{tag}_gmsd'][idx] = mk.gmsd(img, ref, mask).cpu().numpy()
        done += len(idx)
        print(f'  scored {done}/{len(rows)}', flush=True)
    return out


def rank(rows, s, n, want_win, min_margin, seen_patients, pick, rng, texture_floor):
    """Patches where the sign agrees on both metrics, best weaker-margin first.

    The margin is relative, so a patch is not selected merely for having a large
    absolute error. Ranking on the WEAKER margin keeps a figure from resting on
    one metric while the other is a wash.

    At most one figure per patient, across both directions: several panels of
    the same hand read as cherry-picking however the numbers were obtained.

    `pick` chooses between the largest margins ('top') and a seeded draw from
    everything that qualifies ('random'). Random is the more defensible figure
    for a paper -- a representative case rather than the most flattering one --
    and re-rolling the seed gives a different, equally valid draw.
    """
    picks = []
    for i in range(len(rows)):
        values = [s[f'{t}_{m}'][i] for t in ('ours', 'other') for m in ('lpips', 'gmsd')]
        if not np.isfinite(values).all():
            continue
        margins = []
        for metric in ('lpips', 'gmsd'):
            ours, other = s[f'ours_{metric}'][i], s[f'other_{metric}'][i]
            # positive = ours better (both metrics are lower-is-better)
            denom = max(ours, other, 1e-8)
            margins.append((other - ours) / denom if want_win else (ours - other) / denom)
        if min(margins) < min_margin:
            continue
        if s['ref_texture'][i] < texture_floor:
            continue
        picks.append((min(margins), i, margins))
    if pick == 'random':
        rng.shuffle(picks)
    else:
        picks.sort(key=lambda p: -p[0])
    print(f'  {len(picks)} candidate {"win" if want_win else "fail"} patches '
          f'clear the margin and texture floor', flush=True)
    kept = []
    for pick in picks:
        patient = rows[pick[1]]['patient_id']
        if patient in seen_patients:
            continue
        seen_patients.add(patient)
        kept.append(pick)
        if len(kept) == n:
            break
    return kept


def draw(path, panels, mask, outline, dpi):
    """One row of panels, no chrome: titles above, metric line below the methods."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(panels), figsize=(1.85 * len(panels), 2.12))
    contour = mask[0].numpy()
    for ax, (title, image, note) in zip(np.atleast_1d(axes), panels):
        ax.imshow(np.clip(image.permute(1, 2, 0).numpy(), 0, 1), interpolation='lanczos')
        if outline:
            ax.contour(contour, levels=[0.5], colors=['#00E5FF'], linewidths=0.55)
        ax.set_title(title, fontsize=8, pad=4)
        if note:
            ax.set_xlabel(note, fontsize=6.8, labelpad=3, color='#333333')
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
    fig.subplots_adjust(left=0.004, right=0.996, top=0.88, bottom=0.10, wspace=0.03)
    fig.savefig(path, dpi=dpi, bbox_inches='tight', pad_inches=0.012,
                facecolor='white')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ours', default='/workspace-2/experiments/try7_pigrec')
    ap.add_argument('--other', default='/workspace/experiments/lama_inpaint_inference',
                    help='the baseline run directory')
    ap.add_argument('--other_column', default='guided_output',
                    help='manifest column holding the baseline pseudo-healthy PNG')
    ap.add_argument('--ours_label', default='Ours')
    ap.add_argument('--other_label', default='Guided LaMa')
    ap.add_argument('--out', default='/workspace/code/inference/figures/removal_examples')
    ap.add_argument('--data_root', default='/workspace/dataset/hands_fake_disease')
    ap.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    ap.add_argument('--size', type=int, default=256)
    ap.add_argument('--n', type=int, default=20, help='figures per direction')
    ap.add_argument('--lesion_frac', type=float, nargs=2, default=(0.03, 0.40),
                    metavar=('LO', 'HI'))
    ap.add_argument('--min_margin', type=float, default=0.15,
                    help='smallest relative margin, on BOTH metrics, to qualify')
    ap.add_argument('--pick', default='random', choices=['top', 'random'],
                    help="'top' takes the largest margins, 'random' draws from every "
                         'patch that qualifies (use --seed to re-roll)')
    ap.add_argument('--seed', type=int, default=0, help='seed for --pick random')
    ap.add_argument('--min_ref_texture_pct', type=float, default=0.0, metavar='P',
                    help='drop patches whose healthy reference is in the flattest P%% '
                         'by inside-lesion gradient energy. Near-featureless references '
                         'make an inpainter look perfect and say nothing about skin; '
                         '30-40 removes them. 0 keeps everything.')
    ap.add_argument('--no_outline', action='store_true', help='omit the lesion contour')
    ap.add_argument('--dpi', type=int, default=400)
    ap.add_argument('--lpips_net', default='alex', choices=['alex', 'vgg', 'squeeze'])
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--device', default='auto')
    a = ap.parse_args()

    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                          if a.device == 'auto' else a.device)
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)

    rows = matched_rows(a.ours, a.other, a.other_column, a.split, a.data_root, a.lesion_frac)
    print(f'{len(rows)} patches of split {a.split} usable in both runs', flush=True)
    lpips = mk.LPIPS(device, a.lpips_net)
    s = score(rows, a.ours, a.other, a.data_root, a.size, device, a, lpips)

    with (outdir / 'per_image_metrics.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['pair_id', 'patient_id', 'erythema_fraction',
                    'ours_lpips_inside', 'ours_gmsd_inside',
                    'other_lpips_inside', 'other_gmsd_inside', 'ref_texture'])
        for i, r in enumerate(rows):
            w.writerow([r['pair_id'], r['patient_id'], f'{r["erythema_fraction"]:.6f}',
                        f'{s["ours_lpips"][i]:.6f}', f'{s["ours_gmsd"][i]:.6f}',
                        f'{s["other_lpips"][i]:.6f}', f'{s["other_gmsd"][i]:.6f}',
                        f'{s["ref_texture"][i]:.6f}'])

    finite = s['ref_texture'][np.isfinite(s['ref_texture'])]
    texture_floor = (float(np.percentile(finite, a.min_ref_texture_pct))
                     if a.min_ref_texture_pct > 0 and finite.size else -np.inf)
    print(f'  reference texture: p10 {np.percentile(finite, 10):.5f}  '
          f'median {np.median(finite):.5f}  p90 {np.percentile(finite, 90):.5f}'
          + (f'  -> floor {texture_floor:.5f} (p{a.min_ref_texture_pct:g})'
             if np.isfinite(texture_floor) else '  -> no floor'), flush=True)

    data = Pairs(rows, a.ours, a.other, a.data_root, a.size)
    notes, seen_patients = [], set()
    rng = np.random.default_rng(a.seed)
    for kind, want_win in (('win', True), ('fail', False)):
        picks = rank(rows, s, a.n, want_win, a.min_margin, seen_patients,
                     a.pick, rng, texture_floor)
        if len(picks) < a.n:
            print(f'  [warn] only {len(picks)} {kind} patch(es) clear the '
                  f'{a.min_margin:.0%} margin on both metrics', flush=True)
        for rank_i, (weakest, i, margins) in enumerate(picks, start=1):
            item = data[i]
            fmt = lambda t: (f'LPIPS {s[f"{t}_lpips"][i]:.3f}   '
                             f'GMSD {s[f"{t}_gmsd"][i]:.3f}')
            panels = [('Input', item['x'], None),
                      ('Healthy reference', item['ref'], None),
                      (a.ours_label, item['ours'], fmt('ours')),
                      (a.other_label, item['other'], fmt('other'))]
            name = f'{kind}_{rank_i}_{rows[i]["pair_id"]}.png'
            draw(outdir / name, panels, item['mask'], not a.no_outline, a.dpi)
            notes.append(
                f'{name}\n'
                f'    pair_id {rows[i]["pair_id"]}  patient {rows[i]["patient_id"]}  '
                f'lesion {rows[i]["erythema_fraction"]:.3f}\n'
                f'    {a.ours_label}: LPIPS {s["ours_lpips"][i]:.4f}  '
                f'GMSD {s["ours_gmsd"][i]:.4f}\n'
                f'    {a.other_label}: LPIPS {s["other_lpips"][i]:.4f}  '
                f'GMSD {s["other_gmsd"][i]:.4f}\n'
                f'    reference texture {s["ref_texture"][i]:.5f}\n'
                f'    relative margin: LPIPS {margins[0]:+.1%}  GMSD {margins[1]:+.1%}  '
                f'(weaker {weakest:+.1%}, {"ours better" if want_win else "ours worse"})')
            print(f'  wrote {name}', flush=True)

    header = [
        f'Removal examples, {a.split} split: {a.ours_label} vs {a.other_label}.',
        'Inside-lesion LPIPS and GMSD against the pixel-aligned clean reference,',
        'from the saved PNGs of both runs. "win" = ours better on BOTH metrics,',
        '"fail" = ours worse on both; both metrics must clear the margin,',
        f'minimum {a.min_margin:.0%} on each, at most one figure per patient.',
        (f'Chosen at random (seed {a.seed}) from every qualifying patch.'
         if a.pick == 'random' else 'Largest margins.'),
        (f'References in the flattest {a.min_ref_texture_pct:g}% by inside-lesion '
         'gradient energy were excluded.' if a.min_ref_texture_pct > 0 else
         'No reference-texture floor.'), '']
    (outdir / 'selection.txt').write_text('\n'.join(header + notes) + '\n')
    print(f'\nSaved figures, per_image_metrics.csv and selection.txt under {outdir}')


if __name__ == '__main__':
    main()
