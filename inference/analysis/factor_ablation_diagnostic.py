#!/usr/bin/env python3
"""Which factor carries the lesion mark? Decode-only factor ablations.

The question: the pseudo-healthy baseline B still shows a faint discolouration
where the lesion was. Is that mark carried by the TEXTURE code T or by the
PIGMENTATION code P? The disease code is ignored entirely here -- every image
below is the baseline branch B = D(T, FiLM(P)), never recon.

What the architecture already says (try7/model.py):
    T = E_t(decolour(X))   a SPATIAL map, skin_dim x skin_hw x skin_hw
    P = pig_head(pool(E_p(X)))   a GLOBAL vector, pig_dim
    B = to_rgb(up2(post_cond(up1(T) * (1 + gamma) + beta))),
        (gamma, beta) = pig_film(P)
P enters as one per-channel affine, constant over space: with skin_dim=2 its
whole effect on the image is 4 scalars. It therefore cannot encode WHERE
anything is. T is spatial, and the decolourized image it reads still shows the
lesion in luminance. So the mark is expected in T; this script shows it, and
measures it, instead of taking it on faith.

The ablations, all decode-only from the saved latents (nothing is re-encoded,
exactly as inference/swaps/inference_swap.py and analysis/compare_runs.py):

  base           B(T, P)                     the model's pseudo-healthy output
  T_lesion_flat  T with the cells under the (dilated) lesion mask replaced by
                 the patch's OWN outside-lesion mean cell, then B(T', P). This
                 is the model's own lesion-texture-dropout fill without the
                 noise term. If the mark disappears here, T carries it.
  P_zero         B(T, 0): pig_film still has a bias, so this is not "no
                 pigmentation" but a fixed canonical tone.
  P_mean         B(T, mean P over healthy patches): the average skin tone.
  P_donor        B(T, P of a healthy patch of a DIFFERENT patient): a real tone
                 swap. If the mark survives all three, P does not carry it.
  T_flat         B(mean_spatial(T), P): structure removed, this patch's overall
                 texture LEVEL and its own tone kept. The closest thing to
                 "pigmentation alone" the decoder admits -- note it is not pure
                 P, since the constant cell value still comes from T.
  T_flat_P_zero  B(mean_spatial(T), 0): neither factor's detail, as a floor.

Also shown: decolour(X) as the texture encoder actually sees it (channel mean at
eval) and one randomized training-time draw, because that image is the reason T
can know about the lesion at all.

The number: the lesion-SITE offset. Skin tone varies across a patch, so the
inside-lesion mean is compared with a surrounding RING (dilated mask minus
mask), not with the whole image, in RGB and as CIEDE2000. The healthy_reference
-- the pixel-aligned clean counterpart -- gives the floor this offset should
reach if the mark were gone.

Caveat: pixel values come from the dataset's 8-bit PNGs and a float decode of
the saved latents, so differences below ~1/255 are not meaningful.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

import metric_kernels as mk
from compare_runs import load_decoder, relocate_config

# Order matters: this is the panel order and the column order in the CSV.
VARIANTS = ('base', 'T_lesion_flat', 'P_zero', 'P_mean', 'P_donor',
            'T_flat', 'T_flat_P_zero')


# ============================================================================
# Loading
# ============================================================================

def read_rows(inference_dir, split):
    with (Path(inference_dir) / 'manifest.csv').open(newline='', encoding='utf-8') as f:
        return [r for r in csv.DictReader(f)
                if r['split'] == split and r['status'] in ('generated', 'reused')]


def pick_rows(rows, data_root, n, seed, lo, hi, pair_ids=None):
    """Diseased rows with a mask, a clean reference and a lesion in the band."""
    data_root = Path(data_root)
    usable = []
    for r in rows:
        if r['label'] != '1' or not (r.get('mask') or '').strip():
            continue
        if not (r.get('healthy_reference') or '').strip():
            continue
        if not (data_root / r['mask']).is_file() or not (data_root / r['healthy_reference']).is_file():
            continue
        try:
            frac = float(r.get('erythema_fraction') or 'nan')
        except ValueError:
            frac = float('nan')
        if pair_ids is None and not (lo <= frac <= hi):
            continue
        usable.append(r)
    if pair_ids:
        wanted = {str(p) for p in pair_ids}
        chosen = [r for r in usable if r['pair_id'] in wanted]
        missing = wanted - {r['pair_id'] for r in chosen}
        if missing:
            raise SystemExit(f'--pair_ids not found among usable rows: {sorted(missing)}')
        return chosen
    if not usable:
        raise SystemExit('no diseased row with both a mask and a reference in the '
                         'requested lesion-fraction band')
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(usable))[:n]
    return [usable[i] for i in sorted(idx)]


def load_image(path, size):
    with Image.open(path) as im:
        return TF.to_tensor(TF.resize(im.convert('RGB'), [size, size]))


def load_mask(path, size):
    with Image.open(path) as im:
        arr = np.asarray(im.convert('L').resize((size, size), Image.Resampling.NEAREST))
    return torch.from_numpy((arr > 0).astype(np.float32)).unsqueeze(0)


def load_latents(inference_dir, row, device):
    with np.load(Path(inference_dir) / row['latent_output']) as npz:
        t = torch.from_numpy(np.asarray(npz['skin'], dtype=np.float32))
        p = torch.from_numpy(np.asarray(npz['pig'], dtype=np.float32))
    return t.unsqueeze(0).to(device), p.unsqueeze(0).to(device)


def healthy_pig_stats(inference_dir, rows, limit, seed):
    """Mean P over healthy patches, and a healthy donor row per patient."""
    healthy = [r for r in rows if r['label'] == '0']
    if not healthy:
        raise SystemExit('no healthy rows in this split: P_mean and P_donor need them')
    rng = np.random.default_rng(seed)
    take = [healthy[i] for i in rng.permutation(len(healthy))[:limit]]
    vectors = []
    for r in take:
        with np.load(Path(inference_dir) / r['latent_output']) as npz:
            vectors.append(np.asarray(npz['pig'], dtype=np.float32))
    return np.stack(vectors).mean(0), healthy


# ============================================================================
# The ablations
# ============================================================================

def cell_mask(mask, hw):
    """The lesion mask at the texture map's resolution, dilated by the pooling.

    This is the model's own rule (Model._lesion_texture_dropout): max-pool the
    mask down to the texture grid, so any cell touching the lesion counts.
    """
    return (F.adaptive_max_pool2d(mask, hw) > 0).float()


def flatten_lesion_cells(t, mask):
    """Texture cells under the lesion replaced by this patch's outside-lesion
    mean cell -- the dropout fill of training, without its noise term."""
    mk_cells = cell_mask(mask, t.shape[-1])
    keep = 1 - mk_cells
    denom = keep.sum((2, 3), keepdim=True).clamp(min=1)
    fill = (t * keep).sum((2, 3), keepdim=True) / denom
    return t * keep + fill * mk_cells


def flatten_all_cells(t):
    """Every texture cell replaced by the patch's spatial mean: no structure."""
    return t.mean((2, 3), keepdim=True).expand_as(t).contiguous()


@torch.no_grad()
def decode_base(model, t, p):
    """The baseline branch B only. mu is zeroed: the disease code takes no part
    in B, and passing zeros keeps the call shape-correct for both modes."""
    z = (torch.zeros(t.shape[0], model.disease_dim, model.disease_hw, model.disease_hw,
                     device=t.device) if model.disease_mode == 'map'
         else torch.zeros(t.shape[0], model.disease_dim, device=t.device))
    out = model.decode(t, p, z, return_parts=True)
    return out[1].clamp(0, 1)


@torch.no_grad()
def variants_for(model, t, p, mask, p_mean, p_donor):
    """Every ablation of one patch, as {name: image}."""
    zero = torch.zeros_like(p)
    t_les = flatten_lesion_cells(t, mask)
    t_flat = flatten_all_cells(t)
    return {
        'base': decode_base(model, t, p),
        'T_lesion_flat': decode_base(model, t_les, p),
        'P_zero': decode_base(model, t, zero),
        'P_mean': decode_base(model, t, p_mean),
        'P_donor': decode_base(model, t, p_donor),
        'T_flat': decode_base(model, t_flat, p),
        'T_flat_P_zero': decode_base(model, t_flat, zero),
    }


# ============================================================================
# The number: lesion-site offset against a surrounding ring
# ============================================================================

def ring_of(mask, width):
    """Dilated mask minus mask: the skin immediately around the lesion."""
    k = 2 * int(width) + 1
    dilated = (F.max_pool2d(mask, k, stride=1, padding=int(width)) > 0).float()
    return (dilated - mask).clamp(0, 1)


def site_offset(image, mask, ring):
    """(RGB L1, CIEDE2000) between the inside-lesion mean and the ring mean.

    This is what "you can still see where the lesion was" amounts to: a colour
    step across the lesion boundary. On the clean reference it is near zero.
    """
    inside = mk.masked_mean_rgb(image, mask)
    around = mk.masked_mean_rgb(image, ring)
    rgb = float(np.abs(inside - around).mean())
    lab_in, lab_out = mk.srgb_to_lab(inside), mk.srgb_to_lab(around)
    return rgb, float(mk.delta_e_2000(lab_in, lab_out)[0])


def localisation(a, b, mask, ring):
    """Mean |a - b| inside the lesion vs in the ring.

    Applied to base vs an ablation it says whether that factor's contribution is
    LOCALISED at the lesion (inside >> ring) or a global shift (inside ~ ring).
    """
    diff = (a - b).abs().mean(1, keepdim=True)
    inside = float((diff * mask).sum() / mask.sum().clamp(min=1))
    around = float((diff * ring).sum() / ring.sum().clamp(min=1))
    return inside, around


# ============================================================================
# Figure
# ============================================================================

def draw_sample(path, panels, mask, title):
    """One figure per lesion. Panels are (label, tensor, kind):

      'img'  a decoded RGB image,
      'gray' the single-channel decolourized view,
      'diff' |a - b| averaged over colour, shown on ITS OWN scale with the peak
             printed in the title. Difference panels answer WHERE a factor acts;
             a shared scale would saturate the global pigmentation shift to
             white and hide exactly that. The magnitudes are in the table.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cols = 7
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.85 * rows))
    axes = np.atleast_2d(axes)
    contour = mask[0, 0].cpu().numpy()
    for ax in axes.ravel():
        ax.axis('off')
    for ax, (label, image, kind) in zip(axes.ravel(), panels):
        a = image[0].permute(1, 2, 0).cpu().numpy() if kind == 'img' \
            else image[0, 0].cpu().numpy()
        if kind == 'diff':
            top = float(np.percentile(a, 99.5)) or 1.0
            ax.imshow(a, cmap='magma', vmin=0, vmax=top)
            label = f'{label}\n(own scale, p99.5 = {top:.4f})'
        else:
            ax.imshow(np.clip(a, 0, 1), cmap=None if kind == 'img' else 'gray',
                      vmin=0, vmax=1)
        ax.contour(contour, levels=[0.5], colors=['#39ff14'], linewidths=0.7)
        ax.set_title(label, fontsize=7.5, pad=4)
    fig.suptitle(f'{title}\ngreen outline = annotated lesion', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=1.6)
    fig.savefig(path, dpi=135)
    plt.close(fig)


# ============================================================================
# Main
# ============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--inference_dir', default='/workspace-2/experiments/try7_pigrec',
                    help='a vae_inference.py output dir (manifest.csv + config.json + latents/)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--data_root', default=None, help='override the run config data_root')
    ap.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    ap.add_argument('--n', type=int, default=6, help='how many sample figures')
    ap.add_argument('--pair_ids', nargs='*', default=None,
                    help='specific manifest pair_id values instead of a random draw')
    ap.add_argument('--n_metrics', type=int, default=128,
                    help='lesions used for the aggregate numbers (0 = only the figures)')
    ap.add_argument('--lesion_frac', type=float, nargs=2, default=(0.02, 0.35),
                    metavar=('LO', 'HI'), help='erythema_fraction band to sample from')
    ap.add_argument('--ring_width', type=int, default=12,
                    help='pixels of skin around the lesion used as the tone reference')
    ap.add_argument('--pig_mean_n', type=int, default=512)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()

    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                          if a.device == 'auto' else a.device)
    torch.manual_seed(a.seed)
    outdir = Path(a.out)
    (outdir / 'samples').mkdir(parents=True, exist_ok=True)

    config = relocate_config(json.loads((Path(a.inference_dir) / 'config.json').read_text()))
    data_root = Path(a.data_root or config['data_root'])
    size = config['size'][0] if isinstance(config['size'], (list, tuple)) else int(config['size'])
    model, _ = load_decoder(config, device)
    # The model's own Decolour module: parameter-free, so it is exactly the
    # transform the texture encoder saw at inference time.
    decolour = model.decolour

    rows = read_rows(a.inference_dir, a.split)
    print(f'{len(rows)} rows in split {a.split}; texture map '
          f'{model.skin_dim}x{model.skin_hw}x{model.skin_hw}, pigmentation vector '
          f'{model.pig_dim} -> {model.skin_dim * 2} FiLM scalars, constant over space',
          flush=True)

    pig_mean, healthy_rows = healthy_pig_stats(a.inference_dir, rows, a.pig_mean_n, a.seed)
    p_mean = torch.from_numpy(pig_mean).unsqueeze(0).to(device)
    rng = np.random.default_rng(a.seed)

    def donor_pig_for(row):
        """P of a healthy patch of a different patient."""
        options = [r for r in healthy_rows if r['patient_id'] != row['patient_id']]
        if not options:
            return p_mean
        pick = options[int(rng.integers(len(options)))]
        with np.load(Path(a.inference_dir) / pick['latent_output']) as npz:
            return torch.from_numpy(np.asarray(npz['pig'], dtype=np.float32)
                                    ).unsqueeze(0).to(device)

    figure_rows = pick_rows(rows, data_root, a.n, a.seed, *a.lesion_frac, a.pair_ids)
    metric_rows = figure_rows
    if a.n_metrics:
        metric_rows = pick_rows(rows, data_root, a.n_metrics, a.seed + 1, *a.lesion_frac)
        for r in figure_rows:                      # the drawn ones always count
            if r not in metric_rows:
                metric_rows.append(r)

    records = []
    for k, row in enumerate(metric_rows):
        x = load_image(data_root / row['image'], size).unsqueeze(0).to(device)
        ref = load_image(data_root / row['healthy_reference'], size).unsqueeze(0).to(device)
        mask = load_mask(data_root / row['mask'], size).unsqueeze(0).to(device)
        ring = ring_of(mask, a.ring_width)
        if float(ring.sum()) < 1 or float(mask.sum()) < 1:
            continue
        t, p = load_latents(a.inference_dir, row, device)
        images = variants_for(model, t, p, mask, p_mean, donor_pig_for(row))

        rec = {'pair_id': row['pair_id'], 'patient_id': row['patient_id'],
               'split': row['split'], 'erythema_fraction': row.get('erythema_fraction', ''),
               'ita': row.get('ita', '')}
        for name, image in (('input', x), ('reference', ref), *images.items()):
            rgb, de = site_offset(image, mask, ring)
            rec[f'site_rgb__{name}'] = rgb
            rec[f'site_de2000__{name}'] = de
        # How localised is each factor's contribution to the baseline?
        for name in ('T_lesion_flat', 'P_zero', 'P_mean', 'P_donor', 'T_flat'):
            inside, around = localisation(images['base'], images[name], mask, ring)
            rec[f'delta_inside__{name}'] = inside
            rec[f'delta_ring__{name}'] = around
            rec[f'delta_ratio__{name}'] = inside / max(around, 1e-8)
        records.append(rec)

        if row in figure_rows:
            gray = decolour(x, randomize=False)
            gray_rand = decolour(x, randomize=True)
            diff = lambda u, v: (u - v).abs().mean(1, keepdim=True)
            panels = [
                ('input X', x, 'img'),
                ('healthy_reference (clean GT)', ref, 'img'),
                ('decolour(X) at eval -- what T sees', gray, 'gray'),
                ('decolour(X) randomized draw', gray_rand, 'gray'),
                ('base B(T,P)', images['base'], 'img'),
                ('B: T lesion cells flattened', images['T_lesion_flat'], 'img'),
                ('B: T flat (no structure)', images['T_flat'], 'img'),
                ('B: P=0 (canonical tone)', images['P_zero'], 'img'),
                ('B: P=mean healthy', images['P_mean'], 'img'),
                ('B: P=donor (other patient)', images['P_donor'], 'img'),
                ('B: T flat + P=0', images['T_flat_P_zero'], 'img'),
                ('|B - reference|', diff(images['base'], ref), 'diff'),
                ('|B - T_lesion_flat| = T acts here',
                 diff(images['base'], images['T_lesion_flat']), 'diff'),
                ('|B - P_mean| = P acts here',
                 diff(images['base'], images['P_mean']), 'diff'),
            ]
            try:
                frac = f'{float(row.get("erythema_fraction")):.3f}'
            except (TypeError, ValueError):
                frac = '?'
            title = (f'{row["pair_id"]}  patient {row["patient_id"]}  {row["split"]}  '
                     f'erythema_fraction={frac}   |   lesion-site dE2000: '
                     f'input {rec["site_de2000__input"]:.2f}  ->  '
                     f'base {rec["site_de2000__base"]:.2f}  ->  '
                     f'T_lesion_flat {rec["site_de2000__T_lesion_flat"]:.2f}   '
                     f'(clean reference floor {rec["site_de2000__reference"]:.2f})')
            draw_sample(outdir / 'samples' / f'{row["pair_id"]}_{row["split"]}.png',
                        panels, mask, title)
            print(f'  [{k + 1}/{len(metric_rows)}] figure for {row["pair_id"]}', flush=True)
        elif (k + 1) % 25 == 0:
            print(f'  [{k + 1}/{len(metric_rows)}] measured', flush=True)

    if not records:
        raise SystemExit('no usable lesion found')

    columns = list(records[0])
    with (outdir / 'offsets.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval='')
        writer.writeheader()
        writer.writerows(records)

    mean = lambda key: float(np.nanmean([r[key] for r in records if key in r]))
    lines = [
        'WHICH FACTOR CARRIES THE LESION MARK -- decode-only factor ablations',
        f'run {a.inference_dir}   split {a.split}   {len(records)} lesions '
        f'({len(figure_rows)} drawn)',
        f'texture T: {model.skin_dim} x {model.skin_hw} x {model.skin_hw} spatial map',
        f'pigmentation P: {model.pig_dim} -> {model.skin_dim * 2} FiLM scalars, '
        'constant over space (it cannot localise anything by construction)',
        '',
        'Every image is the baseline branch B = D(T, FiLM(P)); the disease code '
        'takes no part in it.',
        '',
        'LESION-SITE OFFSET: inside-lesion mean vs a '
        f'{a.ring_width}px ring of skin around it.',
        'The reference row is the floor -- the clean counterpart has no lesion.',
        f'  {"variant":<16}{"RGB L1":>10}{"CIEDE2000":>12}',
    ]
    for name in ('input', 'reference', *VARIANTS):
        lines.append(f'  {name:<16}{mean(f"site_rgb__{name}"):>10.5f}'
                     f'{mean(f"site_de2000__{name}"):>12.3f}')
    lines += [
        '',
        'IS THAT FACTOR LOCALISED AT THE LESION? mean |B - ablation|, inside the',
        'lesion vs in the ring. A localised contribution has inside >> ring; a',
        'global tone change has inside ~ ring (ratio near 1).',
        f'  {"ablation":<16}{"inside":>10}{"ring":>10}{"ratio":>9}',
    ]
    for name in ('T_lesion_flat', 'P_zero', 'P_mean', 'P_donor', 'T_flat'):
        lines.append(f'  {name:<16}{mean(f"delta_inside__{name}"):>10.5f}'
                     f'{mean(f"delta_ring__{name}"):>10.5f}'
                     f'{mean(f"delta_ratio__{name}"):>9.2f}')
    lines += [
        '',
        'Reading it: if flattening T under the lesion drops the site offset towards',
        'the reference floor while neutralising or swapping P leaves it where it was,',
        'the mark is in the TEXTURE map, and P only moves the whole patch.',
        '',
        'Caveats: P=0 is not "no pigmentation" -- pig_film has a bias, so it is a',
        'fixed canonical tone. T_flat keeps this patch mean texture level, so it is',
        'not pure P either. Pixel values are 8-bit PNGs and a float decode, so',
        'differences below ~1/255 mean nothing.',
    ]
    (outdir / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'\nSaved {outdir / "summary.txt"}, {outdir / "offsets.csv"} and '
          f'{len(figure_rows)} figures under {outdir / "samples"}')


if __name__ == '__main__':
    main()
