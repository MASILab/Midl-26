#!/usr/bin/env python3
"""Side-by-side inpainting comparison at a chosen LPIPS-difficulty band.

For every diseased patch common to all four runs (ours + 3 inpainting baselines,
each an output directory of inference/vae_inference.py or an external inpainting
run in the same compare_runs.py manifest convention), the pseudo-healthy output is
scored against the pixel-aligned ground-truth `healthy_reference`: L1, LPIPS
('alex', same convention as compare_runs.py / metric_kernels.py) and GMSD, each
masked to the lesion.

Examples are deliberately NOT the best or worst cases: --pct_lo/--pct_hi (default
40/60) select rows whose OUR OWN lpips_inside falls in that percentile band of our
own distribution over the eligible set, so what's shown is "typical difficulty"
for our model, not cherry-picked. --n examples are then drawn at random (--seed)
from that band.

Panels per example, left to right: Diseased input, Healthy reference (ground
truth), Ours, LaMa, LaMa (whole), cgDDI -- lesion outlined in cyan, same
convention as final_paper/try9_recon_examples.py. A single summary table (mean
L1 / LPIPS / GMSD per model, over the examples actually shown) sits at the very
bottom of the figure.

  python final_paper/inpainting_percentile_panels.py /path/to/my_model_output_dir
  python final_paper/inpainting_percentile_panels.py /path/to/my_model_output_dir \
      --n 8 --pct_lo 25 --pct_hi 75 --out final_paper/inpaint_panels

Outputs --out/:
  NN_<image>.png   one standalone strip per chosen example (no table)
  grid.png         all chosen examples stacked, with the summary table at the bottom
  examples.csv     per-example, per-model metrics + the percentile that selected it
  summary.txt      how many rows were eligible / in-band, and per-model means over
                   the whole band and over the examples actually shown

Keeps every eligible row's images in memory for one pass (same tradeoff as
inference/analysis/visualize_inpainting_comparison.py); fine for a no-overlap test
split of a few hundred patches. Run on XXXX-9 (needs torch + lpips + matplotlib,
e.g. source XXXX-27/XXXX-1/XXXX-30/bin/activate), from this file's
directory or with inference/analysis on PYTHONPATH.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'inference' / 'analysis'))
import metric_kernels as mk  # noqa: E402

OUTLINE = '#00E5FF'  # same lesion-outline color as try9_recon_examples.py

IT = '/XXXX-31/XXXX-11/XXXX-1/workspace-2/inpaint_test_info'
GX = f'{IT}/experiments'
DEFAULT_DATA_ROOT = f'{IT}/dataset/hands_fake_disease_nooverlap'

# display order: (key, title). 'ours' title is filled in from --mine_name.
PANELS = ['input', 'reference', 'ours', 'lama', 'lama_whole', 'cgddi']


# ============================================================================
# Manifest / image loading (same contract as visualize_inpainting_comparison.py)
# ============================================================================

def read_manifest(folder, output_field, splits):
    folder = Path(folder)
    with (folder / 'manifest.csv').open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if output_field not in (reader.fieldnames or []):
            raise ValueError(f'{folder}: missing column {output_field!r} '
                             f'(have: {reader.fieldnames})')
        rows = {}
        for r in reader:
            if r.get('split') not in splits:
                continue
            if (r.get('status') or '').strip() == 'error':
                continue
            # label may be absent (e.g. a bare LaMa manifest): derive from mask presence,
            # same fallback compare_runs.py's read_run_external uses.
            label = (r.get('label') or '').strip()
            if not label:
                label = '1' if (r.get('mask') or '').strip() else '0'
            if label != '1':
                continue
            output = (r.get(output_field) or '').strip()
            image = (r.get('image') or '').strip()
            ref = (r.get('healthy_reference') or '').strip()
            mask = (r.get('mask') or '').strip()
            if not (output and image and ref and mask):
                continue
            if not (folder / output).is_file():
                continue
            key = (r['split'], image)
            rows[key] = {**r, '_output': output}
    if not rows:
        raise SystemExit(f'{folder}: no usable diseased rows for splits {splits}, '
                         f'column {output_field!r}.')
    return rows


def load_rgb(path, size):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB').resize((size, size), Image.Resampling.BILINEAR),
                          dtype=np.uint8).copy()


def load_mask(path, size):
    with Image.open(path) as im:
        return (np.asarray(im.convert('L').resize((size, size), Image.Resampling.NEAREST)) > 0
                ).astype(np.float32)


def to_tensor(arr, device):
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0


# ============================================================================
# Scoring
# ============================================================================

def score_and_load(key, rows_by_run, data_root, size, device, lpips):
    """(scores, images) for one key. scores: name -> {l1, lpips, gmsd}. images: name -> HWC uint8,
    plus 'input'/'reference'/'mask' (mask is HW float32 in {0,1})."""
    ref_row = rows_by_run['ours'][key]
    src = load_rgb(data_root / ref_row['image'], size)
    ref = load_rgb(data_root / ref_row['healthy_reference'], size)
    mask = load_mask(data_root / ref_row['mask'], size)
    if mask.sum() == 0:
        return None
    g = to_tensor(ref, device)
    m = torch.from_numpy(mask.copy()).unsqueeze(0).unsqueeze(0).to(device)
    images = {'input': src, 'reference': ref, 'mask': mask}
    scores = {}
    for name in ('ours', 'lama', 'lama_whole', 'cgddi'):
        row = rows_by_run[name][key]
        arr = load_rgb(Path(row['_dir']) / row['_output'], size)
        images[name] = arr
        b = to_tensor(arr, device)
        l1_map = mk.l1_maps(b, g)
        lp_map = lpips.maps(b, g)
        scores[name] = {
            'l1': float(mk.masked_mean(l1_map, m).item()),
            'lpips': float(mk.masked_mean(lp_map, m).item()),
            'gmsd': float(mk.gmsd(b, g, m).item()),
        }
    return scores, images


# ============================================================================
# Plotting
# ============================================================================

def panel_titles(mine_name):
    return {'input': 'Diseased input', 'reference': 'Healthy reference', 'ours': mine_name,
            'lama': 'LaMa', 'lama_whole': 'LaMa (whole)', 'cgddi': 'cgDDI'}


def draw_row(axes_row, key, images, row_label):
    for j, name in enumerate(PANELS):
        ax = axes_row[j]
        ax.imshow(images[name])
        if 0 < images['mask'].mean() < 1:
            ax.contour(images['mask'], levels=[0.5], colors=[OUTLINE], linewidths=0.8)
        ax.set_xticks([]), ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes_row[0].set_ylabel(row_label, fontsize=8, rotation=90)


def save_strip(path, key, images, titles):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(PANELS), figsize=(1.9 * len(PANELS), 2.1))
    draw_row(axes, key, images, '')
    for j, name in enumerate(PANELS):
        axes[j].set_title(titles[name], fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_grid(path, chosen, titles, table_models, table_rows, n_band, n_total):
    """chosen: list of (key, images, scores, percentile). Image rows on top, one
    summary table (mean per model over `chosen`) at the very bottom."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    n = len(chosen)
    fig = plt.figure(figsize=(1.9 * len(PANELS), 2.0 * n + 1.6))
    gs = fig.add_gridspec(n + 1, len(PANELS), height_ratios=[1] * n + [1.1])
    for i, (key, images, scores, pct) in enumerate(chosen):
        axes_row = [fig.add_subplot(gs[i, j]) for j in range(len(PANELS))]
        draw_row(axes_row, key, images, f'{Path(key[1]).stem}\np{pct:.0f}')
        if i == 0:
            for j, name in enumerate(PANELS):
                axes_row[j].set_title(titles[name], fontsize=9)

    ax = fig.add_subplot(gs[n, :])
    ax.axis('off')
    cell_text = [[f'{row[m]:.4f}' for m in table_models] for row in table_rows]
    table = ax.table(cellText=cell_text,
                     rowLabels=['L1 ↓', 'LPIPS ↓', 'GMSD ↓'],
                     colLabels=[titles[m] for m in table_models],
                     cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.6)
    ax.set_title(f'Mean over the {n} examples shown (of {n_band} in the percentile band, '
                f'{n_total} eligible total)', fontsize=9, pad=12)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ============================================================================
# Main
# ============================================================================

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('my_model', help='Output dir of OUR inference run (inference/vae_inference.py '
                                    'convention: config.json + manifest.csv).')
    p.add_argument('--mine_column', default='base_output',
                   help='Manifest column holding our pseudo-healthy output (default: base_output, '
                        'the disease-removed decode; see compare_runs.py).')
    p.add_argument('--mine_name', default='Ours')
    p.add_argument('--lama', default=f'{GX}/lama_patch_nooverlap')
    p.add_argument('--lama_column', default='guided_output',
                   help='guided_output (mask+context-guided, default) or zero_output (naive).')
    p.add_argument('--lama_whole', default=f'{GX}/lama_whole_hand_patches')
    p.add_argument('--lama_whole_column', default='pseudo_healthy_output')
    p.add_argument('--cgddi', default=f'{GX}/cgddi_whole_hand_patches')
    p.add_argument('--cgddi_column', default='pseudo_healthy_output')
    p.add_argument('--data_root', default=DEFAULT_DATA_ROOT,
                   help='Shared raw dataset root for image / mask / healthy_reference.')
    p.add_argument('--out', default='final_paper/inpaint_panels')
    p.add_argument('--splits', nargs='+', default=['test'], choices=['train', 'val', 'test'])
    p.add_argument('--pct_lo', type=float, default=40.0)
    p.add_argument('--pct_hi', type=float, default=60.0)
    p.add_argument('--n', type=int, default=6, help='Examples to draw from the percentile band.')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--size', type=int, default=256)
    p.add_argument('--lpips_net', default='alex', choices=['alex', 'vgg', 'squeeze'])
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()

    run_dirs = {'ours': Path(args.my_model), 'lama': Path(args.lama),
               'lama_whole': Path(args.lama_whole), 'cgddi': Path(args.cgddi)}
    run_cols = {'ours': args.mine_column, 'lama': args.lama_column,
               'lama_whole': args.lama_whole_column, 'cgddi': args.cgddi_column}
    titles = panel_titles(args.mine_name)

    rows_by_run = {}
    for name, folder in run_dirs.items():
        rows = read_manifest(folder, run_cols[name], args.splits)
        for row in rows.values():
            row['_dir'] = str(folder)
        rows_by_run[name] = rows
        print(f'{name:12s} {folder}: {len(rows)} diseased rows (column {run_cols[name]!r})')

    common = set.intersection(*(set(rows) for rows in rows_by_run.values()))
    data_root = Path(args.data_root)
    eligible = sorted(k for k in common
                      if all((data_root / rows_by_run['ours'][k][f]).is_file()
                             for f in ('image', 'mask', 'healthy_reference')))
    if not eligible:
        raise SystemExit('No shared diseased samples with input/mask/healthy_reference across '
                         'all four runs. Check --data_root and the run directories.')
    print(f'Common diseased samples across all four runs: {len(eligible)}')

    lpips = mk.LPIPS(torch.device(args.device), args.lpips_net)
    scored = {}
    with torch.no_grad():
        for ix, key in enumerate(eligible):
            out = score_and_load(key, rows_by_run, data_root, args.size, args.device, lpips)
            if out is not None:
                scored[key] = out
            if (ix + 1) % 50 == 0:
                print(f'  scored {ix + 1}/{len(eligible)}', flush=True)
    keys = list(scored)
    if not keys:
        raise SystemExit('Every eligible sample had an empty lesion mask; nothing to score.')

    mine_lpips = np.array([scored[k][0]['ours']['lpips'] for k in keys])
    order = np.argsort(mine_lpips)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(order) + 1)
    percentile = 100.0 * (ranks - 0.5) / len(order)

    in_band = [i for i, pc in enumerate(percentile) if args.pct_lo <= pc <= args.pct_hi]
    if not in_band:
        raise SystemExit(f'No samples fall in the {args.pct_lo:.0f}-{args.pct_hi:.0f}th '
                         f"percentile of our own LPIPS over {len(keys)} eligible samples.")
    print(f'In the {args.pct_lo:.0f}-{args.pct_hi:.0f}th percentile band '
         f'(by our own lpips_inside): {len(in_band)} of {len(keys)}')

    rng = np.random.default_rng(args.seed)
    pick = rng.choice(in_band, size=min(args.n, len(in_band)), replace=False)
    pick = sorted(pick, key=lambda i: mine_lpips[i])  # easy -> hard, within the band

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chosen = []
    csvrows = []
    for rank, i in enumerate(pick, 1):
        key = keys[i]
        s, images = scored[key]
        pct = float(percentile[i])
        chosen.append((key, images, s, pct))
        stem = Path(key[1]).stem
        save_strip(out / f'{rank:02d}_{stem}.png', key, images, titles)
        row = {'rank': rank, 'split': key[0], 'image': key[1], 'percentile_ours_lpips': pct}
        for name, vals in s.items():
            for metric, value in vals.items():
                row[f'{name}_{metric}'] = value
        csvrows.append(row)

    with (out / 'examples.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=csvrows[0].keys())
        writer.writeheader()
        writer.writerows(csvrows)

    table_models = ['ours', 'lama', 'lama_whole', 'cgddi']
    shown_mean = [{m: float(np.mean([s[m][metric] for _, _, s, _ in chosen])) for m in table_models}
                 for metric in ('l1', 'lpips', 'gmsd')]
    save_grid(out / 'grid.png', chosen, titles, table_models, shown_mean, len(in_band), len(keys))

    band_mean = {m: {metric: float(np.mean([scored[keys[i]][0][m][metric] for i in in_band]))
                     for metric in ('l1', 'lpips', 'gmsd')} for m in table_models}
    lines = [
        f'Eligible (common diseased, mask+reference present): {len(keys)}',
        f'Percentile band shown: {args.pct_lo:.0f}-{args.pct_hi:.0f}th of our own lpips_inside '
        f'-> {len(in_band)} rows',
        f'Examples drawn (seed {args.seed}): {len(chosen)}',
        '', f"{'model':14s} {'l1 (band)':>10s} {'lpips (band)':>13s} {'gmsd (band)':>12s}",
    ]
    for m in table_models:
        lines.append(f'{titles[m]:14s} {band_mean[m]["l1"]:10.4f} {band_mean[m]["lpips"]:13.4f} '
                     f'{band_mean[m]["gmsd"]:12.4f}')
    (out / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'\nSaved {len(chosen)} example strips, grid.png (with summary table), examples.csv '
         f'and summary.txt to {out}')


if __name__ == '__main__':
    main()
