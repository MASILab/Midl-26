#!/usr/bin/env python3
"""Does the decoder add a grid (checkerboard) or extra fine detail?

try7's val log ends at lap=1.44: its reconstructions carry 44% MORE Laplacian
(fine-detail) energy than the inputs. This tells you which kind of extra it is,
from saved outputs of inference/vae_inference.py, with no model needed:

  lap_ratio   Laplacian energy, output / input. 1 = same fine detail.
  grid_ratio  spectral power at the period-2 and period-4 grid frequencies,
              output / input. ConvTranspose2d(4, 2, 1) upsampling leaves peaks
              exactly there.
  hf_ratio    power of all other high frequencies, output / input.

grid_ratio well above hf_ratio -> checkerboard from the upsampling layers
(fix: nn.Upsample + Conv2d in model.py's UpBlock). Both high -> broad noise.
Also saves the mean log power spectra (input, output, output/input) as a PNG.

Usage:
    python check_checkerboard.py --run /path/experiments/try7_nooverlap
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def luminance(path, size):
    with Image.open(path) as im:
        a = np.asarray(im.convert('RGB').resize((size, size), Image.Resampling.BICUBIC),
                       dtype=np.float64) / 255.0
    return a @ np.array([0.299, 0.587, 0.114])


def laplacian_energy(g):
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float((lap ** 2).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', type=Path, required=True, help='vae_inference.py output dir')
    p.add_argument('--column', default='base_output', choices=['base_output', 'recon_output'])
    p.add_argument('--split', default='test')
    p.add_argument('--limit', type=int, default=300)
    a = p.parse_args()

    config = json.loads((a.run / 'config.json').read_text())
    root, size = Path(config['data_root']), int(config['size'][0])
    with (a.run / 'manifest.csv').open(newline='', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f)
                if r['split'] == a.split and r.get('status') in ('generated', 'reused')]
    rows = rows[:a.limit]
    if not rows:
        raise SystemExit('no usable rows')

    window = np.outer(np.hanning(size), np.hanning(size))
    spec_in, spec_out, lap = np.zeros((size, size)), np.zeros((size, size)), []
    for r in rows:
        g_in, g_out = luminance(root / r['image'], size), luminance(a.run / r[a.column], size)
        lap.append(laplacian_energy(g_out) / max(laplacian_energy(g_in), 1e-12))
        for g, acc in ((g_in, spec_in), (g_out, spec_out)):
            acc += np.abs(np.fft.fftshift(np.fft.fft2((g - g.mean()) * window))) ** 2
    spec_in /= len(rows)
    spec_out /= len(rows)

    c, q = size // 2, size // 4
    grid = np.zeros((size, size), bool)
    for dy, dx in [(0, c), (c, 0), (c, c), (0, q), (q, 0), (q, q), (q, -q)]:
        for sy, sx in [(1, 1), (-1, -1), (1, -1), (-1, 1)]:
            grid[(c + sy * dy) % size, (c + sx * dx) % size] = True
    yy, xx = np.mgrid[:size, :size]
    high = (np.hypot(yy - c, xx - c) > q) & ~grid

    grid_ratio = spec_out[grid].sum() / spec_in[grid].sum()
    hf_ratio = spec_out[high].sum() / spec_in[high].sum()
    print(f'{len(rows)} {a.split} patches, column {a.column}')
    print(f'lap_ratio  (output / input): mean {np.mean(lap):.3f}, median {np.median(lap):.3f}')
    print(f'grid_ratio (output / input): {grid_ratio:.3f}')
    print(f'hf_ratio   (output / input): {hf_ratio:.3f}')
    if grid_ratio > 2 * hf_ratio:
        print('-> grid peaks stand out: checkerboard from the ConvTranspose2d upsampling.')
    elif hf_ratio > 1.2:
        print('-> broad excess high-frequency energy (noise), not a grid.')
    else:
        print('-> no clear excess fine detail in this column.')

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.4))
    panels = [(np.log10(spec_in + 1e-12), 'input (log power)'),
              (np.log10(spec_out + 1e-12), f'{a.column} (log power)'),
              (np.log10((spec_out + 1e-12) / (spec_in + 1e-12)), 'log10(output / input)')]
    for axis, (img, title) in zip(ax, panels):
        im = axis.imshow(img, cmap='magma')
        axis.set_title(title)
        axis.axis('off')
        fig.colorbar(im, ax=axis, fraction=0.046)
    path = a.run / f'spectrum_{a.column}.png'
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f'saved {path}')


if __name__ == '__main__':
    main()
