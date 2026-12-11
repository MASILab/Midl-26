#!/usr/bin/env python3
"""Blend each synthetic patch toward its source with one global strength lambda.

  python blend.py --aug_list MAIN/<arm>/aug/aug_list.csv --lam 0.5 --root ROOT --out_dir OUT/<arm>_blend0.5/aug

      x_lambda = x_src + lambda * (x_full - x_src),   clipped to [0, 1]

x_full = the row's synthetic patch (`path`, made by generate.py), x_src = its source
patch (ROOT/source_image), both read with generate.load (RGB, resized to 256 x 256).
The rule uses only these two images and the same lambda for every patch: SCCI and
model patches go through exactly the same code, and nothing depends on the generator
(unlike a per-patch lambda chosen from the colour difference). lambda = 1 is the full
swap, lambda = 0 the source itself. Sources, donors, cells and masks are unchanged.

Writes OUT_DIR/images/*.png, OUT_DIR/examples.png (rows: source, full swap, blend) and
OUT_DIR/aug_list.csv: the input columns with `path` = the blended patch, plus
`path_full`, `lam`, `ita_full`; `ita_aug` is recomputed on the blend. ITA here is
generate.py's patch ITA (mean CIELAB L*, b* of the whole patch), the same for every
generator; the log prints, per cell, the mean ITA of source / full swap / blend and the
share of patches whose own ITA falls in the cell's tone group (light = ITA > 28).
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torchvision.utils import save_image

from generate import ita, load
from plan import CUT


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--aug_list', required=True, help="generate.py's aug_list.csv (full swaps)")
    ap.add_argument('--lam', type=float, required=True, help='blend strength in [0, 1]')
    ap.add_argument('--root', required=True, help='patch root (source_image paths are relative to it)')
    ap.add_argument('--out_dir', required=True)
    a = ap.parse_args()
    assert 0 <= a.lam <= 1, '--lam must be in [0, 1]'
    root, out = Path(a.root), Path(a.out_dir)
    (out / 'images').mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(a.aug_list, newline='')))
    assert rows and all(r.get('source_image') and r.get('path') for r in rows), \
        f'{a.aug_list}: needs source_image and path columns'

    written, examples = [], []
    for i, r in enumerate(rows):
        src, full = load(root / r['source_image']), load(r['path'])
        x = (src + a.lam * (full - src)).clamp(0, 1)
        path = out / 'images' / f'{i:05d}_{Path(r["source_image"]).stem}.png'
        save_image(x, path)
        if len(examples) < 8:
            examples.append(torch.stack([src, full, x]))
        written.append({**r, 'path': str(path.resolve()), 'path_full': r['path'], 'lam': a.lam,
                        'ita_full': round(ita(full), 2), 'ita_aug': round(ita(x), 2)})
        if (i + 1) % 200 == 0:
            print(f'{i + 1}/{len(rows)}', flush=True)
    save_image(torch.stack(examples, 1).flatten(0, 1), out / 'examples.png', nrow=len(examples))

    with open(out / 'aug_list.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(written[0]))
        w.writeheader()
        w.writerows(written)
    print(f'lambda {a.lam}: {len(written)} patches from {a.aug_list}')
    for cell in sorted({r['cell'] for r in written}):
        c = [r for r in written if r['cell'] == cell]
        light = cell.split('/')[0] == 'light'
        mean = lambda k: np.mean([float(r[k]) for r in c])
        share = lambda k: np.mean([(float(r[k]) > CUT) == light for r in c])
        print(f'  cell {cell:8s} n={len(c):4d}  mean ITA source {mean("ita_source"):6.1f}  '
              f'full {mean("ita_full"):6.1f}  blend {mean("ita_aug"):6.1f}  |  '
              f'own ITA in the cell\'s tone group: full {share("ita_full"):4.0%}  blend {share("ita_aug"):4.0%}')
    print('wrote', out / 'aug_list.csv')


if __name__ == '__main__':
    main()
