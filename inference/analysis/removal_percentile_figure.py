#!/usr/bin/env python3
"""Typical-case removal figures: every method side by side, one PNG per patch.

Patches are chosen where OUR model is typical, not where it shines: its
per-image L1 (inside the lesion by default) lies between the 40th and 60th
percentile over all paired references. From those, --n patches are drawn at
random (seeded), at most one per patient. Each PNG is one row:

    Input | Healthy reference | Ours | LaMa (Patch) | LaMa (Whole) | cgDDI (Whole)

with L1, LPIPS and GMSD (vs. the healthy reference) under every method.

Metrics come from <comparison>/per_image/<run>.csv, written by compare_runs.py,
so they are the same per-image numbers as the removal table (make_latex_table.py
--std). Images are each run's saved PNGs. --run takes the same NAME=DIR[:COLUMN]
specs as compare_runs.py; the first --run is "ours".

Writes <out>/<rank>_<pair_id>.png and <out>/selection.txt (the percentile band,
every selected patch and its numbers).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as TF

import compare_runs as cr
from make_latex_table import sig
from removal_examples_figure import draw

REGION_COLUMNS = {
    'inside': {'l1': 'l1_inside_lesion', 'lpips': 'lpips_inside_lesion',
               'gmsd': 'gmsd_inside_lesion'},
    'image': {'l1': 'l1_image', 'lpips': 'lpips_image', 'gmsd': 'gmsd_image'},
}


def load_rgb(path, size):
    with Image.open(path) as im:
        return TF.to_tensor(TF.resize(im.convert('RGB'), [size, size]))


def load_mask(path, size):
    with Image.open(path) as im:
        arr = np.asarray(im.convert('L').resize((size, size), Image.Resampling.NEAREST))
    return torch.from_numpy((arr > 0).astype(np.float32)).unsqueeze(0)


def read_per_image(path):
    with Path(path).open(newline='') as f:
        return {r['pair_id']: r for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', action='append', required=True, metavar='NAME=DIR[:COLUMN]',
                    help='as in compare_runs.py; the FIRST is ours')
    ap.add_argument('--labels', nargs='+', required=True,
                    help='column titles, one per --run, same order')
    ap.add_argument('--per_image_dir', required=True,
                    help='<compare_runs --out>/per_image')
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    ap.add_argument('--select_region', default='inside', choices=list(REGION_COLUMNS),
                    help='region of OUR L1 that defines the percentile band (default inside)')
    ap.add_argument('--pct', type=float, nargs=2, default=(40, 60), metavar=('LO', 'HI'))
    ap.add_argument('--stat_region', default='inside', choices=list(REGION_COLUMNS),
                    help='region of the metrics printed under each image')
    ap.add_argument('--n', type=int, default=40,
                    help='patches to draw (default 40); 0 = every patch in the band')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--size', type=int, default=256)
    ap.add_argument('--no_outline', action='store_true', help='omit the lesion contour')
    ap.add_argument('--dpi', type=int, default=400)
    ap.add_argument('--path_map', action='append', default=[], metavar='OLD=NEW',
                    help='as in compare_runs.py, for stale paths in config.json')
    a = ap.parse_args()
    if len(a.labels) != len(a.run):
        ap.error(f'{len(a.run)} --run but {len(a.labels)} --labels')
    cr.add_path_maps(a.path_map)

    # ---- outputs of every run, keyed by pair_id ----------------------------
    names, outputs, data_root = [], {}, None
    for entry in a.run:
        name, rest = entry.split('=', 1)
        path, column = rest.rsplit(':', 1) if ':' in rest else (rest, None)
        if column is None:
            rows, config = cr.read_run(path, [a.split])
            files = {r['pair_id']: Path(path) / r['base_output'] for r in rows if r['label'] == '1'}
        else:
            rows, config = cr.read_run_external(path, column, [a.split])
            files = {r['pair_id']: Path(path) / r['_pseudo_output'] for r in rows}
        if data_root is None:                     # inputs, references, masks: ours
            data_root = Path(config['data_root'])
            info = {r['pair_id']: r for r in rows}
        names.append(name)
        outputs[name] = files
    per_image = {n: read_per_image(Path(a.per_image_dir) / f'{n}.csv') for n in names}

    # ---- the band: OUR L1 between the two percentiles ----------------------
    common = sorted(set.intersection(*(set(per_image[n]) for n in names),
                                     *(set(outputs[n]) for n in names)))
    sel_col = REGION_COLUMNS[a.select_region]['l1']
    ours_l1 = np.array([float(per_image[names[0]][p][sel_col]) for p in common])
    lo, hi = np.percentile(ours_l1, a.pct)
    band = [p for p, v in zip(common, ours_l1) if lo <= v <= hi]
    print(f'{len(common)} references shared by all runs; {names[0]} {sel_col} '
          f'p{a.pct[0]:g}-p{a.pct[1]:g} = [{lo:.4f}, {hi:.4f}] -> {len(band)} patches', flush=True)

    rng = np.random.default_rng(a.seed)
    order = [band[i] for i in rng.permutation(len(band))]
    picked, patients = [], set()
    for p in order:
        pat = per_image[names[0]][p].get('patient_id') or p
        if pat in patients:
            continue
        patients.add(pat)
        picked.append(p)
        if a.n and len(picked) == a.n:
            break

    # ---- one PNG per patch -------------------------------------------------
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = REGION_COLUMNS[a.stat_region]
    where = 'inside lesion' if a.stat_region == 'inside' else 'whole image'
    log = [f'Typical-case removal examples, {a.split} split.',
           f'Selected where {names[0]} {sel_col} is between its p{a.pct[0]:g} and '
           f'p{a.pct[1]:g} ({lo:.4f}-{hi:.4f}) over {len(common)} paired references; '
           f'{len(band)} patches in the band, {len(picked)} drawn at random '
           f'(seed {a.seed}), at most one per patient.',
           f'Metrics under each method: vs. the healthy reference, {where} '
           f'(from {a.per_image_dir}).', '']
    for k, p in enumerate(picked, start=1):
        r = info[p]
        x = load_rgb(data_root / r['image'], a.size)
        ref = load_rgb(data_root / r['healthy_reference'], a.size)
        mask = load_mask(data_root / r['mask'], a.size)
        panels = [('Input', x, None), ('Healthy reference', ref, None)]
        lines = []
        for name, label in zip(names, a.labels):
            m = per_image[name][p]
            l1, lp, gm = (float(m[cols[c]]) for c in ('l1', 'lpips', 'gmsd'))
            panels.append((label, load_rgb(outputs[name][p], a.size),
                           f'L1 {sig(l1)}  GMSD {sig(gm)}\nLPIPS {sig(lp)}'))
            lines.append(f'    {label:<16} L1 {l1:.5f}  LPIPS {lp:.5f}  GMSD {gm:.5f}')
        file = f'{k:02d}_{p}.png'
        draw(out / file, panels, mask, not a.no_outline, a.dpi)
        log += [f'{file}  pair_id {p}  patient {r.get("patient_id", "")}  '
                f'lesion {float(r.get("erythema_fraction") or "nan"):.3f}', *lines]
        print(f'  wrote {file}', flush=True)
    (out / 'selection.txt').write_text('\n'.join(log) + '\n')
    print(f'Saved {len(picked)} PNGs and selection.txt under {out}')


if __name__ == '__main__':
    main()
