#!/usr/bin/env python3
"""Crop whole-hand inpainting output back to 256x256 patches for apples-to-apples
comparison with patch-level runs in compare_runs.py.

Reads the patch-level metadata (hands_fake_disease) and the whole-hand inpainting
output, crops the pseudo-healthy whole-hand image at each patch's (patch_x, patch_y),
and writes a manifest compatible with compare_runs.py --run NAME=/path:pseudo_healthy_output.

The data_root in config.json points to the PATCH dataset (hands_fake_disease), so
image, mask, and healthy_reference resolve to the same files as try7 / lama_zero.

Usage:
    python crop_whole_to_patches.py \
        --patch-metadata /workspace/dataset/hands_fake_disease/XXXX-34 \
        --whole-metadata /workspace-global/dataset/whole_hand_test/XXXX-34 \
        --inpaint-dir /workspace-global/experiments/lama_whole_hand \
        --inpaint-column pseudo_healthy_output \
        --out /workspace-global/experiments/lama_whole_hand_patches \
        --patch-data-root /workspace/dataset/hands_fake_disease
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


PATCH_SIZE = 256
FIELDS = ['split', 'pair_id', 'patient_id', 'set_id', 'ita', 'erythema_fraction',
          'coverage_bucket', 'image', 'mask', 'healthy_reference', 'label',
          'pseudo_healthy_output', 'status', 'error']


def atomic_png(im, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.partial.png')
    im.save(tmp, format='PNG')
    os.replace(tmp, path)


def write_csv(path, records):
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
        w.writeheader()
        w.writerows(records.values())
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--patch-metadata', type=Path, required=True,
                   help='XXXX-34 from hands_fake_disease')
    p.add_argument('--whole-metadata', type=Path, required=True,
                   help='XXXX-34 from build_whole_images.py output')
    p.add_argument('--inpaint-dir', type=Path, required=True,
                   help='Whole-hand inpainting output (has manifest.csv + pseudo_healthy/)')
    p.add_argument('--inpaint-column', default='pseudo_healthy_output',
                   help='Column in inpaint manifest holding the pseudo-healthy path')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--patch-data-root', type=Path,
                   default=Path('/workspace/dataset/hands_fake_disease'),
                   help='Patch dataset root (written to config.json as data_root)')
    p.add_argument('--splits', nargs='+', default=['test'])
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()

    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    inpaint_dir = a.inpaint_dir.resolve()

    # Read whole-hand metadata: map photo filename -> whole-hand image stem
    with a.whole_metadata.open(newline='', encoding='utf-8') as f:
        whole_rows = list(csv.DictReader(f))
    photo_to_whole = {}
    for r in whole_rows:
        photo_name = Path(r['source_photo']).name
        photo_to_whole[photo_name] = r

    # Read whole-hand inpainting manifest: map whole-hand pair_id -> pseudo-healthy path
    with (inpaint_dir / 'manifest.csv').open(newline='', encoding='utf-8') as f:
        inpaint_rows = {r['pair_id']: r for r in csv.DictReader(f)
                        if r.get('status') in ('generated', 'reused')}

    # Read patch metadata: test diseased patches
    with a.patch_metadata.open(newline='', encoding='utf-8-sig') as f:
        patches = [r for r in csv.DictReader(f)
                   if r['split'] in a.splits and r['label'] == '1']
    patches.sort(key=lambda r: (r['split'], r.get('pair_id', ''), r['image']))
    print(f'{len(patches)} patches to crop', flush=True)

    config = dict(
        model='cropped from whole-hand inpainting',
        size=[PATCH_SIZE, PATCH_SIZE],
        data_root=str(a.patch_data_root.resolve()),
        source_inpaint_dir=str(inpaint_dir),
        source_inpaint_column=a.inpaint_column,
        note='256x256 crops from whole-hand pseudo-healthy images, '
             'for apples-to-apples comparison with patch-level runs',
    )
    cfg = out / 'config.json'
    cfg.write_text(json.dumps(config, indent=2))

    manifest = out / 'manifest.csv'
    records = {}
    if a.resume and manifest.exists():
        with manifest.open(newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                records[(r['split'], r['pair_id'])] = r

    errors = 0
    skipped = 0
    for i, r in enumerate(patches, 1):
        pair_id = r['pair_id']
        split = r['split']
        key = (split, pair_id)
        rel_out = f'pseudo_healthy/{split}/{r["patient_id"]}/{pair_id}.png'
        out_path = out / rel_out

        cov = float(r.get('erythema_fraction') or 0)
        edges = (0.2, 0.4, 0.6, 0.8)
        bucket = ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%'][
            sum(cov >= x for x in edges)]

        rec = dict(split=split, pair_id=pair_id, patient_id=r['patient_id'],
                   set_id=r['set_id'], ita=r.get('ita', ''),
                   erythema_fraction=cov, coverage_bucket=bucket,
                   image=r['image'], mask=r['mask'],
                   healthy_reference=r.get('healthy_reference', ''),
                   label='1', pseudo_healthy_output=rel_out,
                   status='', error='')

        if a.resume and key in records and (out / records[key].get('pseudo_healthy_output', '')).is_file():
            rec['status'] = 'reused'
            records[key] = rec
            continue

        try:
            photo_name = Path(r['source_photo']).name
            whole_row = photo_to_whole.get(photo_name)
            if whole_row is None:
                raise ValueError(f'No whole-hand image for {photo_name}')

            whole_stem = Path(whole_row['image']).stem
            inpaint_row = inpaint_rows.get(whole_stem)
            if inpaint_row is None:
                raise ValueError(f'No inpainting output for whole-hand {whole_stem}')

            pseudo_path = inpaint_dir / inpaint_row[a.inpaint_column]
            if not pseudo_path.is_file():
                raise FileNotFoundError(f'Missing: {pseudo_path}')

            with Image.open(pseudo_path) as im:
                pseudo = ImageOps.exif_transpose(im).convert('RGB')

            x, y = int(r['patch_x']), int(r['patch_y'])
            crop = pseudo.crop((x, y, x + PATCH_SIZE, y + PATCH_SIZE))
            if crop.size != (PATCH_SIZE, PATCH_SIZE):
                raise ValueError(f'Crop size {crop.size} != expected {PATCH_SIZE}x{PATCH_SIZE}')

            atomic_png(crop, out_path)
            rec['status'] = 'generated'
        except Exception as exc:
            rec['status'], rec['error'] = 'error', repr(exc)
            errors += 1
            print(f'  ERROR {pair_id}: {exc}', flush=True)

        records[key] = rec
        if i % 50 == 0 or i == len(patches):
            write_csv(manifest, records)
            print(f'{i}/{len(patches)}', flush=True)

    write_csv(manifest, records)
    n_ok = sum(1 for r in records.values() if r['status'] in ('generated', 'reused'))
    print(f'Done: {n_ok} ok, {errors} errors out of {len(patches)} patches')


if __name__ == '__main__':
    main()
