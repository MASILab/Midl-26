#!/usr/bin/env python3
"""LaMa zero-shot inpainting on whole-hand images from build_whole_images.py.

Output is compatible with compare_runs.py --run NAME=/path:pseudo_healthy_output.

Usage:
    python lama_whole_hand.py \
        --data-root /workspace/dataset/whole_hand_test_v2 \
        --out /workspace/experiments/lama_whole_hand \
        --resume
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

FIELDS = ['split', 'pair_id', 'patient_id', 'image', 'mask',
          'healthy_reference', 'label', 'pseudo_healthy_output', 'status', 'error']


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


def valid_png(path):
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        with Image.open(path) as im:
            im.load()
        return True
    except (OSError, ValueError):
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-root', type=Path, required=True,
                   help='Whole-hand dir from build_whole_images.py')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--eval-size', type=int, default=512,
                   help='Square resize for compare_runs.py metrics (written to config.json)')
    p.add_argument('--gallery-count', type=int, default=12)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()

    root, out = a.data_root.resolve(), a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    with (root / 'XXXX-34').open(newline='', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if int(r.get('label', 0)) == 1]
    if not rows:
        raise SystemExit('No diseased whole-hand images')
    print(f'{len(rows)} diseased images to inpaint', flush=True)

    config = dict(model='SimpleLama pretrained weights',
                  size=[a.eval_size, a.eval_size],
                  data_root=str(root),
                  note='Whole-hand zero-shot LaMa inpainting')
    cfg = out / 'config.json'
    if not cfg.exists():
        cfg.write_text(json.dumps(config, indent=2))

    from simple_lama_inpainting import SimpleLama
    print('Loading SimpleLama...', flush=True)
    model = SimpleLama()

    manifest = out / 'manifest.csv'
    records = {}
    if a.resume and manifest.exists():
        with manifest.open(newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                records[(r['split'], r['pair_id'])] = r

    for i, r in enumerate(rows, 1):
        stem = Path(r['image']).stem
        split = r['split']
        key = (split, stem)
        rel_out = f'pseudo_healthy/{split}/{r["patient_id"]}/{stem}.png'
        out_path = out / rel_out

        rec = dict(split=split, pair_id=stem, patient_id=r['patient_id'],
                   image=r['image'], mask=r['mask'],
                   healthy_reference=r.get('healthy_image', ''),
                   label='1', pseudo_healthy_output=rel_out,
                   status='', error='')

        if a.resume and valid_png(out_path):
            rec['status'] = 'reused'
            records[key] = rec
            if i % 50 == 0:
                write_csv(manifest, records)
            continue

        try:
            with Image.open(root / r['image']) as im:
                diseased = im.convert('RGB')
            with Image.open(root / r['mask']) as im:
                mask_data = np.asarray(im.convert('L'))
            mask_pil = Image.fromarray(
                np.where(mask_data > 0, 255, 0).astype(np.uint8), 'L')

            with torch.inference_mode():
                pred = model(diseased, mask_pil)
            if not isinstance(pred, Image.Image):
                raise TypeError('SimpleLama did not return a PIL image')
            atomic_png(pred.convert('RGB'), out_path)
            rec['status'] = 'generated'
        except Exception as exc:
            rec['status'], rec['error'] = 'error', repr(exc)
            print(f'  ERROR {stem}: {exc}', flush=True)

        records[key] = rec
        if i % 10 == 0 or i == len(rows):
            write_csv(manifest, records)
            print(f'{i}/{len(rows)}', flush=True)

    write_csv(manifest, records)
    n_ok = sum(1 for r in records.values() if r['status'] in ('generated', 'reused'))
    n_err = sum(1 for r in records.values() if r['status'] == 'error')
    print(f'Done: {n_ok} ok, {n_err} errors. Manifest: {manifest}')


if __name__ == '__main__':
    main()
