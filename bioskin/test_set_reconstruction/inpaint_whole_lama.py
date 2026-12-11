#!/usr/bin/env python3
"""LaMa inpainting on whole-hand images from build_whole_images.py output.

Reads the whole-hand XXXX-34, runs SimpleLama on each diseased image+mask,
and writes output compatible with compare_runs.py --run NAME=/path:COLUMN.

Install: pip install simple-lama-inpainting
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


def atomic_png(im, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.partial.png')
    im.save(tmp, format='PNG')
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True,
                   help='Whole-hand output dir from build_whole_images.py')
    p.add_argument('--out', type=Path, required=True,
                   help='Output directory for LaMa pseudo-healthy images')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--eval-size', type=int, default=512,
                   help='Square size written to config.json for compare_runs.py metrics')
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()

    root = a.data_root.resolve()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    with (root / 'XXXX-34').open(newline='', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if int(r.get('label', 0)) == 1]
    if not rows:
        raise SystemExit('No diseased whole-hand images found in XXXX-34')

    from simple_lama_inpainting import SimpleLama
    lama = SimpleLama()

    fields = ['split', 'pair_id', 'patient_id', 'set_id', 'label',
              'image', 'mask', 'healthy_reference',
              'pseudo_healthy_output', 'status', 'error']

    manifest = out / 'manifest.csv'
    records = []

    for i, r in enumerate(rows, 1):
        diseased_path = root / r['image']
        mask_path = root / r['mask']
        stem = Path(r['image']).stem
        patient = r['patient_id']
        split = r['split']
        rel_out = f'pseudo_healthy/{split}/{patient}/{stem}.png'
        out_path = out / rel_out

        rec = dict(split=split, pair_id=stem, patient_id=patient,
                   set_id=r.get('set_ids', ''), label='1',
                   image=r['image'], mask=r['mask'],
                   healthy_reference=r.get('healthy_image', ''),
                   pseudo_healthy_output=rel_out, status='', error='')

        if a.resume and valid_png(out_path):
            rec['status'] = 'reused'
            records.append(rec)
            continue

        try:
            with Image.open(diseased_path) as im:
                diseased = im.convert('RGB')
            with Image.open(mask_path) as im:
                mask_gray = np.asarray(im.convert('L'))
            mask_pil = Image.fromarray(
                np.where(mask_gray > 0, 255, 0).astype(np.uint8), 'L')

            result = lama(diseased, mask_pil)
            atomic_png(result, out_path)
            rec['status'] = 'generated'
        except Exception as exc:
            rec['status'] = 'error'
            rec['error'] = repr(exc)

        records.append(rec)
        if i % 10 == 0 or i == len(rows):
            tmp = manifest.with_name('manifest.csv.partial')
            with tmp.open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
                w.writeheader()
                w.writerows(records)
            os.replace(tmp, manifest)
            print(f'{i}/{len(rows)}', flush=True)

    tmp = manifest.with_name('manifest.csv.partial')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(records)
    os.replace(tmp, manifest)

    config = {
        'model': 'SimpleLama pretrained weights',
        'size': [a.eval_size, a.eval_size],
        'data_root': str(root),
        'note': 'Whole-hand LaMa inpainting (zero-shot, no reference guidance)',
    }
    (out / 'config.json').write_text(json.dumps(config, indent=2))

    n_ok = sum(1 for r in records if r['status'] in ('generated', 'reused'))
    n_err = sum(1 for r in records if r['status'] == 'error')
    print(f'Done: {n_ok} generated, {n_err} errors out of {len(rows)} images')


if __name__ == '__main__':
    main()
