#!/usr/bin/env python3
"""Kandinsky 2.2 whole-hand inpainting, one image at a time, resumable.

Use --reverse to traverse in reverse metadata order and --max-images to cap
attempted pending images. For concurrent jobs, use distinct --out directories.
"""
import argparse
import csv
import json
import os
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MODEL = 'kandinsky-community/kandinsky-2-2-decoder-inpaint'
PROMPT = 'A photograph of healthy, smooth, normal human skin on the hands.'
NEGATIVE = ('face, facial skin, portrait, eye, eyes, eyelid, eyebrow, nose, nostril, '
            'mouth, lips, teeth, tongue, ear, neck, chin, cheek, forehead, facial features, '
            'lesion, erythema, rash, wound, scar, bad anatomy, deformed, disfigured, '
            'artificial texture, plastic skin, distorted skin')
FIELDS = ['split', 'pair_id', 'patient_id', 'image', 'mask', 'healthy_reference',
          'label', 'pseudo_healthy_output', 'status', 'error']


def atomic_png(im, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.partial.png')
    im.save(tmp, format='PNG')
    os.replace(tmp, path)


def valid_png(path, expected_size=None):
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        with Image.open(path) as im:
            im.load()
            return im.mode == 'RGB' and (expected_size is None or im.size == expected_size)
    except (OSError, ValueError):
        return False


def write_csv(path, records):
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records.values())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def prepare_mask(mask_path):
    from diffusers.image_processor import VaeImageProcessor
    with Image.open(mask_path) as im:
        mask_data = np.asarray(im.convert('L'))
    binary = (mask_data > 0).astype(np.uint8) * 255
    rgb = Image.fromarray(np.repeat(binary[..., None], 3, axis=-1), 'RGB')
    processor = VaeImageProcessor(do_normalize=False, do_binarize=False,
                                  do_convert_grayscale=False)
    return processor.blur(rgb, blur_factor=6)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num-inference-steps', type=int, default=50)
    p.add_argument('--eval-size', type=int, default=512)
    p.add_argument('--split', default='test')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--reverse', action='store_true', help='Reverse metadata traversal order')
    p.add_argument('--max-images', type=int, default=0,
                   help='Maximum pending images to attempt; 0 means all')
    a = p.parse_args()
    if a.max_images < 0 or a.num_inference_steps < 1 or a.eval_size < 1:
        p.error('Invalid numeric option')
    root, out = a.data_root.resolve(), a.out.resolve()
    if not (root / 'XXXX-34').is_file():
        p.error(f'Missing XXXX-34 under {root}')
    with (root / 'XXXX-34').open(newline='', encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f)
                if r.get('split') == a.split and int(r.get('label', 0)) == 1]
    if a.reverse:
        rows.reverse()
    if not rows:
        p.error('No diseased images selected')

    out.mkdir(parents=True, exist_ok=True)
    config = dict(model=MODEL, prompt=PROMPT, negative_prompt=NEGATIVE,
                  size=[a.eval_size, a.eval_size], seed=a.seed,
                  num_inference_steps=a.num_inference_steps, data_root=str(root),
                  split=a.split, note='Whole-hand zero-shot Kandinsky 2.2 inpainting')
    cfg = out / 'config.json'
    if cfg.exists():
        old = json.loads(cfg.read_text())
        # Older script omitted split. Treat absent split as test.
        old.setdefault('split', 'test')
        if old != config:
            raise ValueError(f'Existing config differs at {cfg}; use a fresh --out directory')
    else:
        if any(out.iterdir()):
            raise ValueError('Output directory is nonempty but has no config.json')
        cfg.write_text(json.dumps(config, indent=2))

    manifest = out / 'manifest.csv'
    records = {}
    if a.resume and manifest.exists():
        with manifest.open(newline='', encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                records[(r['split'], r['pair_id'])] = r

    pending = []
    reused = 0
    for r in rows:
        stem = Path(r['image']).stem
        key = (r['split'], stem)
        rel_out = f'pseudo_healthy/{r["split"]}/{r["patient_id"]}/{stem}.png'
        rec = dict(split=r['split'], pair_id=stem, patient_id=r['patient_id'],
                   image=r['image'], mask=r['mask'],
                   healthy_reference=r.get('healthy_image') or r.get('healthy_reference', ''),
                   label='1', pseudo_healthy_output=rel_out, status='', error='')
        src = root / r['image']
        if not src.is_file():
            raise FileNotFoundError(src)
        with Image.open(src) as im:
            expected_size = im.size
        if a.resume and valid_png(out / rel_out, expected_size):
            rec['status'] = 'reused'
            records[key] = rec
            reused += 1
        else:
            pending.append((r, rec, key, expected_size))
    if a.max_images:
        pending = pending[:a.max_images]
    write_csv(manifest, records)
    print(f'{len(rows)} diseased rows; {reused} existing valid outputs; '
          f'{len(pending)} pending selected (reverse={a.reverse})', flush=True)
    if not pending:
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    from diffusers import AutoPipelineForInpainting
    print(f'Loading {MODEL}...', flush=True)
    pipe = AutoPipelineForInpainting.from_pretrained(MODEL, torch_dtype=torch.float16)
    pipe.enable_model_cpu_offload()

    failures = 0
    for i, (r, rec, key, orig_size) in enumerate(pending, 1):
        try:
            with Image.open(root / r['image']) as im:
                diseased = im.convert('RGB')
            mask_path = root / r['mask']
            if not mask_path.is_file():
                raise FileNotFoundError(mask_path)
            blurred_mask = prepare_mask(mask_path)
            gen = torch.Generator(device='cpu').manual_seed(a.seed)
            result = pipe(prompt=PROMPT, negative_prompt=NEGATIVE,
                          image=diseased, mask_image=blurred_mask,
                          generator=gen, num_inference_steps=a.num_inference_steps)
            pred = result.images[0].convert('RGB')
            if pred.size != orig_size:
                pred = pred.resize(orig_size, Image.Resampling.LANCZOS)
            atomic_png(pred, out / rec['pseudo_healthy_output'])
            rec['status'] = 'generated'
        except Exception as exc:
            failures += 1
            rec['status'], rec['error'] = 'error', repr(exc)
            print(f'ERROR {r["image"]}: {exc}', flush=True)
            traceback.print_exc()
        records[key] = rec
        write_csv(manifest, records)
        print(f'Processed {i}/{len(pending)} selected; failures={failures}', flush=True)
    print(f'Done: {len(pending)-failures} generated, {reused} reused, '
          f'{failures} failed. Manifest: {manifest}', flush=True)


if __name__ == '__main__':
    main()
