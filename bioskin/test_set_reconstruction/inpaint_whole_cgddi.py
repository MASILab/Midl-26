#!/usr/bin/env python3
"""Kandinsky 2.2 (cgDDI) inpainting on whole-hand images from build_whole_images.py.

Reads the whole-hand XXXX-34, runs Kandinsky 2.2 decoder-inpaint on each
diseased image+mask, and writes output compatible with compare_runs.py
--run NAME=/path:COLUMN.

Install: pip install diffusers transformers accelerate
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image


MODEL = 'kandinsky-community/kandinsky-2-2-decoder-inpaint'
PROMPT = (
    "A clinical macro photograph of healthy human hand skin, "
    "showing a continuous flat surface of natural skin texture, "
    "fine skin lines, pores, subtle pigmentation and realistic skin creases. "
    "Only the surface of the hand is visible, filling the entire frame, "
    "with consistent natural lighting and no distinct anatomical structures."
)
NEGATIVE = (
    "face, facial skin, portrait, eye, eyes, eyelid, eyebrow, "
    "nose, nostril, mouth, lips, teeth, tongue, "
    "ear, neck, chin, cheek, forehead, facial features, "
    "fingers, fingernails, body parts, "
    "lesion, erythema, rash, wound, scar, "
    "bad anatomy, deformed, disfigured, ugly, "
    "artificial texture, plastic skin, distorted skin"
)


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


def prepare_mask(mask_path):
    """Kandinsky expects RGB mask: white=inpaint, black=keep."""
    from diffusers.image_processor import VaeImageProcessor
    with Image.open(mask_path) as im:
        mask_data = np.asarray(im.convert('L'))
    binary = (mask_data > 0).astype(np.float32)
    mask_pil = Image.fromarray((binary * 255).astype(np.uint8), 'L')
    mask_3d = np.stack([np.array(mask_pil)] * 3, axis=-1)
    mask_rgb = Image.fromarray(mask_3d)
    processor = VaeImageProcessor(
        do_normalize=False, do_binarize=False, do_convert_grayscale=False)
    return processor.blur(mask_rgb, blur_factor=6)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True,
                   help='Whole-hand output dir from build_whole_images.py')
    p.add_argument('--out', type=Path, required=True,
                   help='Output directory for cgDDI pseudo-healthy images')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num-inference-steps', type=int, default=50)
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

    from diffusers import AutoPipelineForInpainting
    pipe = AutoPipelineForInpainting.from_pretrained(
        MODEL, torch_dtype=torch.float16).to(a.device)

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
            blurred_mask = prepare_mask(mask_path)
            gen = torch.Generator(device=a.device).manual_seed(a.seed)
            result = pipe(
                prompt=PROMPT,
                negative_prompt=NEGATIVE,
                image=diseased,
                mask_image=blurred_mask,
                generator=gen,
                num_inference_steps=a.num_inference_steps,
            ).images[0]

            atomic_png(result.resize(diseased.size, Image.Resampling.LANCZOS),
                       out_path)
            rec['status'] = 'generated'
        except Exception as exc:
            rec['status'] = 'error'
            rec['error'] = repr(exc)

        records.append(rec)
        if i % 5 == 0 or i == len(rows):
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
        'model': MODEL,
        'prompt': PROMPT,
        'negative_prompt': NEGATIVE,
        'size': [a.eval_size, a.eval_size],
        'seed': a.seed,
        'num_inference_steps': a.num_inference_steps,
        'data_root': str(root),
        'note': 'Whole-hand Kandinsky 2.2 inpainting (zero-shot)',
    }
    (out / 'config.json').write_text(json.dumps(config, indent=2))

    n_ok = sum(1 for r in records if r['status'] in ('generated', 'reused'))
    n_err = sum(1 for r in records if r['status'] == 'error')
    print(f'Done: {n_ok} generated, {n_err} errors out of {len(rows)} images')


if __name__ == '__main__':
    main()
