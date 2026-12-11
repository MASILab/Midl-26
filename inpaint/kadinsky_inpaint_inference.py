#!/usr/bin/env python3
"""cgDDI Kandinsky zero-shot and same-set healthy-patch colour-guided inference.

Guidance is POSTPROCESSING, not Kandinsky image conditioning. Both arms use
identical Kandinsky samples; only the guided arm adjusts inpainted skin colour.
Never supplies the paired healthy_reference to either inference arm.

NOTE on batching: KandinskyV22InpaintCombinedPipeline (prior+decoder chained)
is unreliable with list-broadcast batch inputs (image/mask_image/generator
lists) across diffusers versions -- empirically raises
IndexError('list index out of range') inside pipe() for batch_size > 1.
process_batch() therefore calls the pipeline once per sample (scalar args,
single generator) rather than passing length-N lists. --batch-size now only
controls how many samples are grouped before a manifest flush/progress print,
not the diffusion call's internal batch size. This trades simultaneous-batch
GPU throughput for correctness and per-item fault isolation.
"""
import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

MODEL = 'kandinsky-community/kandinsky-2-2-decoder-inpaint'
#   KEEPS ON GENEATING EYES AND NECKS FROM BELOW
# PROMPT = 'A close-up photograph of healthy, smooth normal skin'
# NEGATIVE = "bad anatomy, deformed, ugly, disfigured, lesion, illness, hole, transparent, eye" #'close-up patch of skin with a lesion and/or deformed texture associated with disease'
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
SIZE = (256, 256)


def image_at(path):
    with Image.open(path) as im:
        return im.convert('RGB').resize(SIZE, Image.Resampling.BICUBIC)


def mask_at(path):
    import numpy as np
    from PIL import Image
    from diffusers.image_processor import VaeImageProcessor
    with Image.open(path) as im:
        mask_data = np.asarray(
            im.convert("L").resize(
                (256, 256),
                Image.Resampling.NEAREST
            )
        )
    mask_data_inv = (mask_data > 0).astype(np.float32)
    inv_mask_image_pil = Image.fromarray(
        (mask_data_inv * 255).astype(np.uint8),
        mode="L"
    )
    inv_mask_3d = np.stack(
        [np.array(inv_mask_image_pil)] * 3,
        axis=-1
    )
    inv_mask_image_pil_3d = Image.fromarray(inv_mask_3d)
    # Same blur operation as the authors' example.
    mask_processor = VaeImageProcessor(
        do_normalize=False,
        do_binarize=False,
        do_convert_grayscale=False,
    )
    blurred_mask = mask_processor.blur(
        inv_mask_image_pil_3d,
        blur_factor=6
    )
    return blurred_mask


def valid_png(path):
    try:
        with Image.open(path) as im:
            if im.size != SIZE:
                return False
            im.load()
        return True
    except (OSError, ValueError):
        return False


def atomic_png(im, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.partial.png')
    im.save(tmp)
    os.replace(tmp, path)


def write_csv(path, records, fields):
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    os.replace(tmp, path)


def token(value):
    return hashlib.sha256(value.encode()).hexdigest()


def choose_healthy(row, pools, max_distance_px):
    """Closest independent healthy crop from same photo, patient, set and hand side.

    Coordinates are original-image patch top-left positions. For equal-size crops,
    top-left Euclidean distance equals center-to-center distance.
    Missing photo, hand-side or coordinate metadata means no eligible guidance.
    """
    photo = (row.get('source_photo') or '').strip()
    side = (row.get('hand_side') or '').strip().lower()
    region = (row.get('body_region') or '').strip().lower()
    try:
        x, y = float(row['patch_x']), float(row['patch_y'])
    except (KeyError, ValueError, TypeError):
        return None, None
    if not photo or not side or not region or not np.isfinite([x, y]).all():
        return None, None
    pool = pools.get((row['split'], row['patient_id'], row['set_id']), [])
    forbidden = {row['image'], row.get('healthy_reference', '')}
    source = (row.get('source_image') or '').strip()
    choices = []
    for r in pool:
        if r['image'] in forbidden:
            continue
        if (r.get('source_photo') or '').strip() != photo:
            continue
        if (r.get('hand_side') or '').strip().lower() != side:
            continue
        if (r.get('body_region') or '').strip().lower() != region:
            continue
        if source and (r.get('source_image') or '').strip() == source:
            continue
        try:
            rx, ry = float(r['patch_x']), float(r['patch_y'])
        except (KeyError, ValueError, TypeError):
            continue
        if not np.isfinite([rx, ry]).all():
            continue
        distance = float(np.hypot(rx - x, ry - y))
        if distance <= max_distance_px:
            choices.append((distance, r['image'], r))
    if not choices:
        return None, None
    distance, _, chosen = min(choices, key=lambda t: (t[0], t[1]))
    return chosen, distance


def color_guided(base, guide, mask, amount=0.65, feather=6.0):
    """Shift only inpainted pixels toward guide's median Lab colour.

    Preserve fine structure and all pixels outside the lesion mask. This is a
    heuristic postprocessing experiment, NOT reference-conditioned Kandinsky.
    """
    import cv2
    rgb = np.asarray(base.convert('RGB'), dtype=np.uint8)
    reference = np.asarray(guide.convert('RGB'), dtype=np.uint8)
    binary = np.asarray(mask.convert('L')) > 0
    if not binary.any():
        return base.copy()
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(reference, cv2.COLOR_RGB2LAB).astype(np.float32)
    source_color = np.median(lab[binary], axis=0)
    target_color = np.median(ref_lab.reshape(-1, 3), axis=0)
    offset = target_color - source_color
    offset[0] = np.clip(offset[0], -12, 12)  # limit luminance shifts
    offset[1:] = np.clip(offset[1:], -18, 18)
    softened = cv2.GaussianBlur(binary.astype(np.float32), (0, 0), feather)
    alpha = np.clip(softened * amount, 0, 1) * binary
    lab = np.clip(lab + alpha[..., None] * offset, 0, 255).astype(np.uint8)
    corrected = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    corrected[~binary] = rgb[~binary]
    return Image.fromarray(corrected, 'RGB')


def gallery(rows, out):
    if not rows:
        return
    names = ['Diseased', 'Mask', 'Healthy target', 'Zero-shot', 'Other healthy', 'Guided']
    w, h = 256, 288
    canvas = Image.new('RGB', (len(names) * w, len(rows) * h), 'white')
    d = ImageDraw.Draw(canvas)
    for i, pictures in enumerate(rows):
        for j, (name, pic) in enumerate(zip(names, pictures)):
            d.text((j * w + 5, i * h + 8), name, fill='black')
            canvas.paste(pic, (j * w, i * h + 32))
    canvas.save(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=Path('/workspace/dataset/hands_fake_disease'))
    p.add_argument('--out', type=Path, default=Path('/workspace/experiments/cgddi_inpaint_inference'))
    p.add_argument('--splits', nargs='+', choices=('val', 'test'), default=['val', 'test'])
    p.add_argument('--limit', type=int, default=0, help='Per split; 0=all')
    p.add_argument('--batch-size', type=int, default=2,
                   help='Grouping size for manifest flush / progress print only. '
                        'Each sample is still sent through the Kandinsky pipeline '
                        'individually (see module docstring) -- this does NOT set '
                        'the diffusion call batch size.')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--guidance-amount', type=float, default=0.65)
    p.add_argument('--max-guide-distance-px', type=float, default=384.0,
                   help='Maximum center-to-center distance in original photo pixels')
    p.add_argument('--feather', type=float, default=6.0)
    p.add_argument('--gallery-count', type=int, default=12)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    if a.batch_size < 1 or a.limit < 0 or not 0 <= a.guidance_amount <= 1 or a.feather <= 0 or a.max_guide_distance_px <= 0:
        p.error('Invalid batch size, limit, guidance amount, or feather')
    root, out = a.data_root.resolve(), a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (root / 'XXXX-34').open(newline='', encoding='utf-8-sig') as f:
        metadata = list(csv.DictReader(f))
    pools = defaultdict(list)
    for r in metadata:
        if r['split'] in a.splits and int(r['label']) == 0:
            pools[(r['split'], r['patient_id'], r['set_id'])].append(r)
    selected = [r for r in metadata if r['split'] in a.splits and int(r['label']) == 1]
    selected.sort(key=lambda r: (r['split'], r.get('pair_id', ''), r['image']))
    if a.limit:
        selected = [r for split in a.splits for r in [x for x in selected if x['split'] == split][:a.limit]]
    config = dict(model=MODEL, prompt=PROMPT, negative_prompt=NEGATIVE, size=SIZE,
                  seed=a.seed, batch_size=a.batch_size, guidance_amount=a.guidance_amount,
                  feather=a.feather, max_guide_distance_px=a.max_guide_distance_px,
                  mask='binary, unblurred as used by original notebook',
                  guidance='closest independent healthy patch from same source photo, patient, set, region and hand side',
                  note='No healthy_reference ever supplied as model input or guidance')
    cfg = out / 'config.json'
    if cfg.exists():
        previous = json.loads(cfg.read_text())
        # Batch size is an execution setting, not an inference setting.
        for k in ('batch_size',):
            previous.pop(k, None)
            config.pop(k, None)
        if previous != config:
            raise RuntimeError('Output configuration differs. Use a new --out directory.')
    else:
        cfg.write_text(json.dumps(config, indent=2))
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    from diffusers import AutoPipelineForInpainting
    pipe = AutoPipelineForInpainting.from_pretrained(MODEL, torch_dtype=torch.float16)
    pipe.enable_model_cpu_offload()
    manifest = out / 'manifest.csv'
    fields = ['split', 'pair_id', 'patient_id', 'set_id', 'ita', 'erythema_fraction',
              'coverage_bucket', 'image', 'mask', 'healthy_reference', 'guidance_image',
              'guidance_distance_px', 'guidance_source_photo', 'guidance_hand_side',
              'zero_output', 'guided_output', 'status', 'error']
    records = {}
    if a.resume and manifest.exists():
        with manifest.open(newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                records[(r['split'], r['image'])] = r
    def flush():
        write_csv(manifest, list(records.values()), fields)
    pending = []
    previews = []

    def process_batch(batch):
        """Process a GROUP of samples, but call the diffusion pipeline once
        per sample (scalar prompt/image/mask/generator). The combined
        Kandinsky 2.2 inpaint pipeline (prior+decoder chained) is unreliable
        with list-broadcast batch inputs -- empirically raises
        IndexError('list index out of range') inside pipe() for batch_size>1.
        Calling per-item sidesteps that internal batching path entirely and
        additionally isolates failures to a single sample instead of losing
        the whole group."""
        if not batch:
            return
        for b in batch:
            rec = b['record']
            try:
                pred = pipe(
                    prompt=PROMPT,
                    negative_prompt=NEGATIVE,
                    image=b['source'],
                    mask_image=b['mask'],
                    height=256, width=256,
                    generator=torch.Generator(device='cpu').manual_seed(b['seed']),
                ).images[0]
            except Exception as exc:
                rec['status'] = 'error'
                rec['error'] = repr(exc)
                records[b['key']] = rec
                flush()
                print('Item error:', b['key'], repr(exc), flush=True)
                continue
            try:
                pred = pred.convert('RGB').resize(SIZE)
                atomic_png(pred, b['zero_path'])
                if b['guide'] is not None:
                    guided = color_guided(pred, b['guide'], b['mask'], a.guidance_amount, a.feather)
                    atomic_png(guided, b['guided_path'])
                    rec['status'] = 'both_generated'
                else:
                    guided = Image.new('RGB', SIZE, 'white')
                    rec['status'] = 'zero_only_no_healthy_patch'
                if len(previews) < a.gallery_count:
                    previews.append((b['source'], b['mask'], b['target'], pred,
                                     b['guide'] or Image.new('RGB', SIZE, 'white'), guided))
            except Exception as exc:
                rec['status'], rec['error'] = 'error', repr(exc)
            records[b['key']] = rec
            flush()
            print(rec['split'], rec['pair_id'], rec['status'], flush=True)

    for i, r in enumerate(selected, 1):
        split = r['split']
        pid = r.get('pair_id') or token(r['image'])[:20]
        key = (split, r['image'])
        zero_path = out / 'zero_shot' / split / f'{pid}.png'
        guided_path = out / 'same_set_guided' / split / f'{pid}.png'
        guide_row, guide_distance = choose_healthy(r, pools, a.max_guide_distance_px)
        guide_path = root / guide_row['image'] if guide_row else None
        if guide_path is not None and not valid_png(guide_path):
            guide_row, guide_path, guide_distance = None, None, None
        cov = float(r.get('erythema_fraction') or 0)
        edges = (0.2, 0.4, 0.6, 0.8)
        bucket = ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%'][sum(cov >= x for x in edges)]
        rec = dict(split=split, pair_id=pid, patient_id=r['patient_id'], set_id=r['set_id'],
                   ita=r.get('ita', ''), erythema_fraction=cov, coverage_bucket=bucket,
                   image=r['image'], mask=r['mask'], healthy_reference=r.get('healthy_reference', ''),
                   guidance_image=guide_row['image'] if guide_row else '',
                   guidance_distance_px=round(guide_distance, 2) if guide_distance is not None else '',
                   guidance_source_photo=guide_row.get('source_photo', '') if guide_row else '',
                   guidance_hand_side=guide_row.get('hand_side', '') if guide_row else '',
                   zero_output=zero_path.relative_to(out).as_posix(),
                   guided_output=guided_path.relative_to(out).as_posix() if guide_row else '',
                   status='', error='')
        try:
            source = image_at(root / r['image'])
            mask = mask_at(root / r['mask'])
            target_path = root / r.get('healthy_reference', '')
            target = image_at(target_path) if target_path.is_file() else Image.new('RGB', SIZE, 'white')
            guide = image_at(guide_path) if guide_path else None
            if a.resume and valid_png(zero_path):
                pred = image_at(zero_path)
                if guide is not None and not valid_png(guided_path):
                    atomic_png(color_guided(pred, guide, mask, a.guidance_amount, a.feather), guided_path)
                rec['status'] = 'reused' if guide is None or valid_png(guided_path) else 'error'
                records[key] = rec
                flush()
                if len(previews) < a.gallery_count:
                    guided = image_at(guided_path) if guide is not None and valid_png(guided_path) else Image.new('RGB', SIZE, 'white')
                    previews.append((source, mask, target, pred, guide or Image.new('RGB', SIZE, 'white'), guided))
                continue
            seed = a.seed + int(token(split + '\0' + r['image'])[:8], 16)
            pending.append(dict(source=source, mask=mask, target=target, guide=guide,
                                zero_path=zero_path, guided_path=guided_path, record=rec, key=key, seed=seed))
            if len(pending) >= a.batch_size:
                process_batch(pending)
                pending = []
        except Exception as exc:
            rec['status'], rec['error'] = 'error', repr(exc)
            records[key] = rec
            flush()
            print('ERROR:', split, pid, repr(exc), flush=True)
    process_batch(pending)
    gallery(previews, out / 'gallery.png')
    print(f'Done: {len(records)} rows. Manifest: {manifest}')


if __name__ == '__main__':
    main()