#!/usr/bin/env python3
"""LaMa inpainting of Hands patches: standard zero-shot and TRUE same-set
reference-guided inference.

Both arms call LaMa directly (no postprocessing/color correction):
  - zero_shot: LaMa(diseased_patch, lesion_mask)
  - same_set_guided: LaMa(concat(diseased_patch, independent_healthy_patch),
                           concat(lesion_mask, all_zero_mask))
    i.e. the independent healthy patch is given to the model DURING inference
    as unmasked side-by-side context; the output is cropped back to the
    original diseased-patch dimensions.

IMPORTANT: side-by-side concatenation is a simple inference-time conditioning
EXPERIMENT. Pretrained LaMa was never trained with this input layout, so
there is NO guarantee it attends to or uses the reference patch in any
meaningful way -- this is not a trained reference-conditioned model, just a
cheap way to test whether an off-the-shelf model's inpainting changes when
given nearby same-patient skin as context.

The diseased patch's paired ground-truth healthy_reference is NEVER used for
inference in either arm; see choose_healthy() and the verification check in
main() for the exclusion guarantee.
"""
import argparse
import csv
import hashlib
import json
import os
import traceback
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

SIZE = (256, 256)
FIELDS = ['split', 'pair_id', 'patient_id', 'set_id', 'ita', 'erythema_fraction',
          'coverage_bucket', 'image', 'mask', 'healthy_reference', 'guidance_image',
          'guidance_distance_px', 'guidance_source_photo', 'guidance_hand_side',
          'zero_output', 'guided_output', 'status', 'error']


def image_at(path):
    with Image.open(path) as im:
        return im.convert('RGB').resize(SIZE, Image.Resampling.BICUBIC)


def mask_at(path):
    """LaMa expects a binary single-channel mask: white=inpaint, black=preserve."""
    with Image.open(path) as im:
        data = np.asarray(im.convert('L').resize(SIZE, Image.Resampling.NEAREST))
    return Image.fromarray(np.where(data > 0, 255, 0).astype(np.uint8), 'L')


def valid_png(path, expected_size=SIZE):
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        with Image.open(path) as im:
            if im.size != expected_size:
                return False
            im.load()
        return True
    except (OSError, ValueError):
        return False


def atomic_png(im, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.partial.png')
    im.save(tmp, format='PNG')
    os.replace(tmp, path)


def write_csv(path, records):
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records.values())
    os.replace(tmp, path)


def token(value):
    return hashlib.sha256(value.encode()).hexdigest()


def choose_healthy(row, pools, max_distance_px):
    """Nearest independent healthy crop in same split/patient/set/photo/region/hand.

    Exclusion guarantees (verified again as a hard runtime check in main()):
      - candidate.image is never the diseased row's own image
      - candidate.image is never equal to row['healthy_reference'] (the
        paired ground-truth healthy counterpart) -- enforced via `forbidden`
      - candidate.source_image is never equal to row['source_image'] (i.e.
        never derived from the same pre-crop source patch), when that field
        is populated for both rows

    Matching keys: split + patient_id + set_id (via the `pools` dict key),
    plus source_photo, hand_side, and body_region (assumed to encode the
    dorsal/palmar surface distinction -- adjust the body_region field
    upstream in XXXX-34 if surface is tracked separately).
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


def verify_guidance_is_independent(row, guide_row):
    """Hard, non-optional second check (independent of choose_healthy's own
    filtering) that the selected guidance patch is NOT the paired
    ground-truth healthy_reference and NOT derived from the same source
    patch as the diseased row. Raises instead of silently skipping, so a
    future change to choose_healthy() cannot quietly reintroduce leakage."""
    if guide_row is None:
        return
    if guide_row['image'] == row['image']:
        raise RuntimeError(f"Guidance patch equals the diseased patch itself: {row['image']}")
    healthy_ref = (row.get('healthy_reference') or '').strip()
    if healthy_ref and guide_row['image'] == healthy_ref:
        raise RuntimeError(
            f"Guidance patch equals the paired ground-truth healthy_reference "
            f"for {row['image']}; this must never be used as inference guidance.")
    src_a = (row.get('source_image') or '').strip()
    src_b = (guide_row.get('source_image') or '').strip()
    if src_a and src_b and src_a == src_b:
        raise RuntimeError(
            f"Guidance patch {guide_row['image']} shares source_image with "
            f"diseased patch {row['image']}; not an independent patch.")


def build_reference_canvas(diseased, guide, mask, blur_sigma=0.0):
    """Side-by-side canvas: diseased patch (left) + independent healthy patch
    (right), fed to LaMa TOGETHER during a single inference call.

    canvas      = [diseased_patch | healthy_patch]   (2W x H)
    canvas_mask = [lesion_mask    | all-zero]         (2W x H)

    The right half's mask is entirely 0 (preserve), so LaMa treats the
    healthy patch as fixed, unmasked context rather than something to
    regenerate; only the lesion region in the left half is generated.
    `blur_sigma` optionally Gaussian-blurs the healthy patch before pasting
    it in, purely to soften its high-frequency content at the seam -- this
    is a heuristic choice with no guarantee it changes what the (untrained
    for this layout) model actually attends to.
    """
    w, h = diseased.size
    guide_rgb = guide.convert('RGB')
    if blur_sigma > 0:
        import cv2
        arr = cv2.GaussianBlur(np.asarray(guide_rgb, dtype=np.uint8), (0, 0), blur_sigma)
        guide_rgb = Image.fromarray(arr, 'RGB')
    canvas = Image.new('RGB', (w * 2, h))
    canvas.paste(diseased.convert('RGB'), (0, 0))
    canvas.paste(guide_rgb, (w, 0))
    canvas_mask = Image.new('L', (w * 2, h), 0)
    canvas_mask.paste(mask, (0, 0))
    return canvas, canvas_mask


def run_lama(model, image, mask, expected_size):
    """Single LaMa forward call with output-shape validation (fails loudly
    instead of silently propagating a malformed result, for both the
    zero-shot and the wider reference-guided canvas calls)."""
    with torch.inference_mode():
        pred = model(image, mask)
    if not isinstance(pred, Image.Image):
        raise TypeError('SimpleLama did not return a PIL image')
    pred = pred.convert('RGB')
    if pred.size != expected_size:
        raise ValueError(f'LaMa output size {pred.size} differs from expected {expected_size}')
    return pred


def gallery(rows, out):
    if not rows:
        return
    names = ['Diseased', 'Mask', 'Healthy target', 'LaMa', 'Other healthy', 'Guided']
    w, h = 256, 288
    canvas = Image.new('RGB', (len(names) * w, len(rows) * h), 'white')
    d = ImageDraw.Draw(canvas)
    for i, pictures in enumerate(rows):
        for j, (name, pic) in enumerate(zip(names, pictures)):
            d.text((j * w + 5, i * h + 8), name, fill='black')
            canvas.paste(pic.convert('RGB'), (j * w, i * h + 32))
    canvas.save(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=Path('/workspace/dataset/hands_fake_disease'))
    p.add_argument('--out', type=Path, default=Path('/workspace/experiments/lama_inpaint_inference'))
    p.add_argument('--splits', nargs='+', choices=('val', 'test'), default=['val', 'test'])
    p.add_argument('--limit', type=int, default=0, help='Per split; 0=all')
    p.add_argument('--batch-size', type=int, default=2, help='Progress grouping only; SimpleLama runs one image at a time')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-guide-distance-px', type=float, default=384.0)
    p.add_argument('--guide-blur-sigma', type=float, default=0.0,
                   help='Optional Gaussian blur (pixels) applied to the healthy '
                        'reference patch before concatenation, to soften its '
                        'high-frequency content at the seam. 0 = no blur.')
    p.add_argument('--gallery-count', type=int, default=12)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    if a.batch_size < 1 or a.limit < 0 or a.max_guide_distance_px <= 0 or a.guide_blur_sigma < 0:
        p.error('Invalid batch size, limit, guide distance, or guide blur sigma')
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
    config = dict(
        model='SimpleLama pretrained weights', size=SIZE, seed=a.seed,
        max_guide_distance_px=a.max_guide_distance_px,
        guide_blur_sigma=a.guide_blur_sigma,
        mask='binary white lesion; no blur',
        guidance=(
            'TRUE inference-time conditioning: nearest independent healthy patch '
            '(same split/photo/patient/set/region/hand side) concatenated '
            'side-by-side with the diseased patch; mask covers only the lesion '
            'region, healthy patch is left fully unmasked as context. Output is '
            'cropped back to the original diseased-patch dimensions. This is an '
            'inference-time conditioning EXPERIMENT on a pretrained model that '
            'was never trained for this input layout -- NOT a trained '
            'reference-conditioned model, and not postprocessing/color '
            'correction.'
        ),
        note='healthy_reference is evaluation-only; the paired ground-truth '
             'healthy_reference is never used as guidance for inference '
             '(see verify_guidance_is_independent).',
    )
    cfg = out / 'config.json'
    if cfg.exists():
        if json.loads(cfg.read_text()) != config:
            raise RuntimeError('Output configuration differs; use a new --out directory')
    else:
        cfg.write_text(json.dumps(config, indent=2))

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    from simple_lama_inpainting import SimpleLama
    print('Loading pretrained SimpleLama...', flush=True)
    model = SimpleLama()
    manifest = out / 'manifest.csv'
    records = {}
    if a.resume and manifest.exists():
        with manifest.open(newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                records[(r['split'], r['image'])] = r

    previews = []
    errors = 0
    canvas_size = (SIZE[0] * 2, SIZE[1])
    for i, r in enumerate(selected, 1):
        split = r['split']
        pid = r.get('pair_id') or token(r['image'])[:20]
        key = (split, r['image'])
        zero_path = out / 'zero_shot' / split / f'{pid}.png'
        guided_path = out / 'same_set_guided' / split / f'{pid}.png'
        guide_row, guide_distance = choose_healthy(r, pools, a.max_guide_distance_px)
        verify_guidance_is_independent(r, guide_row)  # hard fail on leakage, never silently skip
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
                    canvas, canvas_mask = build_reference_canvas(source, guide, mask, a.guide_blur_sigma)
                    canvas_pred = run_lama(model, canvas, canvas_mask, canvas_size)
                    guided_full = canvas_pred.crop((0, 0, SIZE[0], SIZE[1]))
                    atomic_png(guided_full, guided_path)
                rec['status'] = 'reused' if guide is None or valid_png(guided_path) else 'error'
            else:
                pred = run_lama(model, source, mask, SIZE)
                atomic_png(pred, zero_path)
                if guide is not None:
                    canvas, canvas_mask = build_reference_canvas(source, guide, mask, a.guide_blur_sigma)
                    canvas_pred = run_lama(model, canvas, canvas_mask, canvas_size)
                    guided_full = canvas_pred.crop((0, 0, SIZE[0], SIZE[1]))
                    atomic_png(guided_full, guided_path)
                    rec['status'] = 'both_generated'
                else:
                    rec['status'] = 'zero_only_no_healthy_patch'

            if len(previews) < a.gallery_count:
                guided_prev = image_at(guided_path) if guide is not None and valid_png(guided_path) else Image.new('RGB', SIZE, 'white')
                previews.append((source, mask.convert('RGB'), target, pred, guide or Image.new('RGB', SIZE, 'white'), guided_prev))
        except Exception as exc:
            rec['status'], rec['error'] = 'error', repr(exc)
            errors += 1
            traceback.print_exc()
        records[key] = rec
        write_csv(manifest, records)
        if i % a.batch_size == 0 or i == len(selected):
            print(f'{i}/{len(selected)}: {split} {pid} {rec["status"]}', flush=True)
    gallery(previews, out / 'gallery.png')
    summary = dict(total_selected=len(selected), status_counts=dict(Counter(r['status'] for r in records.values())))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    if errors:
        raise SystemExit(f'{errors} image(s) failed; inspect manifest.csv')


if __name__ == '__main__':
    main()