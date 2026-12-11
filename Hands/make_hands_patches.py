#!/usr/bin/env python3
"""Conservative 256px hand-skin patches, MediaPipe box + SAM segmentation.

Requires: numpy, pillow, opencv-python-headless, mediapipe==0.10.21,
          torch, segment-anything (Meta's original SAM), and a SAM checkpoint.

Example:
 python make_hands_patches.py --images /workspace/dataset/Hands \
   --metadata /workspace/dataset/Hands/XXXX-34 \
   --out /workspace/dataset/hands_patches \
   --sam-checkpoint /workspace/models/sam_vit_b_01ec64.pth
"""
import argparse
import csv
import hashlib
import json
import random
import os
import multiprocessing as multiprocessing
from concurrent.futures import ProcessPoolExecutor
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageOps
from segment_anything import sam_model_registry, SamPredictor

COLS = ["set_id", "image", "label", "mask", "patient_id", "body_region",
        "source_photo", "source_mask", "patch_x", "patch_y", "split",
        "has_annotation", "erythema_fraction", "skin_fraction",
        "hand_side", "source_image_name", "age", "gender", "skinColor",
        "accessories", "nailPolish", "irregularities", "mask_method"]


def args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--metadata', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--sam-checkpoint', type=Path, required=True)
    p.add_argument('--sam-model', choices=['vit_b', 'vit_l', 'vit_h'], default='vit_b')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--patch-size', type=int, default=256)
    p.add_argument('--max-per-photo', type=int, default=4)
    p.add_argument('--min-distance', type=int, default=64, help='Minimum top-left separation on either axis')
    p.add_argument('--erosion-px', type=int, default=20)
    p.add_argument('--bbox-padding', type=float, default=0.12)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--exclude-irregularities', action='store_true', help='Optionally exclude photos flagged irregularities')
    p.add_argument('--save-masks', action='store_true', help='Save full conservative masks for audit')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--workers', type=int, default=1, help='Independent SAM/MediaPipe processes; each loads a model')
    p.add_argument('--threads-per-worker', type=int, default=1, help='PyTorch/OpenCV threads in each process')
    return p.parse_args()


def flag(v):
    return str(v).strip().lower() in ('1', 'true', 'yes', 'y')


def parse_aspect(v):
    tokens = re.findall(r'[a-z]+', (v or '').lower())
    surface = next((x for x in tokens if x in ('dorsal', 'palmar')), None)
    side = next((x for x in tokens if x in ('left', 'right')), None)
    return surface, side


def image_index(root):
    idx = defaultdict(list)
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg'):
            idx[p.name.lower()].append(p)
    return idx


def integral(mask):
    return cv2.integral(mask.astype(np.uint8), sdepth=cv2.CV_32S)


def full_windows(mask, size):
    h, w = mask.shape
    if h < size or w < size:
        return np.empty((0, 2), dtype=np.int32)
    ii = integral(mask)
    counts = ii[size:, size:] - ii[:-size, size:] - ii[size:, :-size] + ii[:-size, :-size]
    return np.argwhere(counts == size * size)


def detect_box(hands, rgb, padding):
    h, w = rgb.shape[:2]
    result = hands.process(rgb)
    if not result.multi_hand_landmarks:
        return None
    boxes = []
    for landmarks in result.multi_hand_landmarks:
        xs = [pt.x * w for pt in landmarks.landmark]
        ys = [pt.y * h for pt in landmarks.landmark]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        px, py = max(12, (x1-x0)*padding), max(12, (y1-y0)*padding)
        boxes.append([max(0, int(x0-px)), max(0, int(y0-py)),
                      min(w-1, int(x1+px)), min(h-1, int(y1+py))])
    return max(boxes, key=lambda b: (b[2]-b[0])*(b[3]-b[1]))


def sam_mask(predictor, rgb, box):
    predictor.set_image(rgb)
    masks, scores, _ = predictor.predict(box=np.array(box), multimask_output=True)
    return masks[int(np.argmax(scores))].astype(np.uint8)


def erode(mask, pixels):
    if pixels <= 0:
        return mask.astype(bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*pixels+1, 2*pixels+1))
    return cv2.erode(mask, kernel, iterations=1).astype(bool)


def pick_windows(coords, n, mindist, rng):
    if len(coords) == 0:
        return []
    # Bound search cost on very large images.
    order = rng.choice(len(coords), size=min(len(coords), max(2000, n * 1000)), replace=False)
    selected = []
    for i in order:
        y, x = map(int, coords[i])
        if all(abs(y - sy) >= mindist or abs(x - sx) >= mindist for sy, sx in selected):
            selected.append((y, x))
            if len(selected) >= n:
                break
    return selected



# One SAM model and MediaPipe instance per worker; initialized once, not per image.
_WORKER = {}


def init_worker(checkpoint, model_name, device, threads, padding):
    os.environ['OMP_NUM_THREADS'] = str(threads)
    os.environ['MKL_NUM_THREADS'] = str(threads)
    os.environ['OPENBLAS_NUM_THREADS'] = str(threads)
    os.environ['NUMEXPR_NUM_THREADS'] = str(threads)
    import torch
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    if device == 'cuda':
        torch.cuda.set_device(0)
    model = sam_model_registry[model_name](checkpoint=checkpoint)
    model.to(device=device)
    model.eval()
    _WORKER['predictor'] = SamPredictor(model)
    _WORKER['hands'] = mp.solutions.hands.Hands(
        static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5)
    _WORKER['padding'] = padding


def process_one(task):
    record, path_string, out_string, config = task
    path, out = Path(path_string), Path(out_string)
    name = record['imageName'].strip()
    surface, side = parse_aspect(record['aspectOfHand'])
    try:
        with Image.open(path) as im:
            rgb = np.array(ImageOps.exif_transpose(im).convert('RGB'))
        h, w = rgb.shape[:2]
        size = config['patch_size']
        if min(h, w) < size:
            return [], 'too_small', name
        box = detect_box(_WORKER['hands'], rgb, _WORKER['padding'])
        if box is None:
            return [], 'mediapipe_no_hand', name
        foreground = sam_mask(_WORKER['predictor'], rgb, box)
        safe = erode(foreground, config['erosion_px'])
        coords = full_windows(safe, size)
        if len(coords) == 0:
            return [], 'no_100pct_windows', name
        # Per-image deterministic RNG regardless of worker scheduling.
        digest = hashlib.sha256((name.lower() + str(config['seed'])).encode()).digest()
        seed = int.from_bytes(digest[:8], 'little')
        rng = np.random.default_rng(seed)
        selected = pick_windows(coords, config['max_per_photo'], config['min_distance'], rng)
        if not selected:
            return [], 'no_selected_windows', name
        pid = record['id'].strip()
        stem = Path(name).stem
        unique = hashlib.sha1(str(path).encode()).hexdigest()[:8]
        mask_rel = ''
        if config['save_masks']:
            mask_rel = f'skin_masks/{stem}_{unique}_skin.png'
            Image.fromarray(safe.astype(np.uint8) * 255).save(out / mask_rel)
        rows = []
        for j, (y, x) in enumerate(selected):
            patch_rel = f'patches/{stem}_{unique}_{j:03d}.png'
            Image.fromarray(rgb[y:y+size, x:x+size]).save(out / patch_rel)
            rows.append({
                'set_id': f'{pid}_{surface}', 'image': patch_rel, 'label': 0, 'mask': '',
                'patient_id': pid, 'body_region': surface, 'source_photo': str(path),
                'source_mask': mask_rel, 'patch_x': x, 'patch_y': y,
                'split': '', 'has_annotation': 0, 'erythema_fraction': 0.0,
                'skin_fraction': 1.0, 'hand_side': side, 'source_image_name': name, # ALL HAVE LABEL = 0 AND SKIN-FRACTION = 1 (not a disease dataset)
                'age': record.get('age', ''), 'gender': record.get('gender', ''),
                'skinColor': record.get('skinColor', ''), 'accessories': record.get('accessories', ''),
                'nailPolish': record.get('nailPolish', ''), 'irregularities': record.get('irregularities', ''),
                'mask_method': f"mediapipe_sam_{config['sam_model']}_erode{config['erosion_px']}"
            })
        return rows, 'photos_with_patches', name
    except Exception as e:
        return [], 'processing_error', f'{name}: {type(e).__name__}: {e}'


def main():
    a = args()
    if a.patch_size <= 0 or a.max_per_photo < 1 or a.erosion_px < 0 or a.workers < 1 or a.threads_per_worker < 1 or a.min_distance < 0 or a.limit < 0:
        raise SystemExit('Invalid numeric arguments')
    if a.out.resolve() == a.images.resolve() or a.images.resolve() in a.out.resolve().parents:
        raise SystemExit('Output must be outside the image input directory')
    if (a.out / 'XXXX-34').exists() or ((a.out / 'patches').exists() and any((a.out / 'patches').glob('*.png'))):
        raise SystemExit('Output contains previous results; use a fresh --out directory to avoid stale patches')
    if not a.sam_checkpoint.is_file():
        raise SystemExit(f'SAM checkpoint missing: {a.sam_checkpoint}')
    import torch
    device = 'cuda' if a.device == 'auto' and torch.cuda.is_available() else ('cpu' if a.device == 'auto' else a.device)
    if device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA requested but unavailable')
    if device == 'cuda' and a.workers > 1:
        raise SystemExit('This multiprocessing mode is for CPU. Use --workers 1 for CUDA.')
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'patches').mkdir(exist_ok=True)
    if a.save_masks:
        (a.out / 'skin_masks').mkdir(exist_ok=True)
    idx = image_index(a.images)
    with a.metadata.open(newline='', encoding='utf-8-sig') as f:
        records = list(csv.DictReader(f))
    required = {'id', 'imageName', 'aspectOfHand', 'accessories', 'nailPolish'}
    if not records or not required.issubset(records[0]):
        raise SystemExit(f'Metadata missing required columns: {sorted(required - set(records[0] if records else []))}')
    stats, tasks, seen_names = Counter(), [], set()
    config = dict(patch_size=a.patch_size, max_per_photo=a.max_per_photo,
                  min_distance=a.min_distance, erosion_px=a.erosion_px,
                  save_masks=a.save_masks, seed=a.seed, sam_model=a.sam_model)
    for r in records[:a.limit or None]:
        stats['rows_seen'] += 1
        name = r['imageName'].strip()
        if name.lower() in seen_names:
            stats['duplicate_metadata_image'] += 1
            continue
        seen_names.add(name.lower())
        surface, side = parse_aspect(r['aspectOfHand'])
        if not surface or not side:
            stats['unrecognized_aspect'] += 1
            continue
        if str(r.get('accessories', '')).strip().lower() not in ('0', 'false', 'no'):
            stats['accessories_excluded'] += 1
            continue
        if str(r.get('nailPolish', '')).strip().lower() not in ('0', 'false', 'no'):
            stats['nail_polish_excluded'] += 1
            continue
        if a.exclude_irregularities and flag(r.get('irregularities', 0)):
            stats['irregularities_excluded'] += 1
            continue
        matches = idx.get(name.lower(), [])
        if len(matches) != 1:
            stats['missing_image' if not matches else 'ambiguous_image'] += 1
            continue
        tasks.append((r, str(matches[0]), str(a.out), config))
    rows = []
    # Spawn avoids forking torch / MediaPipe internal state.
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx,
                             initializer=init_worker,
                             initargs=(str(a.sam_checkpoint), a.sam_model, device,
                                       a.threads_per_worker, a.bbox_padding)) as pool:
        for i, (new_rows, status, detail) in enumerate(pool.map(process_one, tasks), 1):
            stats[status] += 1
            if status == 'processing_error':
                print('ERROR', detail, flush=True)
            rows.extend(new_rows)
            if i % 25 == 0 or i == len(tasks):
                print(f'Processed {i}/{len(tasks)} eligible images; patches={len(rows)}', flush=True)
    stats['patches'] = len(rows)
    patients = sorted({r['patient_id'] for r in rows})
    random.Random(a.seed).shuffle(patients)
    n1, n2 = int(.70 * len(patients)), int(.85 * len(patients))
    split_of = {p: ('train' if i < n1 else 'val' if i < n2 else 'test') for i, p in enumerate(patients)}
    for row in rows:
        row['split'] = split_of[row['patient_id']]
    with (a.out / 'XXXX-34').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLS)
        writer.writeheader()
        writer.writerows(rows)
    summary = {'patients': len(patients), 'sets': len({r['set_id'] for r in rows}),
               'patches': len(rows), 'splits': dict(Counter(r['split'] for r in rows)),
               'stats': dict(stats), 'parameters': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}}
    (a.out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print('NOTE: SAM+erosion cannot certify anatomical skin. Visually audit patches.')


if __name__ == '__main__':
    main()
