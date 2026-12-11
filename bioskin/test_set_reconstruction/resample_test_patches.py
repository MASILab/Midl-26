#!/usr/bin/env python3
"""Re-extract NON-OVERLAPPING 256x256 test patches, reusing the existing skin masks.

The original extractor (make_hands_patches.py) only enforces 64px separation between
patch top-left corners, so 256x256 patches overlap and whole-hand composites look
"mushed". This script re-packs each test photo with true non-overlap (>=256px on one
axis for every pair), producing more usable windows per hand than a post-hoc filter
keeps (capacity ~1.9/photo vs ~1.0 after filtering).

It does NOT re-run SAM/MediaPipe: it reuses the eroded skin masks already saved at
--skin-masks-dir (the same masks build_whole_images.py uses), so it is fast and CPU-only.
Output is a label==0 patch dataset in make_hands_patches.py's schema, ready for
synthetic_erythema.py --data-root <out> --split test. Because EVERY emitted window is
non-overlapping, any subset synthetic_erythema marks diseased is non-overlapping too,
so the downstream whole-hand build runs clean with --overlap error.

Patient/split/body_region/etc. are copied from the source photo's existing rows, so
splits are identical to the original dataset (no patient leakage, trained models stay
valid). Only test-split photos are processed.

Usage:
    python resample_test_patches.py \
        --metadata /workspace/dataset/hands_fake_disease/XXXX-34 \
        --photos-root /workspace-2/dataset/Hands \
        --skin-masks-dir /workspace/dataset/hands_patches_parallel/skin_masks \
        --out /workspace-global/dataset/hands_patches_nooverlap_test \
        --max-per-photo 6
"""
import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

COLS = ["set_id", "image", "label", "mask", "patient_id", "body_region",
        "source_photo", "source_mask", "patch_x", "patch_y", "split",
        "has_annotation", "erythema_fraction", "skin_fraction",
        "hand_side", "source_image_name", "age", "gender", "skinColor",
        "accessories", "nailPolish", "irregularities", "mask_method"]

CARRY = ["patient_id", "body_region", "set_id", "source_mask", "hand_side",
         "source_image_name", "age", "gender", "skinColor", "accessories",
         "nailPolish", "irregularities", "mask_method"]


def full_windows(mask, size):
    """Top-left coords (y, x) of every size x size window that is 100% skin."""
    h, w = mask.shape
    if h < size or w < size:
        return np.empty((0, 2), dtype=np.int32)
    ii = cv2.integral((mask > 0).astype(np.uint8), sdepth=cv2.CV_32S)
    counts = ii[size:, size:] - ii[:-size, size:] - ii[size:, :-size] + ii[:-size, :-size]
    return np.argwhere(counts == size * size)


def pack_nonoverlap(coords, size, n, rng):
    """Maximal set of non-overlapping windows (>=size apart on one axis for every pair).

    Scans candidates top-left-first (row-major), which packs axis-aligned squares far
    better than a random order; the rng only breaks ties so the result is deterministic
    per photo but not biased to a fixed sub-grid.
    """
    if len(coords) == 0:
        return []
    jitter = rng.random(len(coords))
    order = sorted(range(len(coords)),
                   key=lambda i: (int(coords[i][0]), int(coords[i][1]), jitter[i]))
    selected = []
    for i in order:
        y, x = map(int, coords[i])
        if all(abs(y - sy) >= size or abs(x - sx) >= size for sy, sx in selected):
            selected.append((y, x))
            if len(selected) >= n:
                break
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--metadata', type=Path,
                   default=Path('/workspace/dataset/hands_fake_disease/XXXX-34'))
    p.add_argument('--photos-root', type=Path, required=True,
                   help='Directory holding the original Hand_*.jpg photos')
    p.add_argument('--skin-masks-dir', type=Path,
                   default=Path('/workspace/dataset/hands_patches_parallel/skin_masks'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', default='test')
    p.add_argument('--patch-size', type=int, default=256)
    p.add_argument('--max-per-photo', type=int, default=6)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()

    size = a.patch_size
    with a.metadata.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))

    by_photo = defaultdict(list)
    for r in rows:
        if r['split'] == a.split:
            by_photo[r['source_photo']].append(r)
    if not by_photo:
        raise SystemExit(f'No {a.split} rows in {a.metadata}')

    out = a.out.resolve()
    (out / 'patches').mkdir(parents=True, exist_ok=True)

    out_rows = []
    n_photos = n_missing_photo = n_missing_mask = n_no_window = 0
    for photo_str in sorted(by_photo):
        attrs = by_photo[photo_str][0]
        photo = a.photos_root / Path(photo_str).name
        if not photo.is_file():
            n_missing_photo += 1
            continue
        name = photo.stem
        cand = sorted(a.skin_masks_dir.glob(f'{name}_*_skin.png'))
        if not cand:
            n_missing_mask += 1
            continue
        mask = cv2.imread(str(cand[0]), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            n_missing_mask += 1
            continue

        coords = full_windows(mask, size)
        # Deterministic per-photo RNG, independent of iteration order.
        digest = hashlib.sha256((name + str(a.seed)).encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], 'little'))
        selected = pack_nonoverlap(coords, size, a.max_per_photo, rng)
        if not selected:
            n_no_window += 1
            continue

        with Image.open(photo) as im:
            rgb = np.array(ImageOps.exif_transpose(im).convert('RGB'))
        if rgb.shape[:2] != mask.shape:
            raise ValueError(f'Photo {photo.name} {rgb.shape[:2]} != mask {mask.shape}')

        unique = hashlib.sha1(photo_str.encode()).hexdigest()[:8]
        n_photos += 1
        for j, (y, x) in enumerate(selected):
            patch_rel = f'patches/{name}_{unique}_{j:03d}.png'
            Image.fromarray(rgb[y:y+size, x:x+size]).save(out / patch_rel)
            row = {c: attrs.get(c, '') for c in CARRY}
            row.update(set_id=attrs.get('set_id', ''), image=patch_rel, label=0,
                       mask='', source_photo=photo_str, patch_x=x, patch_y=y,
                       split=a.split, has_annotation=0, erythema_fraction=0.0,
                       skin_fraction=1.0)
            out_rows.append({c: row.get(c, '') for c in COLS})

    with (out / 'XXXX-34').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(out_rows)

    print(f'{n_photos} photos -> {len(out_rows)} non-overlapping windows '
          f'({len(out_rows)/max(n_photos,1):.2f}/photo)')
    if n_missing_photo:
        print(f'  skipped {n_missing_photo} photos: source jpg not found under --photos-root')
    if n_missing_mask:
        print(f'  skipped {n_missing_mask} photos: no skin mask')
    if n_no_window:
        print(f'  skipped {n_no_window} photos: no 100%-skin 256x256 window')
    print(f'Wrote {out / "XXXX-34"}')


if __name__ == '__main__':
    main()
