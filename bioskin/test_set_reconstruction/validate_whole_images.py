#!/usr/bin/env python3
"""Validate whole-hand reconstruction output for spatial consistency and correctness.

Checks:
  - Disease mask is entirely within the skin mask (no lesions outside hand)
  - No rectangular seam artifacts (edge gradient analysis)
  - Image alignment between healthy/diseased/mask
  - Patient split integrity
  - Output dimensions match originals
  - Lesion mask spatial consistency with patch coordinates
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def load_skin_mask(photo_name, skin_masks_dir):
    if skin_masks_dir is None:
        return None
    candidates = sorted(skin_masks_dir.glob(f'{photo_name}_*_skin.png'))
    if not candidates:
        return None
    return cv2.imread(str(candidates[0]), cv2.IMREAD_GRAYSCALE)


def measure_seam_energy(image, patch_coords, patch_size=256, border_px=3):
    """Measure edge energy at patch boundaries vs interior to detect rectangular seams."""
    if not patch_coords:
        return 0.0, 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    border_energies = []
    interior_energies = []
    for x, y in patch_coords:
        patch = gray[y:y+patch_size, x:x+patch_size]
        if patch.shape != (patch_size, patch_size):
            continue
        gy, gx = np.gradient(patch)
        energy = np.sqrt(gx**2 + gy**2)
        border_mask = np.zeros((patch_size, patch_size), dtype=bool)
        border_mask[:border_px, :] = True
        border_mask[-border_px:, :] = True
        border_mask[:, :border_px] = True
        border_mask[:, -border_px:] = True
        interior_mask = ~border_mask
        interior_mask[:border_px*2, :] = False
        interior_mask[-border_px*2:, :] = False
        interior_mask[:, :border_px*2] = False
        interior_mask[:, -border_px*2:] = False
        if border_mask.any():
            border_energies.append(float(energy[border_mask].mean()))
        if interior_mask.any():
            interior_energies.append(float(energy[interior_mask].mean()))
    mean_border = np.mean(border_energies) if border_energies else 0.0
    mean_interior = np.mean(interior_energies) if interior_energies else 0.0
    return mean_border, mean_interior


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--synthetic-root', type=Path, required=True)
    p.add_argument('--photos-root', type=Path)
    p.add_argument('--skin-masks-dir', type=Path,
                   default=Path('/workspace/dataset/hands_patches_parallel/skin_masks'))
    p.add_argument('--n', type=int, help='Validate first N images only')
    args = p.parse_args()
    root = args.data_root.resolve()
    syn_root = args.synthetic_root.resolve()

    with (root / 'XXXX-34').open(newline='', encoding='utf-8') as f:
        out_rows = list(csv.DictReader(f))
    with (syn_root / 'XXXX-34').open(newline='', encoding='utf-8') as f:
        syn_rows = list(csv.DictReader(f))

    syn_by_photo = defaultdict(list)
    for r in syn_rows:
        if r['split'] == 'test':
            photo_name = Path(r['source_photo']).name
            syn_by_photo[photo_name].append(r)

    if args.n:
        out_rows = out_rows[:args.n]

    errors = []
    warnings = []
    stats = {
        'total': len(out_rows), 'diseased': 0, 'healthy_only': 0,
        'mask_outside_skin': 0, 'seam_ratio_high': 0,
        'dimension_mismatch': 0, 'missing_files': 0,
    }
    seam_ratios = []
    lesion_outside_skin_fracs = []

    patients_seen = defaultdict(set)

    for idx, r in enumerate(out_rows):
        photo_name = Path(r['source_photo']).name
        label = int(r['label'])
        if label == 1:
            stats['diseased'] += 1
        else:
            stats['healthy_only'] += 1

        # Check patient split integrity
        patients_seen[r['patient_id']].add(r['split'])

        # Check files exist
        for field in ('healthy_image', 'image', 'mask'):
            path = root / r[field]
            if not path.is_file():
                errors.append(f'{photo_name}: missing {field} at {path}')
                stats['missing_files'] += 1
                continue

        healthy_path = root / r['healthy_image']
        composite_path = root / r['image']
        mask_path = root / r['mask']

        if not all(p.is_file() for p in (healthy_path, composite_path, mask_path)):
            continue

        healthy = cv2.imread(str(healthy_path))
        composite = cv2.imread(str(composite_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if healthy is None or composite is None or mask is None:
            errors.append(f'{photo_name}: unreadable output images')
            continue

        # Dimension checks
        expected_h, expected_w = int(r['height']), int(r['width'])
        for name, img in [('healthy', healthy), ('composite', composite)]:
            if img.shape[:2] != (expected_h, expected_w):
                errors.append(f'{photo_name}: {name} shape {img.shape[:2]} != expected {(expected_h, expected_w)}')
                stats['dimension_mismatch'] += 1
        if mask.shape != (expected_h, expected_w):
            errors.append(f'{photo_name}: mask shape {mask.shape} != expected {(expected_h, expected_w)}')
            stats['dimension_mismatch'] += 1

        # Alignment: healthy and composite should differ only where mask is nonzero (and patch regions)
        if healthy.shape == composite.shape:
            diff = np.abs(composite.astype(float) - healthy.astype(float))
            outside_mask = mask == 0
            # Some diff is expected from healthy patch blending, but should be small
            diff_outside = diff[outside_mask].mean() if outside_mask.any() else 0.0
            if diff_outside > 5.0:
                warnings.append(f'{photo_name}: mean diff outside mask = {diff_outside:.2f} (expected < 5)')

        # Check disease mask vs skin mask
        skin_mask = load_skin_mask(Path(r['source_photo']).stem, args.skin_masks_dir)
        if skin_mask is not None and skin_mask.shape == mask.shape:
            lesion_outside_skin = np.count_nonzero(mask[skin_mask == 0])
            total_lesion = np.count_nonzero(mask)
            if total_lesion > 0:
                frac = lesion_outside_skin / total_lesion
                lesion_outside_skin_fracs.append(frac)
                if frac > 0.01:
                    errors.append(f'{photo_name}: {frac:.1%} of lesion pixels outside skin mask')
                    stats['mask_outside_skin'] += 1
            elif label == 1:
                warnings.append(f'{photo_name}: labeled diseased but mask is empty')
        elif skin_mask is not None and skin_mask.shape != mask.shape:
            warnings.append(f'{photo_name}: skin mask shape mismatch, skipping skin check')

        # Seam analysis
        syn_patches = syn_by_photo.get(photo_name, [])
        patch_coords = [(int(p['patch_x']), int(p['patch_y'])) for p in syn_patches]
        if patch_coords and composite is not None:
            border_e, interior_e = measure_seam_energy(composite, patch_coords)
            ratio = border_e / max(interior_e, 1e-6)
            seam_ratios.append(ratio)
            if ratio > 2.0:
                warnings.append(f'{photo_name}: seam ratio {ratio:.2f} (border/interior gradient energy)')
                stats['seam_ratio_high'] += 1

    # Patient split integrity
    for patient, splits in patients_seen.items():
        if len(splits) > 1:
            errors.append(f'Patient {patient} in multiple splits: {splits}')

    # Report
    print('=== Validation Report ===')
    print(f'Total images: {stats["total"]}')
    print(f'  Diseased: {stats["diseased"]}')
    print(f'  Healthy only: {stats["healthy_only"]}')
    print()
    print(f'Errors: {len(errors)}')
    for e in errors[:20]:
        print(f'  ERROR: {e}')
    if len(errors) > 20:
        print(f'  ... and {len(errors) - 20} more')
    print()
    print(f'Warnings: {len(warnings)}')
    for w in warnings[:20]:
        print(f'  WARN: {w}')
    if len(warnings) > 20:
        print(f'  ... and {len(warnings) - 20} more')
    print()
    print('--- Metrics ---')
    print(f'Missing files: {stats["missing_files"]}')
    print(f'Dimension mismatches: {stats["dimension_mismatch"]}')
    print(f'Disease outside skin mask: {stats["mask_outside_skin"]}')
    if lesion_outside_skin_fracs:
        arr = np.array(lesion_outside_skin_fracs)
        print(f'  Lesion-outside-skin fraction: mean={arr.mean():.4f}, max={arr.max():.4f}')
    if seam_ratios:
        arr = np.array(seam_ratios)
        print(f'Seam ratio (border/interior energy): mean={arr.mean():.3f}, '
              f'median={np.median(arr):.3f}, max={arr.max():.3f}')
        print(f'  High seam ratio (>2.0): {stats["seam_ratio_high"]}')
    print()
    if errors:
        print('VALIDATION FAILED')
        return 1
    print('VALIDATION PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main())
