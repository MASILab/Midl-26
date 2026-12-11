#!/usr/bin/env python3
"""Reconstruct original TEST full hand photos with BioSkin and paste ALL synthetic patches.

Skin-masked compositing: BioSkin reconstruction is used only within the hand
region (from pre-computed skin masks). Background pixels come from the original
photograph. Patch boundaries are feathered to eliminate rectangular seams.
Disease masks are intersected with the skin mask.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageOps


def read_bgr(path):
    with Image.open(path) as im:
        return cv2.cvtColor(np.asarray(ImageOps.exif_transpose(im).convert('RGB')), cv2.COLOR_RGB2BGR)


def write_png(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), array):
        raise OSError(f'Cannot write {path}')


def resolve_photo(row, photos_root):
    original = Path(row['source_photo'])
    if photos_root:
        return photos_root / original.name
    return original


def safe_name(text):
    import re
    return re.sub(r'[^a-zA-Z0-9_.-]', '_', str(text))[:100]


def load_backend(script_path, args):
    if not script_path.is_file():
        raise FileNotFoundError(f'Missing BioSkin source script: {script_path}')
    spec = importlib.util.spec_from_file_location('existing_synthetic_bioskin', script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BioSkinSpectral(SimpleNamespace(
        bioskin_dir=args.bioskin_dir, model=args.model, device=args.device,
        batch_size=args.batch_size))


def load_skin_mask(photo_path, skin_masks_dir):
    """Load the pre-computed skin mask for a photograph."""
    if skin_masks_dir is None:
        return None
    name = photo_path.stem
    candidates = sorted(skin_masks_dir.glob(f'{name}_*_skin.png'))
    if not candidates:
        return None
    mask = cv2.imread(str(candidates[0]), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f'Unreadable skin mask: {candidates[0]}')
    return mask


def feathered_skin_alpha(skin_mask, feather_px=12):
    """Soft alpha from binary skin mask: 1.0 inside skin, smooth fade at boundary."""
    binary = (skin_mask > 0).astype(np.uint8)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    alpha = np.clip(dist / max(feather_px, 1), 0.0, 1.0).astype(np.float32)
    return alpha


def patch_blend_alpha(size, feather_px=12):
    """Soft rectangular alpha: 1.0 in the interior, smooth fade at all four edges."""
    ramp = np.ones((size, size), dtype=np.float32)
    for i in range(min(feather_px, size // 2)):
        t = (i + 1) / (feather_px + 1)
        w = t * t * (3 - 2 * t)
        ramp[i, :] = np.minimum(ramp[i, :], w)
        ramp[size - 1 - i, :] = np.minimum(ramp[size - 1 - i, :], w)
        ramp[:, i] = np.minimum(ramp[:, i], w)
        ramp[:, size - 1 - i] = np.minimum(ramp[:, size - 1 - i], w)
    return ramp


def alpha_blend(dst, src, alpha):
    """In-place alpha blend: dst = alpha * src + (1 - alpha) * dst."""
    a = alpha[..., None].astype(np.float32)
    blended = a * src.astype(np.float32) + (1 - a) * dst.astype(np.float32)
    dst[:] = np.clip(np.round(blended), 0, 255).astype(np.uint8)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--synthetic-root', type=Path, required=True)
    p.add_argument('--manifest', type=Path, help='Override synthetic XXXX-34')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--photos-root', type=Path)
    p.add_argument('--bioskin-script', type=Path, default=Path('/workspace/code/bioskin/synthetic_erythema.py'))
    p.add_argument('--bioskin-dir', default='/workspace/code/BioSkin')
    p.add_argument('--model', help='Checkpoint prefix without .pt/.json')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--batch-size', type=int, default=60000)
    p.add_argument('--patch-size', type=int, default=256)
    p.add_argument('--split', choices=['test'], default='test')
    p.add_argument('--max-photos', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--overlap', choices=['error', 'first', 'last'], default='last')
    p.add_argument('--skin-masks-dir', type=Path,
                   default=Path('/workspace/dataset/hands_patches_parallel/skin_masks'))
    p.add_argument('--skin-feather-px', type=int, default=12)
    p.add_argument('--patch-feather-px', type=int, default=10)
    args = p.parse_args()
    if args.batch_size <= 0 or args.patch_size <= 0 or (args.max_photos is not None and args.max_photos <= 0):
        p.error('Batch size, patch size and max photos must be positive')
    args.synthetic_root = args.synthetic_root.resolve()
    args.out = args.out.resolve()
    args.photos_root = args.photos_root.resolve() if args.photos_root else None
    args.skin_masks_dir = args.skin_masks_dir.resolve() if args.skin_masks_dir else None
    args.model = args.model or str(Path(args.bioskin_dir) / 'pretrained_models' / 'BioSkin')
    manifest = args.manifest or args.synthetic_root / 'XXXX-34'
    with manifest.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        required = {'image', 'label', 'mask', 'source_photo', 'patch_x', 'patch_y', 'patient_id', 'split'}
        if not required.issubset(reader.fieldnames or []):
            p.error(f'Missing columns: {sorted(required - set(reader.fieldnames or []))}')
        rows = list(reader)
    patient_split = {}
    for r in rows:
        patient, split = r['patient_id'], r['split']
        if patient in patient_split and patient_split[patient] != split:
            raise ValueError(f'Patient {patient} occurs in multiple splits')
        patient_split[patient] = split
    groups = defaultdict(list)
    for row in rows:
        if row['split'] != 'test':
            continue
        photo = resolve_photo(row, args.photos_root).resolve()
        groups[(str(photo), row['split'], row['patient_id'])].append(row)
    if args.max_photos:
        groups = dict(sorted(groups.items())[:args.max_photos])
    if not groups:
        raise ValueError('No source photos selected')
    if args.out == args.synthetic_root or args.out == args.synthetic_root.parent or args.out == args.photos_root:
        raise ValueError('Output must be separate from input')
    args.out.mkdir(parents=True, exist_ok=True)
    config_file = args.out / 'run_config.json'
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'resume'}
    skip_keys = ('bioskin_script', 'skin_masks_dir', 'skin_feather_px', 'patch_feather_px')
    if config_file.exists():
        old_config = json.loads(config_file.read_text())
        old_compare = {k: v for k, v in old_config.items() if k not in skip_keys}
        new_compare = {k: v for k, v in config.items() if k not in skip_keys}
        if not args.resume or old_compare != new_compare:
            raise ValueError('Existing output config differs; use a fresh --out, or --resume with same options')
        if old_config != config:
            config_file.write_text(json.dumps(config, indent=2))
    else:
        if any(args.out.iterdir()):
            raise ValueError('Output folder must be empty for a new run')
        config_file.write_text(json.dumps(config, indent=2))

    patch_alpha = patch_blend_alpha(args.patch_size, args.patch_feather_px)
    backend = None
    output_rows = []
    no_skin_mask_count = 0

    for i, ((photo_str, split, patient), patches) in enumerate(sorted(groups.items()), 1):
        photo = Path(photo_str)
        if not photo.is_file():
            raise FileNotFoundError(f'Original photograph missing: {photo}; consider --photos-root')
        digest = hashlib.sha256(photo_str.encode()).hexdigest()[:12]
        stem = f'{safe_name(photo.stem)}_{digest}'
        folder = Path(safe_name(split)) / safe_name(patient)
        healthy_rel = Path('healthy') / folder / f'{stem}.png'
        disease_rel = Path('diseased') / folder / f'{stem}.png'
        mask_rel = Path('masks') / folder / f'{stem}.png'
        target_paths = [args.out / v for v in (healthy_rel, disease_rel, mask_rel)]

        if args.resume and all(v.is_file() and v.stat().st_size > 0 for v in target_paths):
            mask = cv2.imread(str(target_paths[2]), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f'Unreadable saved mask: {target_paths[2]}')
            height, width = mask.shape
            lesion_pixels = int(np.count_nonzero(mask))
            n_applied = sum(int(r['label']) == 1 for r in patches)
            n_healthy = len(patches) - n_applied
        else:
            if backend is None:
                backend = load_backend(args.bioskin_script.resolve(), args)

            original_bgr = read_bgr(photo)
            height, width = original_bgr.shape[:2]
            original_linear, theta = backend.encode_image(photo)
            reconstructed = backend.decode(theta)

            skin_mask = load_skin_mask(photo, args.skin_masks_dir)

            if skin_mask is not None:
                if skin_mask.shape != (height, width):
                    raise ValueError(
                        f'Skin mask shape {skin_mask.shape} != photo {(height, width)} for {photo.name}')
                skin_alpha = feathered_skin_alpha(skin_mask, args.skin_feather_px)
                # BioSkin on skin, original on background.
                healthy_float = (skin_alpha[..., None] * reconstructed
                                 + (1 - skin_alpha[..., None]) * original_linear)
                healthy_linear = np.clip(healthy_float, 0, 1).astype(np.float32)
                healthy_bgr = backend.save_rgb(healthy_linear, target_paths[0])
            else:
                no_skin_mask_count += 1
                healthy_bgr = backend.save_rgb(reconstructed, target_paths[0])

            composite = healthy_bgr.copy()
            mask = np.zeros((height, width), dtype=np.uint8)
            n_applied = 0
            n_healthy = 0
            occupied = np.zeros((height, width), dtype=bool)

            for r in patches:
                label = int(r['label'])
                if label not in (0, 1):
                    raise ValueError(f'Invalid patch label: {r["label"]}')
                x, y = int(r['patch_x']), int(r['patch_y'])
                if x < 0 or y < 0 or x + args.patch_size > width or y + args.patch_size > height:
                    raise ValueError(
                        f'Patch outside original photo: {r["image"]} at {(x,y)} in {(width,height)}')
                patch_path = args.synthetic_root / r['image']
                if not patch_path.is_file():
                    raise FileNotFoundError(f'Missing synthetic patch: {patch_path}')
                patch = read_bgr(patch_path)
                if patch.shape != (args.patch_size, args.patch_size, 3):
                    raise ValueError(f'Invalid patch dimensions: {patch_path}: {patch.shape}')
                dst = composite[y:y+args.patch_size, x:x+args.patch_size]
                prior = occupied[y:y+args.patch_size, x:x+args.patch_size]
                if args.overlap == 'error' and np.any(prior):
                    raise ValueError(f'Overlapping patches in {photo.name}: {r["image"]}')
                effective_alpha = patch_alpha.copy()
                if args.overlap == 'first':
                    effective_alpha[prior] = 0.0
                alpha_blend(dst, patch, effective_alpha)
                if label == 1:
                    if not r['mask']:
                        raise ValueError(f'Diseased patch has no mask: {r["image"]}')
                    mask_path = args.synthetic_root / r['mask']
                    lesion_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                    if lesion_mask is None or lesion_mask.shape != (args.patch_size, args.patch_size):
                        raise ValueError(f'Missing or invalid lesion mask: {mask_path}')
                    new_mask = (lesion_mask > 0).astype(np.uint8) * 255
                    n_applied += 1
                else:
                    new_mask = np.zeros((args.patch_size, args.patch_size), dtype=np.uint8)
                    n_healthy += 1
                dst_mask = mask[y:y+args.patch_size, x:x+args.patch_size]
                if args.overlap == 'first':
                    write = ~prior
                    dst_mask[write] = new_mask[write]
                else:
                    dst_mask[:] = new_mask
                prior[:] = True

            # Intersect disease mask with skin mask: no lesions outside the hand.
            if skin_mask is not None:
                mask[skin_mask == 0] = 0

            write_png(target_paths[1], composite)
            write_png(target_paths[2], mask)
            lesion_pixels = int(np.count_nonzero(mask))

        output_rows.append(dict(
            source_photo=photo_str, split=split, patient_id=patient,
            set_ids=';'.join(sorted({r['set_id'] for r in patches})),
            healthy_image=healthy_rel.as_posix(), image=disease_rel.as_posix(),
            mask=mask_rel.as_posix(), label=int(lesion_pixels > 0),
            width=width, height=height, patch_rows=len(patches),
            diseased_patches=n_applied, healthy_patches=n_healthy,
            lesion_pixels=lesion_pixels,
            lesion_fraction=lesion_pixels / (width * height)))
        temp = args.out / 'XXXX-34.tmp'
        with temp.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(output_rows[0]))
            writer.writeheader()
            writer.writerows(output_rows)
        temp.replace(args.out / 'XXXX-34')
        print(f'[{i}/{len(groups)}] {photo.name}: {n_healthy} healthy + {n_applied} diseased patches, '
              f'{lesion_pixels} visible lesion pixels', flush=True)

    if no_skin_mask_count:
        print(f'WARNING: {no_skin_mask_count} photos had no skin mask; background not masked')
    print(f'Finished: {len(output_rows)} whole photos in {args.out}')


if __name__ == '__main__':
    main()
