#!/usr/bin/env python3
"""Four-column spectral BioSkin texture gallery, using the training pipeline.

Accepts --image, --manifest, or --data-root/--split/--n. A Hands patches/
directory without XXXX-34 is also supported for extraction-time previews.
Each selected source supplies matched examples across every texture pattern.
"""
import argparse
import csv
import json
import random
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageDraw
from synthetic_erythema import (
    BASE_COLUMNS, TEXTURE_PATTERNS, BioSkinSpectral, generate_pair,
    select_sources, texture_residual, sample_texture, write_csv,
)


def sample_patches(root, count, seed, hand_info):
    """Preserve the original extraction-time Hands preview input convention."""
    info = {}
    if hand_info and hand_info.is_file():
        with hand_info.open(newline='', encoding='utf-8-sig') as handle:
            info = {Path(r['imageName']).stem.lower(): r for r in csv.DictReader(handle)}
    candidates = sorted((root / 'patches').glob('*.png'))
    random.Random(seed).shuffle(candidates)
    selected = []
    for path in candidates:
        match = re.fullmatch(r'(.+)_([0-9a-f]{8})_(\d{3})', path.stem)
        if not match:
            continue
        record = info.get(match.group(1).lower())
        if info and record is None:
            continue
        try:
            with Image.open(path) as image:
                if image.size != (256, 256):
                    continue
                image.verify()
        except (OSError, ValueError):
            continue
        if record:
            aspect = record.get('aspectOfHand', '').lower()
            surface = next((s for s in ('dorsal', 'palmar') if s in aspect), '')
            if not surface:
                continue
            patient = record['id'].strip()
        else:
            patient, surface = 'unknown_' + path.stem, 'unknown'
        selected.append(dict(image=path.relative_to(root).as_posix(), label='0',
                             patient_id=patient, set_id=f'{patient}_{surface}',
                             body_region=surface, split='unspecified', skin_fraction='1.0'))
        if len(selected) >= count:
            break
    if not selected:
        raise RuntimeError('No completed Hands patches found')
    return selected


def validate_textures():
    """Checkpoint-free checks; run with --self-test before generating a gallery."""
    shape = (96, 96)
    y, x = np.mgrid[:96, :96]
    radius2 = ((x - 48) ** 2 + (y - 48) ** 2) / 36 ** 2
    field = np.zeros(shape, np.float32)
    inside = radius2 < 1
    field[inside] = np.exp(1 - 1 / (1 - radius2[inside]))
    vascular = np.full((*shape, 3), 0.4, np.float32)
    for seed in range(12):
        assert not sample_texture(seed, 'patch', 0, 'mixed')[0]
        assert sample_texture(seed, 'patch', 1, 'mixed')[0]
    for pattern in TEXTURE_PATTERNS:
        args = (vascular, field, pattern)
        result, residual, requested = texture_residual(*args, np.random.default_rng(42), 0.6)
        repeat = texture_residual(*args, np.random.default_rng(42), 0.6)
        assert np.array_equal(result, repeat[0])
        assert np.array_equal(requested, repeat[2])
        assert np.array_equal(result[~inside], vascular[~inside])
        assert np.array_equal((result.astype(np.float64) - residual).astype(np.float32), vascular)
        assert np.max(np.abs(requested[(radius2 > 0.95) & inside])) < 0.001
        null = texture_residual(*args, np.random.default_rng(42), 0)[0]
        assert np.array_equal(null, vascular)
        # Random texture geometry/amplitude cannot depend on image tone.
        bright = np.full_like(vascular, 0.99)
        clipped, actual, raw = texture_residual(bright, field, pattern, np.random.default_rng(42), 1)
        other_raw = texture_residual(vascular, field, pattern, np.random.default_rng(42), 1)[2]
        assert np.array_equal(raw, other_raw)
        assert np.array_equal((clipped.astype(np.float64) - actual).astype(np.float32), bright)
        # Exact integer residuals must include quantization and clipping.
        a = np.rint(bright * 255).astype(np.int16)
        b = np.rint(clipped * 255).astype(np.int16)
        assert np.array_equal(b - (b - a), a)
    # Exercise complete paired outputs and ITA using a pointwise test decoder.
    # Real spectral-checkpoint inference still needs a separate smoke run.
    class TestBackend:
        names = ['Melanin', 'Haemoglobin', 'Thickness', 'Blood Oxygenation', 'Melanin Type Ratio']
        indices = (1, 3)
        hb_power = 4

        def encode_image(self, path):
            return np.full((256, 256, 3), 0.4, np.float32), np.full((256, 256, 5), 0.4, np.float32)

        def decode(self, theta):
            return np.stack((0.2 + theta[..., 0] * 0.1,
                             0.5 - theta[..., 1] * 0.2,
                             0.4 + theta[..., 1] * 0.2), axis=-1)

        def save_rgb(self, image, path):
            path.parent.mkdir(parents=True, exist_ok=True)
            display = np.where(image <= 0.0031308, 12.92 * image,
                               1.055 * image ** (1 / 2.4) - 0.055)
            cv2.imwrite(str(path), np.clip(display * 255, 0, 255).astype(np.uint8))
            return cv2.imread(str(path))

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / 'source.png').touch()
        row = dict(image='source.png', label='0', patient_id='p1', set_id='p1_hand',
                   split='test', skin_fraction='1.0')
        cfg = SimpleNamespace(seed=7, mode='mixed', radius=(0.2, 0.4), severity=1,
            delta_hb=(0.01, 0.02), delta_o2=(0.01, 0.03), texture_pattern='flaky',
            texture_strength=0.6, texture_prob=0, batch_size=60000, min_delta_a=1, ita_size=256)
        outputs = []
        for probability in (0, 1):
            cfg.texture_prob = probability
            out = root / str(probability)
            rows, _ = generate_pair(TestBackend(), row, root, out, cfg)
            by_label = {r['label']: r for r in rows}
            assert by_label[0]['texture_applied'] == 0
            assert by_label[1]['texture_applied'] == probability
            assert all(r['patient_id'] == 'p1' and r['split'] == 'test' for r in rows)
            with np.load(out / by_label[1]['parameters']) as state:
                if probability == 0:
                    assert np.array_equal(state['counterfactual_linear_bgr'], state['vascular_linear_bgr'])
                else:
                    assert np.any(state['texture_residual_linear_bgr'] != 0)
                outputs.append((state['field'].copy(), state['theta_prime'].copy(), by_label))
        assert np.array_equal(outputs[0][0], outputs[1][0])
        assert np.array_equal(outputs[0][1], outputs[1][1])
        for label in (0, 1):
            assert outputs[0][2][label]['ita'] == outputs[1][2][label]['ita']
    print('Texture reproducibility, probability endpoints, support, and reversal checks passed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--data-root', type=Path)
    source.add_argument('--manifest', type=Path)
    source.add_argument('--image', type=Path)
    parser.add_argument('--split')
    parser.add_argument('--n', type=int, help='Maximum source patches (reused across patterns)')
    parser.add_argument('--hand-info', type=Path, default=Path('/workspace/dataset/Hands/HandInfo.csv'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--bioskin-dir', type=Path, default=Path('XXXX-27/XXXX-1/skin_init_2/BioSkin'))
    parser.add_argument('--model', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--per-pattern', type=int, choices=(2, 3), default=3)
    parser.add_argument('--strength', '--texture-strength', dest='strength', type=float, default=0.6)
    parser.add_argument('--vascular-taper-px', type=float, default=24.0)
    parser.add_argument('--delta-hb', nargs=2, type=float, default=(0.8, 0.99))
    parser.add_argument('--delta-o2', nargs=2, type=float, default=(0.7, 0.9))
    parser.add_argument('--batch-size', type=int, default=60000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--self-test', action='store_true', help='Run checkpoint-free texture validation and exit')
    args = parser.parse_args()
    if args.self_test:
        validate_textures()
        return
    if not (args.image or args.data_root or args.manifest) or args.out is None:
        parser.error('Supply --image, --manifest or --data-root, and --out')
    if not np.isfinite(args.vascular_taper_px) or args.vascular_taper_px <= 0:
        parser.error('--vascular-taper-px must be positive and finite')
    if not 0 <= args.strength <= 1 or args.batch_size <= 0 or (args.n is not None and args.n <= 0):
        parser.error('Require strength in [0,1], positive batch-size and n')
    for bounds, lower in ((args.delta_hb, 0), (args.delta_o2, -1)):
        if not lower <= bounds[0] <= bounds[1] <= 1:
            parser.error('Invalid vascular delta range')
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error('--out must be empty or new')
    cfg = SimpleNamespace(image=args.image, data_root=args.data_root, manifest=args.manifest,
        split=args.split, n=args.n or args.per_pattern, seed=args.seed,
        bioskin_dir=str(args.bioskin_dir), model=str(args.model or args.bioskin_dir / 'pretrained_models' / 'BioSkin'),
        device=args.device, batch_size=args.batch_size, ita_size=256, mode='mixed',
        delta_hb=tuple(args.delta_hb), delta_o2=tuple(args.delta_o2), severity=1.0,
        radius=(0.2, 0.6), vascular_taper_px=args.vascular_taper_px, min_delta_a=1.0, texture_prob=1.0,
        texture_pattern='mixed', texture_strength=args.strength)
    if args.data_root and not (args.data_root / 'XXXX-34').is_file():
        if args.split:
            parser.error('--split requires a manifest; extraction-time patches have no known split')
        root = args.data_root.resolve()
        sources = sample_patches(root, cfg.n, args.seed, args.hand_info)
    else:
        root, sources = select_sources(cfg)
    backend = BioSkinSpectral(cfg)
    args.out.mkdir(parents=True, exist_ok=True)
    tile, header = 192, 40
    gallery = Image.new('RGB', (4 * tile, len(TEXTURE_PATTERNS) * args.per_pattern * (tile + header)), 'white')
    draw = ImageDraw.Draw(gallery)
    all_rows, all_metrics, records = [], [], []
    for pattern_index, pattern in enumerate(TEXTURE_PATTERNS):
        for example in range(args.per_pattern):
            row = sources[example % len(sources)]
            cfg.texture_pattern = pattern
            cfg.seed = args.seed + example
            # Pattern-specific roots prevent collisions without changing patient,
            # source keys, vascular randomness, or inherited split assignments.
            relative_root = Path('examples') / pattern / f'{example + 1:02d}'
            output_root = args.out / relative_root
            pair_rows, metrics = generate_pair(backend, row, root, output_root, cfg)
            by_label = {int(r['label']): r for r in pair_rows}
            paths = [by_label[0]['image'], by_label[1]['vascular_reference'],
                     by_label[1]['image'], by_label[1]['mask']]
            y0 = (pattern_index * args.per_pattern + example) * (tile + header)
            for column, (path, title) in enumerate(zip(paths, (
                    'BioSkin healthy', 'Vascular erythema', 'Vascular + texture', 'Lesion mask'))):
                draw.text((column * tile + 5, y0 + 4), f'{pattern} / {example + 1}', fill='black')
                draw.text((column * tile + 5, y0 + 21), title, fill='black')
                with Image.open(output_root / path) as image:
                    thumb = image.convert('RGB').resize((tile, tile),
                        Image.Resampling.NEAREST if column == 3 else Image.Resampling.LANCZOS)
                gallery.paste(thumb, (column * tile, y0 + header))
            for output_row in pair_rows:
                for key in ('image', 'mask', 'parameters', 'healthy_reference', 'vascular_reference'):
                    output_row[key] = (relative_root / output_row[key]).as_posix()
                output_row['gallery_example'] = example + 1
                output_row['pair_id'] = f"{output_row['pair_id']}_{pattern}_{example + 1}"
            all_rows.extend(pair_rows)
            all_metrics.append(dict(metrics, pair_id=f"{metrics['pair_id']}_{pattern}_{example + 1}",
                                    gallery_pattern=pattern, gallery_example=example + 1))
            records.append(dict(pattern=pattern, example=example + 1, source=row['image'],
                patient_id=row['patient_id'], split=row.get('split', ''),
                **{key: (relative_root / value).as_posix()
                   for key, value in zip(('healthy', 'vascular', 'textured', 'mask'), paths)}))
    gallery.save(args.out / 'gallery.png')
    write_csv(args.out / 'XXXX-34', all_rows, BASE_COLUMNS)
    write_csv(args.out / 'metrics.csv', all_metrics)
    write_csv(args.out / 'examples.csv', records)
    with (args.out / 'run_config.json').open('w') as handle:
        json.dump({'arguments': vars(args), **backend.info}, handle, indent=2, default=str)
    print('Gallery:', args.out / 'gallery.png')


if __name__ == '__main__':
    main()
