#!/usr/bin/env python3
"""Fresh 400-patch spectral BioSkin redness-vs-ITA experiment.

Requires synthetic_erythema.py (the spectral Hands version) alongside this file.
Reads Hands patch XXXX-34 and original extracted patches; does not read
any existing synthetic output. Samples randomly, without replacement.
"""
import argparse
import csv
import hashlib
import re
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from synthetic_erythema import BioSkinSpectral, generate_pair

CATEGORIES = ['Very light', 'Light', 'Intermediate', 'Tan', 'Brown', 'Dark']

def category(ita):
    if ita > 55: return 'Very light'
    if ita > 41: return 'Light'
    if ita > 28: return 'Intermediate'
    if ita > 10: return 'Tan'
    if ita >= -30: return 'Brown'
    return 'Dark'

def save_csv(path, rows, columns=None):
    if columns is None:
        columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

def plot_summary(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = [r['ita_category'] for r in rows]
    counts = [r['n'] for r in rows]
    rates = [float(r['pass_rate']) * 100 if r['n'] else 0 for r in rows]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, rates)
    ax.set_ylabel('Pass rate (%)')
    ax.set_ylim(0, 100)
    ax.set_title('Synthetic erythema redness heuristic by healthy BioSkin ITA')
    for bar, n in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+1, f'n={n}', ha='center', fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'ita_pass_rates.png', dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    means = [float(r['mean_delta_a']) if r['n'] else 0 for r in rows]
    ax.bar(names, means)
    ax.set_ylabel('Mean lesion Δa*')
    ax.set_title('Mean synthetic erythema redness change by healthy BioSkin ITA')
    fig.tight_layout()
    fig.savefig(out / 'ita_delta_a.png', dpi=180)
    plt.close(fig)

def discover_running_patches(root, hand_info):
    """Reconstruct identities from HandInfo.csv and extractor's deterministic filenames.

    No invented train/val/test splits or crop coordinates. Only completed,
    readable 256x256 PNGs are accepted.
    """
    if not hand_info.is_file():
        raise FileNotFoundError(f"HandInfo.csv missing: {hand_info}")
    with hand_info.open(newline="", encoding="utf-8-sig") as f:
        info = list(csv.DictReader(f))
    lookup = {}
    for row in info:
        name = row.get("imageName", "").strip()
        if name:
            lookup.setdefault(name.lower(), []).append(row)
    # Source paths are needed only for matching the filename hash, not for processing.
    originals = {}
    hands_dir = hand_info.parent
    for path in hands_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg"):
            originals.setdefault(path.name.lower(), []).append(path)
    by_prefix = {}
    for name, paths in originals.items():
        if len(paths) != 1 or len(lookup.get(name, [])) != 1:
            continue
        source = paths[0]
        digest = hashlib.sha1(str(source).encode()).hexdigest()[:8]
        by_prefix[f"{source.stem}_{digest}_"] = (source, lookup[name][0])
    rows = []
    skipped = 0
    for patch in sorted((root / "patches").glob("*.png")):
        match = re.match(r"^(.*_[0-9a-f]{8}_)([0-9]{3})\.png$", patch.name)
        if not match or match.group(1) not in by_prefix:
            skipped += 1
            continue
        source, info_row = by_prefix[match.group(1)]
        if str(info_row.get("accessories", "")).strip().lower() not in ("0", "false", "no"):
            continue
        if str(info_row.get("nailPolish", "")).strip().lower() not in ("0", "false", "no"):
            continue
        tokens = re.findall(r"[a-z]+", info_row.get("aspectOfHand", "").lower())
        surface = next((v for v in tokens if v in ("dorsal", "palmar")), None)
        side = next((v for v in tokens if v in ("left", "right")), None)
        if not surface or not side:
            continue
        try:
            with Image.open(patch) as im:
                if im.size != (256, 256):
                    continue
                im.verify()
        except (OSError, ValueError):
            continue  # Writer may still be saving this file.
        patient = info_row["id"].strip()
        rows.append({"image": patch.relative_to(root).as_posix(), "label": "0",
                     "patient_id": patient, "set_id": f"{patient}_{surface}",
                     "body_region": surface, "hand_side": side,
                     "split": "unspecified", "source_photo": str(source),
                     "source_image_name": source.name, "source_mask": "",
                     "patch_x": "", "patch_y": "", "skin_fraction": "1.0",
                     "age": info_row.get("age", ""), "gender": info_row.get("gender", ""),
                     "skinColor": info_row.get("skinColor", "")})
    print(f"Recovered {len(rows)} completed patches; {skipped} filenames could not be matched", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True, help='Hands patch root containing XXXX-34 and patches/')
    p.add_argument('--manifest', type=Path, help='Optional input XXXX-34 path')
    p.add_argument('--hand-info', type=Path, default=Path('/workspace/dataset/Hands/HandInfo.csv'), help='Original Hands metadata for fallback during extraction')
    p.add_argument('--out', type=Path, required=True, help='New or empty experiment output directory')
    p.add_argument('--bioskin-dir', type=Path, required=True)
    p.add_argument('--model', type=Path, help='Spectral checkpoint prefix; defaults to BioSkin')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--n', type=int, default=100)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch-size', type=int, default=60000)
    p.add_argument('--ita-size', type=int, default=256)
    p.add_argument('--mode', choices=['mixed', 'speckled', 'concentrated'], default='mixed')
    p.add_argument('--delta-hb', type=float, nargs=2, default=(0.7, 0.9))
    p.add_argument('--delta-o2', type=float, nargs=2, default=(0.8, 0.9))
    p.add_argument('--severity', type=float, default=1.0)
    p.add_argument('--radius', type=float, nargs=2, default=(0.2, 0.6))
    p.add_argument('--min-delta-a', type=float, default=1.0)
    a = p.parse_args()
    if a.n <= 0 or a.batch_size <= 0 or a.ita_size <= 0:
        p.error('n, batch-size, and ita-size must be positive')
    if not 0 <= a.severity <= 1 or not 0 < a.radius[0] <= a.radius[1] <= 1:
        p.error('Invalid severity or radius')
    if not 0 <= a.delta_hb[0] <= a.delta_hb[1] <= 1 or not -1 <= a.delta_o2[0] <= a.delta_o2[1] <= 1:
        p.error('Invalid Hb/O2 ranges')
    root = a.data_root.resolve()
    manifest = a.manifest.resolve() if a.manifest else root / 'XXXX-34'
    fallback = not manifest.is_file()
    if fallback:
        if a.manifest:
            p.error(f"Explicit manifest does not exist: {manifest}")
        print("Completed XXXX-34 not yet available; discovering saved patches", flush=True)
        all_rows = discover_running_patches(root, a.hand_info.resolve())
    else:
        with manifest.open(newline='', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            required = {'image', 'label', 'patient_id', 'split', 'set_id'}
            if not required.issubset(reader.fieldnames or []):
                p.error(f'Missing columns: {sorted(required - set(reader.fieldnames or []))}')
            all_rows = list(reader)
        patient_splits = defaultdict(set)
        for row in all_rows:
            patient_splits[row['patient_id']].add(row['split'])
        if any(len(splits) != 1 for splits in patient_splits.values()):
            p.error('Input manifest has patient split leakage')
    candidates = [r for r in all_rows if r['label'].strip() == '0' and
                  (not r.get('skin_fraction') or math.isclose(float(r['skin_fraction']), 1.0, abs_tol=1e-9))]
    if not candidates:
        p.error('No healthy patches available yet')
    # Preserve independent sampling from the source population. This is not ITA-stratified.
    selected = random.Random(a.seed).sample(candidates, min(a.n, len(candidates)))
    if a.out.exists() and any(a.out.iterdir()):
        p.error('--out must be new or empty')
    out = a.out.resolve()
    model = (a.model or a.bioskin_dir / 'pretrained_models' / 'BioSkin').resolve()
    for suffix in ('.json', '.pt'):
        if not Path(str(model) + suffix).is_file():
            p.error(f'Missing spectral model file: {model}{suffix}')
    out.mkdir(parents=True, exist_ok=True)
    cfg = SimpleNamespace(image=None, data_root=str(root), manifest=str(manifest), split=None,
                          n=len(selected), seed=a.seed, bioskin_dir=str(a.bioskin_dir.resolve()),
                          model=str(model), device=a.device, batch_size=a.batch_size,
                          ita_size=a.ita_size, mode=a.mode, delta_hb=tuple(a.delta_hb),
                          delta_o2=tuple(a.delta_o2), severity=a.severity,
                          radius=tuple(a.radius), min_delta_a=a.min_delta_a)
    (out / 'experiment_config.json').write_text(json.dumps({
        'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        'source_manifest': str(manifest) if not fallback else None,
        'fallback_hand_info': str(a.hand_info.resolve()) if fallback else None,
        'split_status': 'unspecified until original extraction completes' if fallback else 'original manifest',
        'selected_count': len(selected),
        'sampling': 'uniform random without replacement over healthy eligible patch rows',
        'ita_basis': 'unmodified spectral BioSkin reconstruction',
        'warning': 'Fallback rows lack original split and crop coordinates; not for training' if fallback else None
    }, indent=2))
    print(f'Selected {len(selected)} / {len(candidates)} eligible patches', flush=True)
    backend = BioSkinSpectral(cfg)
    records, generated_rows, metric_rows, failures = [], [], [], []
    for i, source in enumerate(selected, 1):
        try:
            source_path = root / source['image']
            if not source_path.is_file():
                raise FileNotFoundError(source_path)
            with Image.open(source_path) as im:
                if im.size != (256, 256):
                    raise ValueError(f'Not 256x256: {im.size}')
            pair_rows, metrics = generate_pair(backend, source, root, out, cfg)
            healthy = next(r for r in pair_rows if int(r['label']) == 0)
            disease = next(r for r in pair_rows if int(r['label']) == 1)
            ita = float(healthy['ita']) if str(healthy.get('ita_valid')) == '1' and healthy.get('ita') else float('nan')
            records.append({
                'pair_id': metrics['pair_id'], 'patient_id': source['patient_id'],
                'set_id': source.get('set_id', ''), 'split': source['split'],
                'source_image': source['image'], 'healthy_image': healthy['image'],
                'disease_image': disease['image'], 'disease_mask': disease['mask'],
                'healthy_ita': ita if math.isfinite(ita) else '',
                'ita_category': category(ita) if math.isfinite(ita) else 'Invalid',
                'visible_erythema_proxy': int(metrics['visible_erythema_proxy']),
                'delta_lab_a_mean_inside': metrics['delta_lab_a_mean_inside'],
                'rgb_8bit_mae_inside': metrics['rgb_8bit_mae_inside'],
                'mode': metrics['mode'], 'hb_requested_delta': metrics['hb_requested_delta'],
                'o2_requested_delta': metrics['o2_requested_delta']
            })
            generated_rows.extend(pair_rows)
            metric_rows.append(metrics)
        except Exception as exc:
            failures.append({'source_image': source['image'], 'error': f'{type(exc).__name__}: {exc}'})
            print(f'FAILED {source["image"]}: {exc}', flush=True)
        if i % 10 == 0 or i == len(selected):
            print(f'Processed {i}/{len(selected)}; succeeded={len(records)}; failed={len(failures)}', flush=True)
            save_csv(out / 'per_patch.csv', records)
            save_csv(out / 'failures.csv', failures, ['source_image', 'error'])
    if generated_rows:
        save_csv(out / 'XXXX-34', generated_rows)
        save_csv(out / 'metrics.csv', metric_rows)
    valid = [r for r in records if r['ita_category'] != 'Invalid']
    summary = []
    for cat in CATEGORIES:
        group = [r for r in valid if r['ita_category'] == cat]
        passes = sum(r['visible_erythema_proxy'] for r in group)
        delta = [float(r['delta_lab_a_mean_inside']) for r in group]
        rgb = [float(r['rgb_8bit_mae_inside']) for r in group]
        summary.append({'ita_category': cat, 'n': len(group),
                        'patients': len({r['patient_id'] for r in group}),
                        'visible_n': passes,
                        'pass_rate': passes / len(group) if group else '',
                        'mean_delta_a': float(np.mean(delta)) if delta else '',
                        'median_delta_a': float(np.median(delta)) if delta else '',
                        'mean_rgb_mae': float(np.mean(rgb)) if rgb else ''})
    save_csv(out / 'ita_redness_summary.csv', summary)
    plot_summary(summary, out)
    (out / 'summary.json').write_text(json.dumps({
        'requested': a.n, 'sampled': len(selected), 'succeeded': len(records),
        'failed': len(failures), 'valid_ita': len(valid),
        'overall_pass_rate': sum(r['visible_erythema_proxy'] for r in valid)/len(valid) if valid else None,
        'category_counts': dict(Counter(r['ita_category'] for r in records)),
        'category_summary': summary
    }, indent=2))
    print(f'Finished. Results in {out}', flush=True)

if __name__ == '__main__':
    main()
