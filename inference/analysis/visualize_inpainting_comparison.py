#!/usr/bin/env python3
"""Visualize saved try5 / try6 / guided LaMa pseudo-healthy outputs.

No inference, checkpoint loading, or latent decoding. Per-image L1 and LPIPS
are computed only for displayed samples because compare_runs.py saves only
aggregate metrics. Uses the SAME metric_kernels.LPIPS(..., 'alex') spatial-map
and masked_mean convention as compare_runs.py.

Run from the directory containing metric_kernels.py (or add it to PYTHONPATH).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def read_manifest(folder, output_field, splits):
    folder = Path(folder)
    config = json.loads((folder / 'config.json').read_text())
    with (folder / 'manifest.csv').open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if output_field not in (reader.fieldnames or []):
            raise ValueError(f'{folder}: missing column {output_field}')
        rows = {}
        for r in reader:
            if r.get('split') not in splits or r.get('label', '1') == '0':
                continue
            if r.get('status') == 'error':
                continue
            output = (r.get(output_field) or '').strip()
            image = (r.get('image') or '').strip()
            ref = (r.get('healthy_reference') or '').strip()
            mask = (r.get('mask') or '').strip()
            if not (output and image and ref and mask):
                continue
            if not (folder / output).is_file():
                continue
            key = (r['split'], image)
            if key in rows:
                raise ValueError(f'Duplicate sample key {key} in {folder}')
            rows[key] = r
    return rows, config


def load_rgb(path, size):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB').resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8).copy()


def load_mask(path, size):
    with Image.open(path) as im:
        return (np.asarray(im.convert('L').resize((size, size), Image.Resampling.NEAREST)) > 0).astype(np.float32)


def tensor_rgb(arr, device):
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0


def font(size):
    for candidate in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                      '/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf'):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--try5', default='/workspace-2/experiments/try5_lesion_dropout_try1')
    p.add_argument('--try6', default='/workspace-2/experiments/try6_hands_tcons_sanity')
    p.add_argument('--lama', default='/workspace/experiments/lama_inpaint_inference')
    p.add_argument('--data_root', default='/workspace/dataset/hands_fake_disease')
    p.add_argument('--out', default='/workspace-2/experiments/comparison_try5-6_lama/visuals')
    p.add_argument('--splits', nargs='+', default=['test'], choices=['train', 'val', 'test'])
    p.add_argument('--n', type=int, default=12)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--size', type=int, default=256)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--lpips_net', default='alex', choices=['alex', 'vgg', 'squeeze'])
    p.add_argument('--sort', default='random', choices=['random', 'try6_wins', 'try5_wins', 'lama_wins'])
    a = p.parse_args()

    try:
        import metric_kernels as mk
    except ImportError as e:
        raise SystemExit('metric_kernels.py is required (same file used by compare_runs.py). Run from its directory or set PYTHONPATH.') from e

    dirs = {'try5': Path(a.try5), 'try6': Path(a.try6), 'LaMa Guided': Path(a.lama)}
    cols = {'try5': 'base_output', 'try6': 'base_output', 'LaMa Guided': 'guided_output'}
    records = {name: read_manifest(dirs[name], cols[name], a.splits)[0] for name in dirs}
    common = set.intersection(*(set(rows) for rows in records.values()))
    data_root = Path(a.data_root)
    eligible = []
    for key in sorted(common):
        r = records['try5'][key]
        if r.get('label') != '1':
            continue
        if all((data_root / r[field]).is_file() for field in ('image', 'mask', 'healthy_reference')):
            eligible.append(key)
    if not eligible:
        raise SystemExit('No shared diseased samples with input, mask and healthy reference. Check manifests and --data_root.')
    rng = np.random.default_rng(a.seed)
    if a.sort == 'random':
        indices = rng.choice(len(eligible), min(a.n, len(eligible)), replace=False)
        chosen = [eligible[int(i)] for i in indices]
    else:
        # Ranking requires evaluating all eligible samples, but never reruns inference.
        chosen = eligible
    print(f'Shared eligible samples: {len(eligible)}; processing {len(chosen)}', flush=True)

    lpips = mk.LPIPS(torch.device(a.device), a.lpips_net)
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    computed = []
    with torch.no_grad():
        for ix, key in enumerate(chosen):
            r = records['try5'][key]
            src = load_rgb(data_root / r['image'], a.size)
            ref = load_rgb(data_root / r['healthy_reference'], a.size)
            mask = load_mask(data_root / r['mask'], a.size)
            if mask.sum() == 0:
                continue
            g = tensor_rgb(ref, a.device)
            m = torch.from_numpy(mask.copy()).unsqueeze(0).unsqueeze(0).to(a.device)
            outputs, scores = {}, {}
            for name in dirs:
                row = records[name][key]
                arr = load_rgb(dirs[name] / row[cols[name]], a.size)
                outputs[name] = arr
                b = tensor_rgb(arr, a.device)
                l1_map = mk.l1_maps(b, g)
                lp_map = lpips.maps(b, g)
                scores[name] = {
                    'l1_inside': float(mk.masked_mean(l1_map, m).item()),
                    'l1_image': float(l1_map.flatten(1).mean(1).item()),
                    'lpips_inside': float(mk.masked_mean(lp_map, m).item()),
                    'lpips_image': float(lp_map.flatten(1).mean(1).item()),
                }
            computed.append((key, src, ref, mask, outputs, scores))
            if (ix + 1) % 25 == 0:
                print(f'  measured {ix+1}/{len(chosen)}', flush=True)

    if a.sort != 'random':
        def rank(item):
            s = item[-1]
            if a.sort == 'try6_wins':
                return s['try5']['lpips_inside'] - s['try6']['lpips_inside']
            if a.sort == 'try5_wins':
                return s['try6']['lpips_inside'] - s['try5']['lpips_inside']
            return min(s['try5']['lpips_inside'], s['try6']['lpips_inside']) - s['LaMa Guided']['lpips_inside']
        computed.sort(key=rank, reverse=True)
        computed = computed[:a.n]

    ftitle, fsmall = font(18), font(14)
    tile = a.size
    margin, gap, header, foot = 14, 12, 94, 20
    width = margin * 2 + tile * 5 + gap * 4
    height = header + tile + foot
    csvrows = []
    for j, (key, src, ref, mask, outputs, scores) in enumerate(computed, 1):
        canvas = Image.new('RGB', (width, height), '#ffffff')
        draw = ImageDraw.Draw(canvas)
        label = f'{key[0]} | {key[1]}'
        draw.text((margin, 6), label[:140], font=fsmall, fill='#222222')
        items = [('Diseased input', src, None), ('Healthy reference', ref, None)] + [
            (name, outputs[name], scores[name]) for name in dirs]
        for k, (name, arr, metrics) in enumerate(items):
            x = margin + k * (tile + gap)
            draw.text((x, 29), name, font=ftitle, fill='#111111')
            if metrics is not None:
                draw.text((x, 53), f"Lesion LPIPS {metrics['lpips_inside']:.4f}  L1 {metrics['l1_inside']:.4f}", font=fsmall, fill='#222222')
                draw.text((x, 73), f"Whole  LPIPS {metrics['lpips_image']:.4f}  L1 {metrics['l1_image']:.4f}", font=fsmall, fill='#555555')
            canvas.paste(Image.fromarray(arr), (x, header))
        name = f'{j:03d}_{key[0]}.png'
        canvas.save(outdir / name)
        row = {'split': key[0], 'image': key[1], 'visualization': name}
        for model, vals in scores.items():
            for metric, value in vals.items():
                row[f'{model}_{metric}'] = value
        csvrows.append(row)
    if csvrows:
        with (outdir / 'sample_metrics.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=csvrows[0].keys())
            writer.writeheader()
            writer.writerows(csvrows)
    print(f'Saved {len(csvrows)} comparison PNGs and sample_metrics.csv to {outdir}')
    print('All model outputs are saved PNGs; only displayed per-sample metrics were calculated.')


if __name__ == '__main__':
    main()
