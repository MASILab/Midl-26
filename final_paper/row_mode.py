#!/usr/bin/env python3
"""How a vae_inference.py output folder can be scored by compare_runs.py.

  python row_mode.py INFERENCE_DIR DATA_ROOT [split]

Prints one line: "full", "images", or "skip <reason>".
  full    every test patch of DATA_ROOT/XXXX-34 has a finished row in
          manifest.csv with its pseudo-healthy image (base_output) AND its latents
  images  every patch has its image, but some latents are missing: score from the
          images only (manifest column base_output), like the inpainting baselines
  skip    no manifest, or patches / images missing: the row cannot be scored fairly
"""
import csv
import sys
from pathlib import Path


def mode(inf, data_root, split='test'):
    inf, data_root = Path(inf), Path(data_root)
    man = inf / 'manifest.csv'
    if not man.exists():
        return 'skip no manifest.csv'
    with open(data_root / 'XXXX-34', newline='', encoding='utf-8-sig') as f:
        want = {r['image'] for r in csv.DictReader(f)
                if r['split'] == split and r['label'] in ('0', '1')}
    with open(man, newline='', encoding='utf-8') as f:
        rows = {r['image']: r for r in csv.DictReader(f) if r['split'] == split}
    missing = want - set(rows)
    if missing:
        return f'skip {len(missing)}/{len(want)} test patches not in manifest.csv'
    bad = [i for i in want if rows[i]['status'] not in ('generated', 'reused')
           or not (inf / rows[i]['base_output']).is_file()]
    if bad:
        return f'skip {len(bad)}/{len(want)} test patches without a pseudo-healthy image'
    nolat = [i for i in want if not rows[i].get('latent_output')
             or not (inf / rows[i]['latent_output']).is_file()]
    if nolat:
        return 'images'
    return 'full'


if __name__ == '__main__':
    print(mode(*sys.argv[1:]))
