#!/usr/bin/env python3
"""Build ResNet metadata for a (source, tag) Delta-E band.
Generalization of make_lamsweep_metadata.py: --src scci|try7.
Output: /XXXX-31/XXXX-11/XXXX-5/{src}_{tag}_aug20/XXXX-34
  = all real patches (ROOT/XXXX-34) + band-augmented train rows.
"""
import argparse
import csv
from pathlib import Path

ROOT = Path('/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease')
SCCI = Path('/XXXX-31/XXXX-11/XXXX-5/scci')
OUTBASE = Path('/XXXX-31/XXXX-11/XXXX-5/comparison_midl')

ap = argparse.ArgumentParser()
ap.add_argument('--src', required=True, choices=['scci', 'try7'])
ap.add_argument('--tag', required=True)
ap.add_argument('--prefix', default=None,
                help='override naming prefix (default: --src value)')
a = ap.parse_args()
PREFIX = a.prefix or a.src
AUG = OUTBASE / f'{PREFIX}_{a.tag}_augmented_20pct'
OUT = Path(f'/XXXX-31/XXXX-11/XXXX-5/{PREFIX}_{a.tag}_aug20')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    orig = list(csv.DictReader(open(ROOT / 'XXXX-34', newline='')))
    fields = list(orig[0].keys())
    sources = {r['image']: r for r in csv.DictReader(
        open(SCCI / 'gvhd_aug20_source.csv', newline=''))}
    rows = list(csv.DictReader(
        open(AUG / f'{PREFIX}_{a.tag}_augmented_list.csv', newline='')))
    aug_rows = []
    for r in rows:
        src = sources.get(r['source_image'])
        if src is None:
            continue
        row = {k: src.get(k, '') for k in fields}
        row['image'] = str(AUG / r['name'])
        row['split'] = 'train'
        row['set_id'] = f"{src['set_id']}_{a.tag}"
        row['mask'] = str(ROOT / src['mask']) if src.get('mask') else ''
        aug_rows.append(row)
    with open(OUT / 'XXXX-34', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in orig:
            row = {k: r.get(k, '') for k in fields}
            row['image'] = str(ROOT / r['image'])
            row['mask'] = str(ROOT / r['mask']) if r.get('mask') else ''
            w.writerow(row)
        w.writerows(aug_rows)
    print(f'{PREFIX}_{a.tag}: original {len(orig)} + augmented {len(aug_rows)}')


if __name__ == '__main__':
    main()
