#!/usr/bin/env python3
"""Build ResNet metadata for a lambda-sweep band."""
import argparse
import csv
from pathlib import Path
ROOT = Path('/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease')
SCCI = Path('/XXXX-31/XXXX-11/XXXX-5/scci')
ap = argparse.ArgumentParser()
ap.add_argument('--tag', type=str, required=True)
a = ap.parse_args()
AUG = Path(f'/XXXX-31/XXXX-11/XXXX-5/comparison_midl/try4lpips_lam{a.tag}_augmented_20pct')
OUT = Path(f'/XXXX-31/XXXX-11/XXXX-5/try4lpips_{a.tag}_aug20')
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    orig = list(csv.DictReader(open(ROOT / 'XXXX-34', newline='')))
    fields = list(orig[0].keys())
    sources = {r['image']: r for r in csv.DictReader(
        open(SCCI / 'gvhd_aug20_source.csv', newline=''))}
    rows = list(csv.DictReader(open(AUG / f'try4lpips_lam{a.tag}_augmented_list.csv', newline='')))
    aug_rows = []
    for r in rows:
        src = sources.get(r['source_image'])
        if src is None:
            continue
        row = {k: src.get(k, '') for k in fields}
        row['image'] = str(AUG / r['name'])
        row['split'] = 'train'
        row['set_id'] = f"{src['set_id']}_lam{a.tag}"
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
    print(f'{a.tag}: original {len(orig)} + augmented {len(aug_rows)}')
if __name__ == '__main__':
    main()
