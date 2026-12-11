#!/usr/bin/env python3
"""Build ResNet metadata with 20% try4+LPIPS-augmented train images.
Mirrors make_try4_augmented_metadata.py for the minimal_lpips run."""
import csv
from pathlib import Path
ROOT = Path('/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease')
SCCI = Path('/XXXX-31/XXXX-11/XXXX-5/scci')
AUG = Path('/XXXX-31/XXXX-11/XXXX-5/comparison_midl/try4lpips_augmented_20pct')
OUT = Path('/XXXX-31/XXXX-11/XXXX-5/try4lpips_aug20')
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    orig = list(csv.DictReader(open(ROOT / 'XXXX-34', newline='')))
    fields = list(orig[0].keys())
    sources = {r['image']: r for r in csv.DictReader(
        open(SCCI / 'gvhd_aug20_source.csv', newline=''))}
    rows = list(csv.DictReader(open(AUG / 'try4lpips_augmented_list.csv', newline='')))
    aug_rows = []
    for r in rows:
        src = sources.get(r['source_image'])
        if src is None:
            print('skip (no source):', r['name'])
            continue
        row = {k: src.get(k, '') for k in fields}
        row['image'] = str(AUG / r['name'])
        row['split'] = 'train'
        row['set_id'] = f"{src['set_id']}_try4lpipsaug"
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
    print(f'original rows: {len(orig)}')
    print(f'augmented rows: {len(aug_rows)}')
    print(f'combined metadata: {OUT / "XXXX-34"}')
if __name__ == '__main__':
    main()
