#!/usr/bin/env python3
"""Build ResNet metadata with 20% disease-transferred train images.
Each transferred case is a healthy patch painted with a donor lesion;
label becomes 1, mask is the generated gate png (absolute path)."""
import csv
from pathlib import Path
ROOT = Path('/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease')
SCCI = Path('/XXXX-31/XXXX-11/XXXX-5/scci')
AUG = Path('/XXXX-31/XXXX-11/XXXX-5/comparison_midl/try4lpips_dtrans_augmented_20pct')
OUT = Path('/XXXX-31/XXXX-11/XXXX-5/try4lpips_dtrans_aug20')
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    orig = list(csv.DictReader(open(ROOT / 'XXXX-34', newline='')))
    fields = list(orig[0].keys())
    sources = {r['image']: r for r in csv.DictReader(
        open(SCCI / 'gvhd_aug20_source.csv', newline=''))}
    rows = list(csv.DictReader(open(AUG / 'try4lpips_dtrans_list.csv', newline='')))
    aug_rows = []
    for r in rows:
        src = sources.get(r['source_image'])
        if src is None:
            print('skip (no source):', r['name'])
            continue
        row = {k: src.get(k, '') for k in fields}
        row['image'] = str(AUG / r['name'])
        row['label'] = '1'
        row['split'] = 'train'
        row['set_id'] = f"{src['set_id']}_dtrans"
        row['mask'] = str(AUG / r['mask'])
        row['erythema_fraction'] = '1.0'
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
    print(f'transferred rows: {len(aug_rows)}')
    print(f'combined metadata: {OUT / "XXXX-34"}')
if __name__ == '__main__':
    main()
