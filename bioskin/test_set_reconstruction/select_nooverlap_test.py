#!/usr/bin/env python3
"""Select non-overlapping diseased test patches for an apples-to-apples whole-hand set.

The original test set lets up to 4 patches per photo sit as close as 64px apart
(make_hands_patches.py --min-distance 64), so 256x256 diseased patches routinely
overlap. When build_whole_images.py composites them, overlapping lesions stack and
look "mushed together".

This script keeps, per source photo, the largest subset of diseased test patches
whose 256x256 windows do not overlap at all (exact max-independent-set; photos have
at most 4 diseased patches so brute force is trivial). It writes:

  <out>/XXXX-34   same columns as the input, but only the kept diseased rows
  <out>/pair_ids.txt   one kept pair_id per line (for filter_manifest.py)

The kept rows point at the SAME patch/mask/reference files as the input dataset, so
no BioSkin regeneration is needed -- downstream steps resolve them via --synthetic-root
/ data_root = the original hands_fake_disease. Healthy patches are intentionally not
emitted: the whole-hand base is already the full-hand BioSkin reconstruction, and each
diseased row carries its own healthy_reference, so healthy rows would only add overlap
risk to the composite.

Usage:
    python select_nooverlap_test.py \
        --metadata /workspace/dataset/hands_fake_disease/XXXX-34 \
        --out /workspace-global/dataset/hands_nooverlap_test
"""
import argparse
import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path

PATCH_SIZE = 256


def overlaps(a, b, size):
    ax, ay = int(a['patch_x']), int(a['patch_y'])
    bx, by = int(b['patch_x']), int(b['patch_y'])
    return not (ax + size <= bx or bx + size <= ax or ay + size <= by or by + size <= ay)


def max_independent(patches, size):
    """Largest subset of patches with no overlapping pair. Brute force (n<=4)."""
    n = len(patches)
    if n <= 1:
        return list(patches)
    for k in range(n, 1, -1):
        for combo in combinations(range(n), k):
            if all(not overlaps(patches[i], patches[j], size)
                   for i, j in combinations(combo, 2)):
                return [patches[i] for i in combo]
    return [patches[0]]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--metadata', type=Path,
                   default=Path('/workspace/dataset/hands_fake_disease/XXXX-34'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', default='test')
    p.add_argument('--patch-size', type=int, default=PATCH_SIZE)
    a = p.parse_args()

    with a.metadata.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    diseased = [r for r in rows if r['split'] == a.split and r['label'] == '1']
    by_photo = defaultdict(list)
    for r in diseased:
        by_photo[r['source_photo']].append(r)

    # Deterministic order inside each photo for reproducible tie-breaking.
    kept = []
    for photo in sorted(by_photo):
        patches = sorted(by_photo[photo],
                         key=lambda r: (int(r['patch_x']), int(r['patch_y']), r['pair_id']))
        kept.extend(max_independent(patches, a.patch_size))
    kept.sort(key=lambda r: (r['patient_id'], r['pair_id']))

    a.out.mkdir(parents=True, exist_ok=True)
    out_meta = a.out / 'XXXX-34'
    with out_meta.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(kept)

    pair_ids = a.out / 'pair_ids.txt'
    pair_ids.write_text('\n'.join(r['pair_id'] for r in kept) + '\n')

    print(f'{len(diseased)} diseased {a.split} patches in {len(by_photo)} photos')
    print(f'Kept {len(kept)} non-overlapping (dropped {len(diseased) - len(kept)})')
    print(f'Wrote {out_meta}')
    print(f'Wrote {pair_ids}')


if __name__ == '__main__':
    main()
