#!/usr/bin/env python3
"""Training data for one arm: all real patches + the arm's synthetic patches.

  RESNET/XXXX-34  every real patch (train/val/test, absolute paths) +
                       synthetic patches as extra train rows
                       (same layout as XXXX-5's make_*_metadata.py)
  NNUNET/              nnU-Net raw dataset of the erythema patches with a mask:
                       real train/val -> imagesTr/labelsTr, real test -> imagesTs,
                       synthetic diseased patches (source mask) -> train only;
                       case_mapping.csv and splits_final_fold0.json (patient split
                       = metadata split), same as XXXX-5's Dataset501..512
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def binary_mask(path, size):
    m = np.asarray(Image.open(path).convert('L').resize(size, Image.Resampling.NEAREST))
    return (m > 0).astype(np.uint8) if m.max() <= 1 else (m > 127).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--metadata', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--aug_list', help='generate.py output; omit for the no-augmentation arm')
    ap.add_argument('--resnet_dir', required=True)
    ap.add_argument('--nnunet_dir', required=True, help='nnUNet_raw/DatasetXXX_Name')
    a = ap.parse_args()
    root = Path(a.root)
    real = list(csv.DictReader(open(a.metadata, newline='')))
    aug = list(csv.DictReader(open(a.aug_list, newline=''))) if a.aug_list else []
    fields = list(real[0])

    # ---- ResNet metadata
    rd = Path(a.resnet_dir); rd.mkdir(parents=True, exist_ok=True)
    by_image = {r['image']: r for r in real}
    with open(rd / 'XXXX-34', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in real:
            w.writerow({**r, 'image': str(root / r['image']),
                        'mask': str(root / r['mask']) if r['mask'] else ''})
        for r in aug:                    # label and mask from the plan row (= the source's, except
            src = by_image[r['source_image']]          # disease transplants: 1 and the donor's mask)
            w.writerow({**src, 'image': r['path'], 'split': 'train', 'set_id': src['set_id'] + '_aug',
                        'label': r['label'], 'mask': str(root / r['mask']) if r['mask'] else ''})
    print(f'resnet metadata: {len(real)} real + {len(aug)} synthetic -> {rd / "XXXX-34"}')

    # ---- nnU-Net raw dataset
    nd = Path(a.nnunet_dir)
    for d in ('imagesTr', 'labelsTr', 'imagesTs'):
        (nd / d).mkdir(parents=True, exist_ok=True)
    cases = [(r['image'], r['mask'], r['patient_id'], r['split'], 0)
             for r in real if r['label'] == '1' and r['mask']]
    cases += [(r['path'], r['mask'], r['patient_id'], 'train', 1)
              for r in aug if r['label'] == '1' and r['mask']]
    mapping, split = [], {'train': [], 'val': []}
    for i, (img, mask, pid, sp, is_aug) in enumerate(cases):
        cid = f'GVHD_{i:06d}'
        im = Image.open(root / img if not is_aug else img).convert('RGB')
        if sp == 'test':
            im.save(nd / 'imagesTs' / f'{cid}_0000.png')
        else:
            im.save(nd / 'imagesTr' / f'{cid}_0000.png')
            Image.fromarray(binary_mask(root / mask, im.size)).save(nd / 'labelsTr' / f'{cid}.png')
            split[sp].append(cid)
        mapping.append({'case_id': cid, 'image': img, 'source_mask': mask, 'patient_id': pid,
                        'split': sp, 'augmented': is_aug})
    (nd / 'dataset.json').write_text(json.dumps({
        'channel_names': {'0': 'R', '1': 'G', '2': 'B'},
        'labels': {'background': 0, 'erythema': 1},
        'numTraining': len(split['train']) + len(split['val']),
        'file_ending': '.png'}, indent=2))
    with open(nd / 'case_mapping.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(mapping[0]))
        w.writeheader()
        w.writerows(mapping)
    (nd / 'splits_final_fold0.json').write_text(json.dumps([split]))
    n_aug = sum(m['augmented'] for m in mapping)
    print(f'nnunet: train {len(split["train"])} (synthetic {n_aug}), val {len(split["val"])}, '
          f'test {sum(m["split"] == "test" for m in mapping)} -> {nd}')


if __name__ == '__main__':
    main()
