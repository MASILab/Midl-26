#!/usr/bin/env python3
"""Build nnU-Net Dataset510 (try9_soft_dice_rmmd) and Dataset511
(try10/soft_dice_rmmd_dis_grad) mirroring Dataset503..509 exactly,
including splits_final_fold0.json for the patient-level custom split.
"""
import csv
import json
import shutil
from pathlib import Path
import numpy as np
from PIL import Image

RAW501 = Path('/XXXX-31/XXXX-11/XXXX-5/nnUNet/raw/Dataset501_GVHD_Erythema')
ROOT = Path('/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease')

def binary_mask(path, size):
    m = np.asarray(Image.open(path).convert('L').resize(size, Image.Resampling.NEAREST))
    return (m > 0).astype(np.uint8) if m.max() <= 1 else (m > 127).astype(np.uint8)

def build_dataset(raw_dst, aug_dir, aug_csv_name, prefix):
    raw_dst = Path(raw_dst)
    aug_dir = Path(aug_dir)
    for d in ('imagesTr', 'labelsTr', 'imagesTs'):
        (raw_dst / d).mkdir(parents=True, exist_ok=True)
    mapping = []
    n_tr = n_ts = 0
    train_ids, val_ids = [], []
    for r in csv.DictReader(open(RAW501 / 'case_mapping.csv', newline='')):
        cid = r['case_id']
        if r['split'] in ('train', 'val'):
            shutil.copy2(RAW501 / 'imagesTr' / f'{cid}_0000.png',
                         raw_dst / 'imagesTr' / f'{cid}_0000.png')
            shutil.copy2(RAW501 / 'labelsTr' / f'{cid}.png',
                         raw_dst / 'labelsTr' / f'{cid}.png')
            n_tr += 1
            (train_ids if r['split'] == 'train' else val_ids).append(cid)
        else:
            shutil.copy2(RAW501 / 'imagesTs' / f'{cid}_0000.png',
                         raw_dst / 'imagesTs' / f'{cid}_0000.png')
            n_ts += 1
        mapping.append({
            'case_id': cid, 'source_image': r['image'],
            'source_mask': r['mask'], 'patient_id': r['patient_id'],
            'body_region': r['body_region'], 'split': r['split'],
            'augmented': 0, 'original_case_id': cid,
        })

    aug_rows = list(csv.DictReader(open(aug_dir / aug_csv_name, newline='')))
    n_aug = 0
    for i, r in enumerate(aug_rows):
        mask_rel = r.get('mask', '')
        if not mask_rel:
            continue
        src_path = aug_dir / r['name']
        if not src_path.exists():
            print('skip missing', src_path)
            continue
        cid = f'{prefix}_{i:06d}'
        shutil.copy2(src_path, raw_dst / 'imagesTr' / f'{cid}_0000.png')
        size = Image.open(src_path).size
        Image.fromarray(binary_mask(ROOT / mask_rel, size)).save(
            raw_dst / 'labelsTr' / f'{cid}.png')
        mapping.append({
            'case_id': cid, 'source_image': r['source_image'],
            'source_mask': mask_rel, 'patient_id': r['patient_id'],
            'body_region': '', 'split': 'train',
            'augmented': 1, 'original_case_id': '',
        })
        train_ids.append(cid)
        n_aug += 1
        n_tr += 1

    dataset = {
        'channel_names': {'0': 'R', '1': 'G', '2': 'B'},
        'labels': {'background': 0, 'erythema': 1},
        'numTraining': n_tr,
        'file_ending': '.png',
    }
    (raw_dst / 'dataset.json').write_text(json.dumps(dataset, indent=2))
    with open(raw_dst / 'case_mapping.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(mapping[0]))
        w.writeheader()
        w.writerows(mapping)
    with open(raw_dst / 'splits_final_fold0.json', 'w') as f:
        json.dump([{'train': sorted(train_ids), 'val': sorted(val_ids)}], f)
    print(f'[{prefix}] train cases: {n_tr} (original {n_tr - n_aug}, aug {n_aug}), test cases: {n_ts}')

if __name__ == '__main__':
    build_dataset(
        '/XXXX-31/XXXX-11/XXXX-5/nnUNet/raw/Dataset510_GVHD_Erythema_Try9RmmdAug20',
        '/XXXX-31/XXXX-11/XXXX-5/comparison_midl/try9_rmmd_augmented_20pct',
        'try9_rmmd_augmented_list.csv',
        'TRY9RMMD',
    )
    build_dataset(
        '/XXXX-31/XXXX-11/XXXX-5/nnUNet/raw/Dataset511_GVHD_Erythema_Try10DisGradAug20',
        '/XXXX-31/XXXX-11/XXXX-5/comparison_midl/try10_dis_grad_augmented_20pct',
        'try10_dis_grad_augmented_list.csv',
        'TRY10DG',
    )
