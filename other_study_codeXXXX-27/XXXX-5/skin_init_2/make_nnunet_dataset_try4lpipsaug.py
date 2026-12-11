#!/usr/bin/env python3
"""Build nnU-Net Dataset505: original GVHD cases + 20% try4+LPIPS-augmented
diseased train patches. Mirrors make_nnunet_dataset_try4aug.py; also writes
the patient-level custom splits_final.json (fold 0) next to the raw data so
it can be copied into preprocessed/ after plan_and_preprocess."""
import csv
import json
import shutil
from pathlib import Path
import numpy as np
from PIL import Image
RAW501 = Path('/XXXX-31/XXXX-11/XXXX-5/nnUNet/raw/Dataset501_GVHD_Erythema')
RAW505 = Path('/XXXX-31/XXXX-11/XXXX-5/nnUNet/raw/Dataset505_GVHD_Erythema_Try4LpipsAug20')
AUG = Path('/XXXX-31/XXXX-11/XXXX-5/comparison_midl/try4lpips_augmented_20pct')
ROOT = Path('/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease')
def binary_mask(path, size):
    m = np.asarray(Image.open(path).convert('L').resize(size, Image.Resampling.NEAREST))
    return (m > 0).astype(np.uint8) if m.max() <= 1 else (m > 127).astype(np.uint8)
def main():
    for d in ('imagesTr', 'labelsTr', 'imagesTs'):
        (RAW505 / d).mkdir(parents=True, exist_ok=True)
    mapping = []
    n_tr = n_ts = 0
    train_ids, val_ids = [], []
    for r in csv.DictReader(open(RAW501 / 'case_mapping.csv', newline='')):
        cid = r['case_id']
        if r['split'] in ('train', 'val'):
            shutil.copy2(RAW501 / 'imagesTr' / f'{cid}_0000.png',
                         RAW505 / 'imagesTr' / f'{cid}_0000.png')
            shutil.copy2(RAW501 / 'labelsTr' / f'{cid}.png',
                         RAW505 / 'labelsTr' / f'{cid}.png')
            n_tr += 1
            (train_ids if r['split'] == 'train' else val_ids).append(cid)
        else:
            shutil.copy2(RAW501 / 'imagesTs' / f'{cid}_0000.png',
                         RAW505 / 'imagesTs' / f'{cid}_0000.png')
            n_ts += 1
        mapping.append({'case_id': cid, 'source_image': r['image'],
                        'source_mask': r['mask'], 'patient_id': r['patient_id'],
                        'body_region': r['body_region'], 'split': r['split'],
                        'augmented': 0, 'original_case_id': cid})
    aug_rows = list(csv.DictReader(open(AUG / 'try4lpips_augmented_list.csv', newline='')))
    n_aug = 0
    for i, r in enumerate(aug_rows):
        mask_rel = r.get('mask', '')
        if not mask_rel:
            continue
        src_path = AUG / r['name']
        if not src_path.exists():
            print('skip missing', src_path)
            continue
        cid = f'TRY4LPIPS_{i:06d}'
        shutil.copy2(src_path, RAW505 / 'imagesTr' / f'{cid}_0000.png')
        size = Image.open(src_path).size
        Image.fromarray(binary_mask(ROOT / mask_rel, size)).save(
            RAW505 / 'labelsTr' / f'{cid}.png')
        mapping.append({'case_id': cid, 'source_image': r['source_image'],
                        'source_mask': mask_rel, 'patient_id': r['patient_id'],
                        'body_region': '', 'split': 'train',
                        'augmented': 1, 'original_case_id': ''})
        train_ids.append(cid)
        n_aug += 1
        n_tr += 1
    dataset = {
        'channel_names': {'0': 'R', '1': 'G', '2': 'B'},
        'labels': {'background': 0, 'erythema': 1},
        'numTraining': n_tr,
        'file_ending': '.png',
    }
    (RAW505 / 'dataset.json').write_text(json.dumps(dataset, indent=2))
    with open(RAW505 / 'case_mapping.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(mapping[0]))
        w.writeheader()
        w.writerows(mapping)
    with open(RAW505 / 'splits_final_fold0.json', 'w') as f:
        json.dump([{'train': sorted(train_ids), 'val': sorted(val_ids)}], f)
    print(f'train cases: {n_tr} (original {n_tr - n_aug}, try4lpips augmented {n_aug})')
    print(f'test cases:  {n_ts}')
if __name__ == '__main__':
    main()
