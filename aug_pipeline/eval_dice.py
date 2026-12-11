#!/usr/bin/env python3
"""Dice evaluation for the GVHD erythema nnU-Net runs.
Rebuilds test GT from the labeled dataset (Dataset501 has no labelsTs):
for each test case in case_mapping.csv, GT = 256_patches_more_disease/
<source_mask> resized NEAREST to the pred size, thresholded >0.5 (after
0/255 normalisation). Reports patch-level and patient-level Dice.
Copied from XXXX-5 skin_init_2/eval_dice.py; only change: --root instead of a
hard-coded patch root. Validated upstream: preds_504 -> test patch Dice 0.8852.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
def load_bin(path, size=None):
    m = np.asarray(Image.open(path).convert('L'))
    if size is not None and m.shape != size:
        m = np.asarray(Image.open(path).convert('L').resize(size, Image.Resampling.NEAREST))
    m = m.astype(np.float32)
    if m.max() <= 1.0:
        m = (m > 0.5)
    else:
        m = (m > 127)
    return m
def dice(gt, pr):
    gt, pr = gt.astype(bool), pr.astype(bool)
    tp = float((gt & pr).sum())
    denom = gt.sum() + pr.sum()
    if denom == 0:
        return 1.0, (0.0, 0.0, 0.0)   # both empty: perfect agreement
    return 2 * tp / denom, (tp, float((~gt & pr).sum()), float((gt & ~pr).sum()))
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preds', required=True)
    ap.add_argument('--raw', required=True, help='Dataset50X raw dir (case_mapping.csv)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--root', default='/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease')
    args = ap.parse_args()
    preds = Path(args.preds)
    per_patch, patients = [], defaultdict(lambda: [0.0, 0.0, 0.0, 0])  # tp fp fn n
    for r in csv.DictReader(open(Path(args.raw) / 'case_mapping.csv', newline='')):
        if r['split'] != 'test':
            continue
        cid = r['case_id']
        pr_path = preds / f'{cid}.png'
        if not pr_path.exists():
            print('missing pred', cid)
            continue
        pr = load_bin(pr_path)
        mask_col = 'source_mask' if 'source_mask' in r else 'mask'
        gt = load_bin(Path(args.root) / r[mask_col], pr.shape)
        d, (tp, fp, fn) = dice(gt, pr)
        per_patch.append({'case_id': cid, 'patient_id': r['patient_id'], 'dice': d})
        p = patients[r['patient_id']]
        p[0] += tp; p[1] += fp; p[2] += fn; p[3] += 1
    patch_mean = float(np.mean([x['dice'] for x in per_patch]))
    pat_micro, pat_mean = {}, []
    for pid, (tp, fp, fn, n) in patients.items():
        pat_mean.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0)
        pat_micro[pid] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0
    result = {
        'n_test': len(per_patch),
        'test_patch_dice_mean': patch_mean,
        'test_patient_dice_micro_mean': float(np.mean(pat_mean)),
        'per_patient_micro': pat_micro,
        'per_patch': per_patch,
    }
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(f"n={result['n_test']} test_patch_dice={patch_mean:.4f} "
          f"test_patient_dice(micro-mean)={result['test_patient_dice_micro_mean']:.4f}")
if __name__ == '__main__':
    main()
