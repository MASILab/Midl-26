#!/usr/bin/env python3
"""Fitzpatrick-stratified nnUNet Dice (per-patch, via case_mapping + ITA).

Joins each comparison_midl/dice_*.json's per_patch entries to their source
patch through Dataset501/case_mapping.csv, assigns Fitzpatrick groups from
patch ITA (gvhd_ita/XXXX-34, Chardon bounds), and reports group means.
"""
import csv
import glob
import json
import os
import statistics as st

ROOT = '/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease'
MAP_CSV = '/XXXX-31/XXXX-11/XXXX-5/nnUNet/raw/Dataset501_GVHD_Erythema/case_mapping.csv'
ITA_CSV = '/XXXX-31/XXXX-11/XXXX-5/gvhd_ita/XXXX-34'
OUT_DIR = '/XXXX-31/XXXX-11/XXXX-5/comparison_midl/fitz_stratified'


def group_of(ita):
    return '1-3' if ita > 26 else '4-6'


def main():
    mapping = {}
    for r in csv.DictReader(open(MAP_CSV)):
        img = r.get('image') or r.get('source_image')
        if img and not img.startswith('/'):
            img = os.path.join(ROOT, img)
        mapping[r['case_id']] = img
    print('case_mapping rows:', len(mapping), 'cols:', list(r.keys()))

    ita_by_image = {}
    for r in csv.DictReader(open(ITA_CSV)):
        ita_by_image[os.path.join(ROOT, r['image'])] = float(r['ita'])

    lines = ['| dice json | n(1-3) | dice 1-3 | n(4-6) | dice 4-6 | unjoined |',
             '|---|---|---|---|---|---|']
    out = {}
    for f in sorted(glob.glob(
            '/XXXX-31/XXXX-11/XXXX-5/comparison_midl/dice_*.json')):
        d = json.load(open(f))
        if 'per_patch' not in d:
            continue
        buckets = {'1-3': [], '4-6': []}
        nmiss = 0
        for e in d['per_patch']:
            img = mapping.get(e['case_id'])
            ita = ita_by_image.get(img) if img else None
            if ita is None:
                nmiss += 1
                continue
            buckets[group_of(ita)].append(e['dice'])
        name = os.path.basename(f).replace('.json', '')
        res = {'n_unjoined': nmiss}
        for g, v in buckets.items():
            res[g] = {'n': len(v),
                      'mean': round(st.mean(v), 4) if v else None}
        out[name] = res
        lines.append(f"| {name} | {res['1-3']['n']} | {res['1-3']['mean']} | "
                     f"{res['4-6']['n']} | {res['4-6']['mean']} | {nmiss} |")
    with open(os.path.join(OUT_DIR, 'dice_summary.md'), 'w') as f:
        f.write('# Fitzpatrick-stratified nnUNet Dice\n\n' + '\n'.join(lines) + '\n')
    json.dump(out, open(os.path.join(OUT_DIR, 'dice_summary.json'), 'w'), indent=1)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
