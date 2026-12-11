#!/usr/bin/env python3
"""Inputs for retraining SCCI on labeled + unlabeled training patches (run_scci_unlab.sh).
Run with the scci env python (needs pyyaml). Reads XXXX-5's files, writes only into --work:

  train_list.csv         the labeled TRAIN patches of XXXX-5's SCCI training list (XXXX-5's list
                         also holds the val patches; they are dropped, so SCCI sees exactly
                         the images the generators train on; a test patch stops the script)
                         + the unlabeled patches the try7/try9/try10 generators trained on:
                         unlabeled train split, minus labeled val/test patients and photos,
                         skin_fraction >= --min_skin (UnlabeledPatches in tryN/utils.py).
                         SCCI reads only "name" (absolute path); source, patient_id and
                         source_photo are there for checks (final_paper/data_check.py)
  train.yaml             XXXX-5's saved training config (SCCI_EXP/gvhd_scci/config_content.yaml)
                         with only data.train.csv, data.train.csv_path_is_relative, log.save
                         changed, and train.epochs / data.train.batch_size if --epochs /
                         --batch_size are given (XXXX-5: 5 epochs, batch 16)
  latents.yaml           XXXX-5's saved latent config (SCCI_EXP/gvhd_latents/config_content.yaml)
                         with only log.resume (the new checkpoint) and log.save changed
  augment_template.yaml  XXXX-5's gvhd_augment20_s2.yaml with only its resume line changed

Stops if XXXX-5's training config resumed from a checkpoint (then this would not be the
same from-scratch training).
"""
import argparse
import copy
import csv
import os
from collections import Counter
from pathlib import Path

import yaml

TRAIN_SAVE, LAT_SAVE = 'gvhd_scci_unlab', 'gvhd_latents_unlab'


def stem(p):
    return str(p).strip().replace('\\', '/').rsplit('/', 1)[-1].rsplit('.', 1)[0]


def read_csv(p):
    with open(p, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def changes(a, b, path=''):
    """Keys whose values differ between two nested dicts."""
    out = []
    for k in sorted(set(a) | set(b), key=str):
        x, y = a.get(k, '<absent>'), b.get(k, '<absent>')
        if isinstance(x, dict) and isinstance(y, dict):
            out += changes(x, y, f'{path}{k}.')
        elif x != y:
            out.append(f'{path}{k}: {x!r} -> {y!r}')
    return out


def write_yaml(old, new, path):
    path.write_text(yaml.dump(new))
    print(f'{path.name}: from XXXX-5\'s config, changed only:')
    for c in changes(old, new):
        print(f'    {c}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', required=True)
    ap.add_argument('--metadata', required=True, help='labeled GVHD XXXX-34 (the study split)')
    ap.add_argument('--scci_exp', required=True, help="XXXX-5's SCCI experiment dir")
    ap.add_argument('--template', required=True, help="XXXX-5's gvhd_augment20_s2.yaml")
    ap.add_argument('--unlabeled', required=True, help='unlabeled patch root (XXXX-34)')
    ap.add_argument('--epochs', type=int, help="train.epochs (default: XXXX-5's)")
    ap.add_argument('--batch_size', type=int, help="data.train.batch_size (default: XXXX-5's)")
    ap.add_argument('--min_skin', type=float, default=1.0, help='as --unlab_min_skin of the generators')
    a = ap.parse_args()
    work, exp = Path(a.work).resolve(), Path(a.scci_exp)
    work.mkdir(parents=True, exist_ok=True)

    meta = read_csv(a.metadata)
    split_of = {stem(r['image']): r['split'] for r in meta}
    ex_p = {r['patient_id'] for r in meta if r['split'] in ('val', 'test')}
    ex_f = {r['source_photo'] for r in meta if r['split'] in ('val', 'test')}

    # ---- training list
    tc = yaml.safe_load((exp / 'gvhd_scci' / 'config_content.yaml').read_text())
    assert not tc['log'].get('resume'), \
        f"XXXX-5's SCCI training resumed from {tc['log']['resume']!r}: not a from-scratch run; ask before going on"
    tr = tc['data']['train']
    names = [r[tr['csv_A_column']] for r in read_csv(tr['csv'])]
    listed = [os.path.join(tr['root'], n) if tr.get('csv_path_is_relative') else n for n in names]
    c = Counter(split_of.get(stem(n), 'not in metadata') for n in listed)
    print(f"XXXX-5's SCCI training list {tr['csv']}: {len(listed)} images: {dict(c)}")
    assert set(c) <= {'train', 'val'}, "XXXX-5's SCCI list has test or unknown images: stopping"
    labeled = [n for n in listed if split_of[stem(n)] == 'train']
    print(f'  kept the {len(labeled)} train patches; dropped {c["val"]} val patches')
    miss = [n for n in labeled if not os.path.isfile(n)]
    assert not miss, f'{len(miss)} labeled images missing, e.g. {miss[:2]}'
    uroot = Path(a.unlabeled)
    U = [r for r in read_csv(uroot / 'XXXX-34') if r['split'] == 'train'
         and r['patient_id'] not in ex_p and (r.get('source_photo') or '') not in ex_f
         and float(r.get('skin_fraction') or 1.0) >= a.min_skin]
    miss = [r['image'] for r in U if not (uroot / r['image']).is_file()]
    assert not miss, f'{len(miss)} unlabeled images missing, e.g. {miss[:2]}'
    with open(work / 'train_list.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['name', 'source', 'patient_id', 'source_photo'])
        by = {stem(r['image']): r for r in meta}
        for n in labeled:
            r = by[stem(n)]
            w.writerow([n, 'labeled', r['patient_id'], r['source_photo']])
        for r in U:
            w.writerow([str(uroot / r['image']), 'unlabeled', r['patient_id'], r.get('source_photo', '')])
    lab_p = {r['patient_id'] for r in meta if r['split'] == 'train'}
    up = {r['patient_id'] for r in U}
    print(f'train_list.csv: {len(labeled)} labeled train patches (XXXX-5\'s list) + {len(U)} unlabeled patches '
          f'({len(up)} patients: {len(up & lab_p)} also labeled-train, {len(up - lab_p)} unlabeled only) '
          f'= {len(labeled) + len(U)}')

    # ---- configs
    new = copy.deepcopy(tc)
    new['data']['train']['csv'] = str(work / 'train_list.csv')
    new['data']['train']['csv_path_is_relative'] = False
    new['log']['save'] = TRAIN_SAVE
    if a.epochs:
        new['train']['epochs'] = a.epochs
    if a.batch_size:
        new['data']['train']['batch_size'] = a.batch_size
    write_yaml(tc, new, work / 'train.yaml')

    lc = yaml.safe_load((exp / 'gvhd_latents' / 'config_content.yaml').read_text())
    newl = copy.deepcopy(lc)
    newl['log']['resume'] = str(work / 'experiment' / TRAIN_SAVE / 'model' / 'latest.pt')
    newl['log']['save'] = LAT_SAVE
    write_yaml(lc, newl, work / 'latents.yaml')

    text = Path(a.template).read_text()
    old = yaml.safe_load(text)['log']['resume']
    line = f'  resume: {old}\n'
    assert text.count(line) == 1, f'{a.template}: expected one line {line!r}'
    (work / 'augment_template.yaml').write_text(text.replace(line, f"  resume: {newl['log']['resume']}\n"))
    print(f'augment_template.yaml: XXXX-5\'s {Path(a.template).name}, resume {old} -> {newl["log"]["resume"]}')


if __name__ == '__main__':
    main()
