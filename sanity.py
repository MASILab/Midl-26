#!/usr/bin/env python3
"""Last-minute check that every dataset is split at the patient level.

Checks, per XXXX-34:
  1. no patient appears in more than one split
  2. no source photo appears in more than one split (if a source_photo column exists)
Across datasets:
  3. no patient in the UNLABELED train split is in the LABELED val/test splits
     (and the reverse: no labeled-train patient in unlabeled val/test)

Standard library only. Exit code 1 if any check fails.

Usage:
  python check_patient_splits.py            # uses the default paths below
  python check_patient_splits.py --show 20  # print up to 20 offending IDs per check
"""
import argparse
import csv
import sys
from collections import defaultdict

LABELED = '/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease/XXXX-34'
UNLABELED = '/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_unlabelled_patches/XXXX-34'
HANDS = '/XXXX-31/XXXX-11/XXXX-1/workspace/dataset/hands_fake_disease/XXXX-34'

PATIENT_COLS = ('patient_id', 'subject_id', 'subject', 'patient', 'id')
PHOTO_COLS = ('source_photo', 'source_image', 'photo')


def norm(x):
    return str(x).strip().upper()


def load(path, patient_col=None):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f'[ERROR] {path} is empty')
    cols = rows[0].keys()
    pcol = patient_col or next((c for c in PATIENT_COLS if c in cols), None)
    if pcol is None or 'split' not in cols:
        sys.exit(f'[ERROR] {path}: need a split column and one of {PATIENT_COLS}; '
                 f'found {list(cols)}')
    phcol = next((c for c in PHOTO_COLS if c in cols), None)
    pats, photos, n = defaultdict(set), defaultdict(set), defaultdict(int)
    for r in rows:
        s = r['split'].strip()
        n[s] += 1
        pats[s].add(norm(r[pcol]))
        if phcol and r[phcol]:
            photos[s].add(r[phcol].strip())
    return dict(pats), dict(photos), dict(n), pcol, phcol


def report(name, pairs, show):
    ok = True
    for (a, sa), (b, sb) in pairs:
        both = sa & sb
        status = 'OK  ' if not both else 'FAIL'
        print(f'  [{status}] {a} vs {b}: {len(both)} shared')
        if both:
            ok = False
            print('         e.g.', sorted(both)[:show])
    return ok


def within(name, path, show, patient_col=None):
    pats, photos, n, pcol, phcol = load(path, patient_col)
    print(f'\n=== {name}: {path}')
    print(f'  patient column: {pcol}; photo column: {phcol or "(none)"}')
    for s in sorted(n):
        print(f'  {s:>12}: {n[s]:6d} patches, {len(pats[s]):4d} patients')
    splits = sorted(pats)
    pairs = [((a, pats[a]), (b, pats[b])) for i, a in enumerate(splits) for b in splits[i + 1:]]
    print('  patients shared between splits:')
    ok = report(name, pairs, show)
    if phcol:
        pairs = [((a, photos[a]), (b, photos[b])) for i, a in enumerate(splits)
                 for b in splits[i + 1:]]
        print('  source photos shared between splits:')
        ok = report(name, pairs, show) and ok
    return ok, pats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labeled', default=LABELED)
    ap.add_argument('--unlabeled', default=UNLABELED)
    ap.add_argument('--hands', default=HANDS)
    ap.add_argument('--hands_patient_col', default=None,
                    help='override if the Hands subject column is not auto-detected')
    ap.add_argument('--show', type=int, default=10)
    a = ap.parse_args()

    ok_l, lab = within('cGVHD labeled', a.labeled, a.show)
    ok_u, unl = within('cGVHD unlabeled', a.unlabeled, a.show)
    ok_h, _ = within('Hands (synthetic disease)', a.hands, a.show, a.hands_patient_col)

    print('\n=== cGVHD labeled vs unlabeled (cross-dataset leakage)')
    get = lambda d, s: d.get(s, set())
    held_lab = get(lab, 'val') | get(lab, 'test')
    held_unl = get(unl, 'val') | get(unl, 'test')
    pairs = [(('unlabeled train', get(unl, 'train')), ('labeled val+test', held_lab)),
             (('labeled train', get(lab, 'train')), ('unlabeled val+test', held_unl)),
             (('unlabeled train', get(unl, 'train')), ('labeled test', get(lab, 'test')))]
    ok_x = report('cross', pairs, a.show)
    all_lab = set().union(*lab.values())
    all_unl = set().union(*unl.values())
    print(f'  (info) patients in both datasets at all: {len(all_lab & all_unl)} '
          f'of {len(all_lab)} labeled / {len(all_unl)} unlabeled. If this is 0, also '
          f'check that the two files use the same patient-ID format.')

    ok = ok_l and ok_u and ok_h and ok_x
    print('\nRESULT:', 'ALL PATIENT-LEVEL CHECKS PASSED' if ok else 'SOME CHECKS FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
