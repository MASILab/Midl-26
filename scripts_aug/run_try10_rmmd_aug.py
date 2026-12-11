#!/usr/bin/env python3
"""Standalone addition of ONE arm, try10/soft_dice_rmmd, to the 20% GVHD augmentation
study. Reuses the existing functions unchanged, so the protocol is exactly the one used
for try9_rmmd and try10_dis_grad; nothing already computed is rerun or overwritten.

    python run_try10_rmmd_aug.py generate    # 20% pig-swap augmentations (GPU)
    python run_try10_rmmd_aug.py dataset     # nnU-Net raw Dataset512
    python run_try10_rmmd_aug.py diagnose    # dE + gate IoU, added to the existing JSON (GPU)
    python run_try10_rmmd_aug.py all         # the three, in that order

Everything is WRITTEN under OUT (your own space); the other study's files under
/XXXX-31/XXXX-11/XXXX-5 are only READ (subset CSVs, Dataset501, the try4 yardstick model, the
existing diagnosis JSON).

  generate  make_try9_try10_augmented.run_one('try10', ...) on the new checkpoint
            -> OUT/comparison_midl/try10_rmmd_augmented_20pct
  dataset   make_nnunet_datasets_try9_try10.build_dataset(...)  (Dataset501 read only)
            -> OUT/nnUNet/raw/Dataset512_GVHD_Erythema_Try10RmmdAug20
  diagnose  diagnose_try9_try10.main() with ARMS = only the new arm. main() hard-codes its
            output in the other study's folder, so that one path is redirected to
            OUT/comparison_midl/aug_diagnosis_try9_try10.json, which = the existing
            file's arms (copied, not recomputed) + the new one.

Each step refuses to run if its output already exists (pass --force to redo it).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TAG = 'try10_rmmd'
CODE = 'XXXX-27/XXXX-1/XXXX-18/try10'
EXP = '/XXXX-31/XXXX-11/XXXX-1/workspace-2/try10/soft_dice_rmmd'
OUT = Path('/XXXX-31/XXXX-11/XXXX-1/workspace-2/aug_study')             # all outputs go here
AUG_DIR = OUT / 'comparison_midl' / 'try10_rmmd_augmented_20pct'
AUG_CSV = f'{TAG}_augmented_list.csv'
RAW = OUT / 'nnUNet' / 'raw' / 'Dataset512_GVHD_Erythema_Try10RmmdAug20'
PREFIX = 'TRY10RMMD'
DIAG_SRC = Path('/XXXX-31/XXXX-11/XXXX-5/comparison_midl/aug_diagnosis_try9_try10.json')  # read only
DIAG_JSON = OUT / 'comparison_midl' / 'aug_diagnosis_try9_try10.json'              # written


def generate(force):
    if (AUG_DIR / AUG_CSV).exists() and not force:
        sys.exit(f'{AUG_DIR / AUG_CSV} exists; augmentations already generated (--force to redo)')
    import make_try9_try10_augmented as gen
    gen.run_one('try10', CODE, EXP, str(AUG_DIR), TAG)


def dataset(force):
    if not (AUG_DIR / AUG_CSV).exists():
        sys.exit(f'{AUG_DIR / AUG_CSV} missing: run "generate" first')
    if RAW.exists():
        if not force:
            sys.exit(f'{RAW} exists (--force deletes and rebuilds it)')
        shutil.rmtree(RAW)
    import make_nnunet_datasets_try9_try10 as nn
    nn.build_dataset(str(RAW), str(AUG_DIR), AUG_CSV, PREFIX)


def diagnose(force):
    if not (AUG_DIR / AUG_CSV).exists():
        sys.exit(f'{AUG_DIR / AUG_CSV} missing: run "generate" first')
    # start from our own copy if it exists, else from the other study's file (read only)
    src = DIAG_JSON if DIAG_JSON.exists() else DIAG_SRC
    old = json.loads(src.read_text()) if src.exists() else {}
    print(f'existing arms from {src}: {[k for k in old if k != TAG]}', flush=True)
    if TAG in old and not force:
        sys.exit(f'{src} already has "{TAG}" (--force to recompute it)')
    DIAG_JSON.parent.mkdir(parents=True, exist_ok=True)
    if DIAG_JSON.exists():
        shutil.copy2(DIAG_JSON, DIAG_JSON.with_name(DIAG_JSON.name + '.bak'))
    import diagnose_try9_try10 as dg
    dg.ARMS = {TAG: (str(AUG_DIR / AUG_CSV), str(AUG_DIR))}
    hard_coded = '/XXXX-31/XXXX-11/XXXX-5/comparison_midl/aug_diagnosis_try9_try10.json'
    tmp = DIAG_JSON.with_name(f'.{TAG}_only.json')
    real_path = dg.Path
    dg.Path = lambda *p: tmp if p and str(p[0]) == hard_coded else real_path(*p)
    try:
        dg.main()                                   # writes tmp, with only TAG
    finally:
        dg.Path = real_path
    new = json.loads(tmp.read_text())
    tmp.unlink()
    merged = {**{k: v for k, v in old.items() if k != TAG}, TAG: new[TAG]}
    DIAG_JSON.write_text(json.dumps(merged, indent=1))
    print(f'{DIAG_JSON}: arms {list(merged)} (only {TAG} computed now)', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['generate', 'dataset', 'diagnose', 'all'])
    ap.add_argument('--force', action='store_true', help='redo a step whose output exists')
    a = ap.parse_args()
    for step in (['generate', 'dataset', 'diagnose'] if a.step == 'all' else [a.step]):
        print(f'===== {step} =====', flush=True)
        {'generate': generate, 'dataset': dataset, 'diagnose': diagnose}[step](a.force)
