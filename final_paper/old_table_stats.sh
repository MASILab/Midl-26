#!/usr/bin/env bash
# Confidence intervals and paired tests for the OLD paper table (tab:fst_stratified):
# XXXX-5's comparison_midl runs, scored with the same stats.py as the new study.
#
#   bash final_paper/old_table_stats.sh            -> $OUT/stats.md
#
# Rows of the old table and their runs (all read only, nothing in XXXX-5's dirs is written):
#   none                                ResNet disease_resnet_more_disease_256,   nnU-Net Dataset501 run 1 (dice_501.json)
#   scci_random                         ResNet disease_resnet_aug20_scci_256,     nnU-Net Dataset502 (dice_502.json)
#   try10_soft_dice_rmmd_dis_grad_random ResNet disease_resnet_aug20_try10_256,   nnU-Net Dataset511 (dice_511.json)
# OUT gets one folder per row with symlinks in the layout stats.py reads
# (<arm>/resnet -> ResNet run, <arm>/dice.json, <arm>/nnUNet/raw/Dataset600_GVHD/case_mapping.csv).
# Every arm uses Dataset501's case_mapping.csv: the three Dice files score the same 342 test
# cases with the same case ids; the script checks that 502/511 map those ids to the same images.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
CM=${CM:-/XXXX-31/XXXX-11/XXXX-5/comparison_midl}
RAW=${RAW:-/XXXX-31/XXXX-11/XXXX-5/nnUNet/raw}
ROOT=${ROOT:-/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease}
METADATA=${METADATA:-$ROOT/XXXX-34}
OUT=${OUT:-/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/old_table_stats}
PY=${PY:-XXXX-27/XXXX-5/conda/envs/nnunet/bin/python}
MAP=$RAW/Dataset501_GVHD_Erythema/case_mapping.csv

ARMS=(
  "none|$CM/disease_resnet_more_disease_256|$CM/dice_501.json"
  "scci_random|$CM/disease_resnet_aug20_scci_256|$CM/dice_502.json"
  "try10_soft_dice_rmmd_dis_grad_random|$CM/disease_resnet_aug20_try10_256|$CM/dice_511.json"
)
[ -f "$MAP" ] || { echo "missing $MAP"; exit 1; }
mkdir -p "$OUT" || exit 1
for A in "${ARMS[@]}"; do
  IFS='|' read -r NAME RES DICE <<< "$A"
  [ -f "$RES/test_predictions.csv" ] || { echo "missing $RES/test_predictions.csv"; exit 1; }
  [ -f "$DICE" ] || { echo "missing $DICE"; exit 1; }
  D=$OUT/$NAME
  mkdir -p "$D/nnUNet/raw/Dataset600_GVHD" || exit 1
  ln -sfn "$RES" "$D/resnet"
  ln -sfn "$DICE" "$D/dice.json"
  ln -sfn "$MAP" "$D/nnUNet/raw/Dataset600_GVHD/case_mapping.csv"
done

# the three Dice files must score the same test cases, and 502/511 must map them to the same images
"$PY" - "$MAP" "$RAW" "$CM" <<'EOF' || exit 1
import csv, glob, json, sys
m501, raw, cm = sys.argv[1:4]
norm = lambda p: '/'.join(str(p).split('/')[-2:])
ref = {r['case_id']: norm(r.get('image') or r.get('source_image')) for r in csv.DictReader(open(m501))}
ids = {k: [e['case_id'] for e in json.load(open(f'{cm}/dice_{k}.json'))['per_patch']] for k in ('501', '502', '511')}
assert ids['501'] == ids['502'] == ids['511'], 'dice_501/502/511 score different test cases'
for k in ('502', '511'):
    maps = glob.glob(f'{raw}/Dataset{k}_*/case_mapping.csv')
    if not maps:
        print(f'note: no Dataset{k} case_mapping.csv found; image check skipped'); continue
    other = {r['case_id']: norm(r.get('image') or r.get('source_image')) for r in csv.DictReader(open(maps[0]))}
    bad = [c for c in ids[k] if other.get(c) != ref.get(c)]
    assert not bad, f'Dataset{k}: {len(bad)} test case ids map to other images than Dataset501, e.g. {bad[:3]}'
    print(f'Dataset{k}: {len(ids[k])} test cases map to the same images as Dataset501')
EOF

"$PY" "$REPO/aug_pipeline/stats.py" --out "$OUT" --metadata "$METADATA" --root "$ROOT" || exit 1
echo "done: $OUT/stats.md (patch-level sections = the old table's bins, ITA > 28 = I-III)"
