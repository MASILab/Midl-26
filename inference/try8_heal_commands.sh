#!/usr/bin/env bash
# try8 "heal" runs:
#   A. GVHD factor analysis   : gvhd_experiments/try8_heal_try1 on 256_patches_more_disease
#   B. hands paired comparison: try8/heal_hands_try1 vs try7 / try7_base / try5 / try6 / LaMa
# Both trained with --tex_context 4; the loaders now build Model from every
# checkpoint arg its constructor accepts, so no extra flags are needed.
set -euo pipefail          # stop at the first failing step
source XXXX-27/XXXX-1/XXXX-30/bin/activate

BASE=XXXX-27/XXXX-1/XXXX-18
INF=$BASE/inference
T8=$BASE/try8
FS=/XXXX-31/XXXX-11/XXXX-1
export CUDA_VISIBLE_DEVICES=2

# =====================================================================
# A. GVHD factor analysis -- try8_heal_try1
# =====================================================================
DATA_GVHD=$FS/oct_NIH/256_patches_more_disease
CK_GVHD=$FS/workspace-2/gvhd_experiments/try8_heal_try1/best_auroc.pt
OUT_GVHD=XXXX-27/XXXX-1/visuals/try8/visuals/try8_heal_try1
mkdir -p "$OUT_GVHD/inference"

cd "$INF"
python -u vae_inference.py \
  --ckpt "$CK_GVHD" --model_script "$T8/model.py" \
  --data-root "$DATA_GVHD" --out "$OUT_GVHD/inference" \
  --splits val test --batch-size 1000 --workers 8 \
  --device auto --seed 42 --resume

cd "$INF/analysis/factor_analysis_composite"
python -u eval_unpaired.py \
  --run "try8_heal_try1=$OUT_GVHD/inference" \
  --out "$OUT_GVHD" \
  > "$OUT_GVHD/eval.log" 2>&1

# =====================================================================
# B. hands comparison, TEST split only:
#    try8/heal_hands_try1  vs  LaMa whole-hand  vs  cgDDI whole-hand
#    The whole-hand runs are the 256x256 crops (crop_whole_to_patches.py).
#    try8 is run on the SAME patch dataset those crops were scored against
#    (their config.json data_root), so every run sees identical pair_ids.
#    Standalone: new --out, no --resume.
# =====================================================================
EXP=$FS/workspace-global/experiments
LAMA_WHOLE=$EXP/lama_whole_hand_patches
CGDDI_WHOLE=$EXP/cgddi_whole_hand_patches
FD=$(python -c "import json; print(json.load(open('$LAMA_WHOLE/config.json'))['data_root'])" \
     | sed "s#^/workspace#$FS/workspace#")
echo "patch dataset: $FD"; ls "$FD/XXXX-34"

CK_HANDS=$FS/workspace-2/try8/heal_hands_try1/best_pig.pt   # hands runs use best_pig.pt
INF_HANDS=$EXP/try8_heal_hands_try1_nooverlap
CMP_OUT=$EXP/comparison_try8_heal_whole_hand

cd "$INF"
python -u vae_inference.py \
  --ckpt "$CK_HANDS" --model_script "$T8/model.py" \
  --data-root "$FD" --out "$INF_HANDS" \
  --splits test --batch-size 450 --workers 8 \
  --device auto --seed 42 --resume

cd "$INF/analysis"
python -u compare_runs.py \
  --run try8_heal=$INF_HANDS \
  --run lama_whole=$LAMA_WHOLE:pseudo_healthy_output \
  --run cgddi_whole=$CGDDI_WHOLE:pseudo_healthy_output \
  --out "$CMP_OUT" \
  --splits test --batch_size 256 --workers 16 \
  --swap_pairs 512 --device cuda --seed 42 \
  > "$CMP_OUT.log" 2>&1

# =====================================================================
# C. GVHD factor analysis -- minimal_lpips (minimal_from_original model,
#    trained per minimal_from_original/experiment.txt). Its train.py saves
#    best_auc.pt / best_psnr.pt / best_dice.pt (no best_auroc.pt).
# =====================================================================
MIN=$BASE/minimal_from_original
CK_MIN=/XXXX-31/XXXX-11/XXXX-5/oct_NIH/try4_unsupervised/minimal_lpips/best_auc.pt
OUT_MIN=XXXX-27/XXXX-1/visuals/minimal/minimal_lpips
mkdir -p "$OUT_MIN/inference"

cd "$INF"
python -u vae_inference.py \
  --ckpt "$CK_MIN" --model_script "$MIN/model.py" \
  --data-root "$DATA_GVHD" --out "$OUT_MIN/inference" \
  --splits val test --batch-size 1000 --workers 8 \
  --device auto --seed 42 --resume

cd "$INF/analysis/factor_analysis_composite"
python -u eval_unpaired.py \
  --run "minimal_lpips=$OUT_MIN/inference" \
  --out "$OUT_MIN" \
  > "$OUT_MIN/eval.log" 2>&1

# Side-by-side with try8_heal_try1 (reuses both metrics.json, no recompute)
CMP_GVHD=XXXX-27/XXXX-1/visuals/compare_gvhd_try8heal_vs_minimal
mkdir -p "$CMP_GVHD"
cp -r "$OUT_GVHD/try8_heal_try1" "$OUT_MIN/minimal_lpips" "$CMP_GVHD/"
python -u eval_unpaired.py --resume \
  --run "try8_heal_try1=$OUT_GVHD/inference" \
  --run "minimal_lpips=$OUT_MIN/inference" \
  --out "$CMP_GVHD" > "$CMP_GVHD/compare.log" 2>&1

echo "All commands finished."
echo "GVHD factor analysis (try8_heal_try1): $OUT_GVHD"
echo "Hands comparison:                      $CMP_OUT"
echo "GVHD factor analysis (minimal_lpips):  $OUT_MIN"
echo "GVHD try8 vs minimal:                  $CMP_GVHD"
