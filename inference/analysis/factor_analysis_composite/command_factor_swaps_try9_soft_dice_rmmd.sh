#!/usr/bin/env bash
# Factor swaps (pigmentation / texture / disease) for try9_soft_dice_rmmd: table +
# one PNG (and PDF) per swap example, drawn from the 40-60th percentile band of each
# swap's own ratio (pigmentation: pig. follow ratio; texture: tex. follow ratio;
# disease: visible-lesion Dice, since it has no ratio).
#
# Run from anywhere:  bash command_factor_swaps_try9_soft_dice_rmmd.sh
# Output:
#   $OUT/try9_soft_dice_rmmd/gallery_pig_swap/average_01.png ... average_10.png
#   $OUT/try9_soft_dice_rmmd/gallery_texture_swap/average_*.png
#   $OUT/try9_soft_dice_rmmd/gallery_disease_swap/average_*.png   (+ ΔE panel)
#   each gallery_*/gallery.csv: images, rank value, percentile, every metric
#   $OUT/try9_soft_dice_rmmd/factor_swaps.png   main multi-row figure
#   $OUT/summary.txt, summary.csv               the swap table numbers
set -euo pipefail
source XXXX-27/XXXX-1/XXXX-30/bin/activate

BASE=XXXX-27/XXXX-1/XXXX-18
INF=$BASE/inference
DATA=/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease
CKPT=/XXXX-31/XXXX-11/XXXX-1/workspace-2/gvhd_experiments_ablation/try9_soft_dice_rmmd/best_auroc.pt
# inference folder already written by try10/command_gvhd_analysis.txt; --resume
# below skips it if complete, and writes it if not
REF=XXXX-27/XXXX-1/visuals/try10_gvhd/try9_soft_dice_rmmd/inference
OUT=XXXX-27/XXXX-1/visuals/factor_swaps_try9_soft_dice_rmmd
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}

# --- 1. inference on the test split -------------------------------------------------
cd $INF
ls "$CKPT"                 # stops here if the checkpoint is not at this path
python -u vae_inference.py --ckpt $CKPT \
  --model_script $BASE/try9/model.py --data-root $DATA --out $REF \
  --splits test --batch-size 1000 --workers 8 --device auto --seed 42 --resume

# --- 2. factor swaps + 40-60th percentile galleries ---------------------------------
# --bands average      only the 40-60th percentile band (add best / worst for more)
# --average_band 40 60 the band (0 = highest rank value)
# --rank_by ratio      rank each swap by its own ratio (success = combined score)
# --gallery_n 10       PNGs per swap; same --seed -> same examples every rerun
cd $INF/analysis/factor_analysis_composite
python -u factor_swaps.py \
  --run try9_soft_dice_rmmd=$REF \
  --out $OUT \
  --splits test --pairs 5000 --min_ita_gap 10 --fig_rows 3 \
  --bands average --average_band 40 60 --rank_by ratio --gallery_n 10 --seed 42 \
  2>&1 | tee $OUT.log

ls $OUT/try9_soft_dice_rmmd/gallery_*_swap/*.png
