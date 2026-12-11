#!/usr/bin/env bash
# Queue B (GPU 2): run-to-run replicates for the three key nnUNet arms
# (501 no-aug, 503 try7-raw, 506 LPIPS-lambda). Existing results kept as _r1.
set -u
export nnUNet_raw=/XXXX-31/XXXX-11/XXXX-5/nnUNet/raw
export nnUNet_preprocessed=/XXXX-31/XXXX-11/XXXX-5/nnUNet/preprocessed
export nnUNet_results=/XXXX-31/XXXX-11/XXXX-5/nnUNet/results
export TORCH_HOME=XXXX-27/XXXX-5/.cache/torch
NNENV=XXXX-27/XXXX-5/conda/envs/nnunet/bin
OUT=/XXXX-31/XXXX-11/XXXX-5/comparison_midl
SKIN_PY=XXXX-27/XXXX-1/skin_env/bin/python
declare -A DS=( [501]=Dataset501_GVHD_Erythema [503]=Dataset503_GVHD_Erythema_Try7Aug20 [506]=Dataset506_GVHD_Erythema_Try4LpipsLamAug20 )
for DSID in 501 503 506; do
  D=${DS[$DSID]}
  for R in r2 r3; do
    echo "=============== train $DSID $R $(date '+%F %T') ==============="
    FOLD_DIR="$nnUNet_results/$D/nnUNetTrainer_250epochs__nnUNetPlans__2d/fold_0"
    if [ -d "$FOLD_DIR" ] && [ ! -d "${FOLD_DIR}_r1" ]; then
      mv "$FOLD_DIR" "${FOLD_DIR}_r1"
    fi
    CUDA_VISIBLE_DEVICES=2 "$NNENV/nnUNetv2_train" $DSID 2d 0 -tr nnUNetTrainer_250epochs || exit 1
    echo "=============== predict $DSID $R ==============="
    "$NNENV/nnUNetv2_predict" \
      -i "$nnUNet_raw/$D/imagesTs" \
      -o "$OUT/preds_${DSID}_${R}" -d $DSID -c 2d -f 0 \
      -tr nnUNetTrainer_250epochs --disable_tta || exit 1
    "$SKIN_PY" XXXX-27/XXXX-5/skin_init_2/eval_dice.py \
      --preds "$OUT/preds_${DSID}_${R}" --raw "$nnUNet_raw/$D" \
      --out "$OUT/dice_${DSID}_${R}.json"
  done
done
echo "QUEUE_B_DONE $(date '+%F %T')"
