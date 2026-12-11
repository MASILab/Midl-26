#!/usr/bin/env bash
# Standalone addition of try10/soft_dice_rmmd to the 20% GVHD augmentation study.
# Nothing already computed (try9_rmmd, try10_dis_grad, Dataset510/511) is rerun.
# Everything is WRITTEN under OUT (your space); /XXXX-31/XXXX-11/XXXX-5 is only READ.
#   1-3  augmentations, nnU-Net raw Dataset512, diagnosis  (run_try10_rmmd_aug.py)
#   4    nnU-Net plan / train / predict for Dataset512, with the SAME trainer, plans,
#        configuration and fold as Dataset511 (read from 511's results folder)
#   5    Dice -> dice_512.json: NOT written yet; the script that produced
#        dice_510/511.json is not in this repo (see the end of this file)
set -euo pipefail
step () { echo; echo "=============== [$(date '+%F %T')] $* ==============="; }

source XXXX-27/XXXX-1/XXXX-30/bin/activate
HERE=XXXX-27/XXXX-1/XXXX-18/scripts_aug
SKIN_PY=$(command -v python)                             # XXXX-30's python
# nnU-Net: your env's nnUNetv2_* if installed there, else the other study's (read only)
if command -v nnUNetv2_train >/dev/null; then NN_BIN=$(dirname "$(command -v nnUNetv2_train)")
else NN_BIN=XXXX-27/XXXX-5/conda/envs/nnunet/bin; fi
echo "python: $SKIN_PY   nnU-Net: $NN_BIN"
OUT=/XXXX-31/XXXX-11/XXXX-1/workspace-2/aug_study                # must match OUT in the .py
NN=$OUT/nnUNet                                              # Dataset512 lives here
OTHER=/XXXX-31/XXXX-11/XXXX-5/nnUNet                              # Dataset511, read only
export nnUNet_raw=$NN/raw nnUNet_preprocessed=$NN/preprocessed nnUNet_results=$NN/results
mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
D512=Dataset512_GVHD_Erythema_Try10RmmdAug20
D511=Dataset511_GVHD_Erythema_Try10DisGradAug20

# ---- 0. can every input from the other study be READ? (stops before any GPU work) ---
step "read access to inputs"
for P in /XXXX-31/XXXX-11/XXXX-5/scci/gvhd_aug20_rel.csv /XXXX-31/XXXX-11/XXXX-5/scci/gvhd_aug20_source.csv \
         "$OTHER/raw/Dataset501_GVHD_Erythema/case_mapping.csv" \
         "$OTHER/raw/Dataset501_GVHD_Erythema/imagesTr" "$OTHER/raw/Dataset501_GVHD_Erythema/labelsTr" \
         "$OTHER/raw/Dataset501_GVHD_Erythema/imagesTs" \
         /XXXX-31/XXXX-11/XXXX-5/oct_NIH/try4_unsupervised/minimal_lpips/best_dice.pt \
         XXXX-27/XXXX-5/skin_init_2/semisupervised_try4_lpips/model.py \
         /XXXX-31/XXXX-11/XXXX-5/comparison_midl/aug_diagnosis_try9_try10.json \
         "$OTHER/results/$D511" "$NN_BIN/nnUNetv2_train" \
         /XXXX-31/XXXX-11/XXXX-1/workspace-2/try10/soft_dice_rmmd/best_auroc.pt; do
  if [ -r "$P" ]; then echo "ok   $P"; else echo "NO READ ACCESS: $P"; BAD=1; fi
done
[ -z "${BAD:-}" ] || { echo "fix read access above (ask the owner), nothing was run"; exit 1; }
mkdir -p "$OUT/comparison_midl"

# ---- 1-3. augmentations, raw dataset, diagnosis (each skips nothing silently: it
#      stops if its output exists; rerun a single step with --force) ----------------
step "augment + dataset + diagnose"
cd "$HERE"
"$SKIN_PY" run_try10_rmmd_aug.py all

# ---- 4. nnU-Net, mirroring Dataset511 ---------------------------------------------
step "nnU-Net settings of $D511"
ls -d "$OTHER/results/$D511"/*/ || { echo "cannot read $OTHER/results/$D511: set OTHER above"; exit 1; }
RUN511=$(ls -d "$OTHER/results/$D511"/*__*__*/ | head -1)   # TRAINER__PLANS__CONFIG
TR=$(basename "$RUN511" | awk -F'__' '{print $1}')
PL=$(basename "$RUN511" | awk -F'__' '{print $2}')
CF=$(basename "$RUN511" | awk -F'__' '{print $3}')
FOLDS=$(ls -d "$RUN511"/fold_* | xargs -n1 basename | sed 's/fold_//' | tr '\n' ' ')
echo "511 used: trainer=$TR plans=$PL configuration=$CF folds=$FOLDS"

step "plan + preprocess $D512"
"$NN_BIN"/nnUNetv2_plan_and_preprocess -d 512 -c "$CF" --verify_dataset_integrity

# patient-level split: 511 trained on its raw splits_final_fold0.json; check how it got
# into preprocessed/ (nnU-Net reads preprocessed/<dataset>/splits_final.json)
step "patient-level split"
if cmp -s <(python3 -c "import json,sys;print(json.load(open(sys.argv[1])))" "$OTHER/preprocessed/$D511/splits_final.json") \
          <(python3 -c "import json,sys;print(json.load(open(sys.argv[1])))" "$OTHER/raw/$D511/splits_final_fold0.json"); then
  echo "511's preprocessed splits_final.json = its raw splits_final_fold0.json: copying the same way"
  cp "$nnUNet_raw/$D512/splits_final_fold0.json" "$nnUNet_preprocessed/$D512/splits_final.json"
else
  echo "511's splits_final.json is NOT its raw splits_final_fold0.json; stopping so you can check"
  exit 1
fi

for F in $FOLDS; do
  step "train $D512 fold $F"
  "$NN_BIN"/nnUNetv2_train 512 "$CF" "$F" -tr "$TR" -p "$PL"
done

step "predict $D512 test set"
PRED=$nnUNet_results/$D512/predictions_test
"$NN_BIN"/nnUNetv2_predict -i "$nnUNet_raw/$D512/imagesTs" -o "$PRED" \
  -d 512 -c "$CF" -tr "$TR" -p "$PL" -f $FOLDS

# ---- 5. Dice -----------------------------------------------------------------------
# dice_510.json / dice_511.json (comparison_midl, per_patch: case_id + dice) were made by
# a script that is not in this repo. Run that same script on $PRED vs the Dataset501
# test labels and save $OUT/comparison_midl/dice_512.json. (fitz_dice.py / fitz_stratify.py
# write into the other study's folder, so they are not run here.)
echo "Predictions: $PRED"
echo "TRY10_RMMD_AUG_DONE (Dice step still to add)"
