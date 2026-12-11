#!/usr/bin/env bash
# Full downstream rerun for the try4+LPIPS model (after training completes):
# augmentation -> resnet metadata -> nnUNet Dataset505 -> train/predict/eval
# -> calibrated ResNet18. Mirrors the MIDL try4 pipeline (docs/gvhd_commands.sh).
set -u
OUT=/XXXX-31/XXXX-11/XXXX-5/comparison_midl
RUN=/XXXX-31/XXXX-11/XXXX-5/oct_NIH/try4_unsupervised/minimal_lpips
SKIN_PY=XXXX-27/XXXX-1/skin_env/bin/python
NNENV=XXXX-27/XXXX-5/conda/envs/nnunet/bin
CODE=XXXX-27/XXXX-5/skin_init_2
CLS_CODE=XXXX-27/XXXX-5/code/skin_init/disease_resnet_classifier
export nnUNet_raw=/XXXX-31/XXXX-11/XXXX-5/nnUNet/raw
export nnUNet_preprocessed=/XXXX-31/XXXX-11/XXXX-5/nnUNet/preprocessed
export nnUNet_results=/XXXX-31/XXXX-11/XXXX-5/nnUNet/results
export TORCH_HOME=XXXX-27/XXXX-5/.cache/torch
pick_gpu () { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1; }
step () { echo; echo "=============== [$(date '+%F %T')] $* ==============="; }

# 0. wait for training to finish (metrics.json is written at the very end)
step "waiting for $RUN/metrics.json"
while [ ! -f "$RUN/metrics.json" ]; do sleep 300; done
echo "training complete"

# 1. augmentation (848 pig-swapped images)
step "augmentation"
GPU=$(pick_gpu)
CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=XXXX-27/XXXX-5/pylibs \
  "$SKIN_PY" "$CODE"/make_try4lpips_augmented.py || exit 1

# 2. resnet metadata (6079 original + 848 augmented rows)
step "resnet metadata"
"$SKIN_PY" "$CODE"/make_try4lpips_augmented_metadata.py || exit 1

# 3. resnet18 calibrated, 20% augmented
step "resnet training"
CUDA_VISIBLE_DEVICES=$(pick_gpu) "$NNENV/python" "$CLS_CODE"/train_resnet_calibrated.py \
  --data_root /XXXX-31/XXXX-11/XXXX-5/try4lpips_aug20 \
  --out "$OUT"/disease_resnet_aug20_try4lpips_256 \
  --size 256 --epochs 20 --batch_size 32 --lr 1e-4 --workers 4 || exit 1

# 4. nnUNet Dataset505 + custom split file
step "nnunet dataset build"
"$NNENV/python" "$CODE"/make_nnunet_dataset_try4lpipsaug.py || exit 1

# 5. plan + preprocess (then install the patient-level fold-0 split)
step "plan_and_preprocess"
"$NNENV/nnUNetv2_plan_and_preprocess" -d 505 -c 2d --verify_dataset_integrity || exit 1
cp "$nnUNet_raw"/Dataset505_GVHD_Erythema_Try4LpipsAug20/splits_final_fold0.json \
   "$nnUNet_preprocessed"/Dataset505_GVHD_Erythema_Try4LpipsAug20/splits_final.json

# 6. train 250 epochs 2d fold0
step "nnunet training"
CUDA_VISIBLE_DEVICES=$(pick_gpu) "$NNENV/nnUNetv2_train" 505 2d 0 -tr nnUNetTrainer_250epochs || exit 1

# 7. predict test set
step "prediction"
"$NNENV/nnUNetv2_predict" \
  -i "$nnUNet_raw"/Dataset505_GVHD_Erythema_Try4LpipsAug20/imagesTs \
  -o "$OUT"/preds_505 -d 505 -c 2d -f 0 -tr nnUNetTrainer_250epochs --disable_tta || exit 1

# 8. dice eval (first re-validate the script on the 504 reference numbers)
step "dice eval"
"$SKIN_PY" "$CODE"/eval_dice.py --preds "$OUT"/preds_504 \
  --raw "$nnUNet_raw"/Dataset504_GVHD_Erythema_Try4Aug20 --out "$OUT"/dice_504_recheck.json
"$SKIN_PY" "$CODE"/eval_dice.py --preds "$OUT"/preds_505 \
  --raw "$nnUNet_raw"/Dataset505_GVHD_Erythema_Try4LpipsAug20 --out "$OUT"/dice_505.json
echo ALL DONE
