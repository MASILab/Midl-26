#!/usr/bin/env bash
# Downstream rerun #2 for the try4+LPIPS model: lambda-blended augmentations
# (strength-controlled recolour, dE tuned into the SCCI/try7 winning band).
set -u
OUT=/XXXX-31/XXXX-11/XXXX-5/comparison_midl
CODE=XXXX-27/XXXX-5/skin_init_2
SKIN_PY=XXXX-27/XXXX-1/skin_env/bin/python
NNENV=XXXX-27/XXXX-5/conda/envs/nnunet/bin
CLS_CODE=XXXX-27/XXXX-5/code/skin_init/disease_resnet_classifier
export nnUNet_raw=/XXXX-31/XXXX-11/XXXX-5/nnUNet/raw
export nnUNet_preprocessed=/XXXX-31/XXXX-11/XXXX-5/nnUNet/preprocessed
export nnUNet_results=/XXXX-31/XXXX-11/XXXX-5/nnUNet/results
export TORCH_HOME=XXXX-27/XXXX-5/.cache/torch
pick_gpu () { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1; }
step () { echo; echo "=============== [$(date '+%F %T')] $* ==============="; }

# 1. lambda-blended augmentation
step "lambda augmentation"
CUDA_VISIBLE_DEVICES=$(pick_gpu) PYTHONPATH=XXXX-27/XXXX-5/pylibs \
  "$SKIN_PY" "$CODE"/make_try4lpips_lam_augmented.py || exit 1

# 2. resnet metadata + training
step "resnet metadata"
"$SKIN_PY" "$CODE"/make_try4lpips_lam_metadata.py || exit 1
step "resnet training"
rm -rf "$OUT"/disease_resnet_aug20_try4lpips_lam_256
CUDA_VISIBLE_DEVICES=$(pick_gpu) "$NNENV/python" "$CLS_CODE"/train_resnet_calibrated.py \
  --data_root /XXXX-31/XXXX-11/XXXX-5/try4lpips_lam_aug20 \
  --out "$OUT"/disease_resnet_aug20_try4lpips_lam_256 \
  --size 256 --epochs 20 --batch_size 32 --lr 1e-4 --workers 4 || exit 1

# 3. nnUNet Dataset506
step "nnunet dataset build"
"$NNENV/python" "$CODE"/make_nnunet_dataset_try4lpips_lam.py || exit 1
step "plan_and_preprocess"
"$NNENV/nnUNetv2_plan_and_preprocess" -d 506 -c 2d --verify_dataset_integrity || exit 1
cp "$nnUNet_raw"/Dataset506_GVHD_Erythema_Try4LpipsLamAug20/splits_final_fold0.json \
   "$nnUNet_preprocessed"/Dataset506_GVHD_Erythema_Try4LpipsLamAug20/splits_final.json

# 4. train + predict
step "nnunet training"
CUDA_VISIBLE_DEVICES=$(pick_gpu) "$NNENV/nnUNetv2_train" 506 2d 0 -tr nnUNetTrainer_250epochs || exit 1
step "prediction"
"$NNENV/nnUNetv2_predict" \
  -i "$nnUNet_raw"/Dataset506_GVHD_Erythema_Try4LpipsLamAug20/imagesTs \
  -o "$OUT"/preds_506 -d 506 -c 2d -f 0 -tr nnUNetTrainer_250epochs --disable_tta || exit 1

# 5. dice eval + dE diagnostic on the new augs
step "eval"
"$SKIN_PY" "$CODE"/eval_dice.py --preds "$OUT"/preds_506 \
  --raw "$nnUNet_raw"/Dataset506_GVHD_Erythema_Try4LpipsLamAug20 --out "$OUT"/dice_506.json
CUDA_VISIBLE_DEVICES=$(pick_gpu) PYTHONPATH=XXXX-27/XXXX-5/pylibs \
  "$SKIN_PY" "$CODE"/diagnose_lam_runner.py > "$CODE"/aug_diagnosis_lam.log 2>&1
echo ALL DONE
