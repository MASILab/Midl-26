#!/usr/bin/env bash
# Control arm: lambda-blended augmentations from the ORIGINAL (no-LPIPS)
# try4 minimal best_dice.pt. Answers "is LPIPS needed for augmentation?"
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

step "lambda augmentation (original model)"
CUDA_VISIBLE_DEVICES=$(pick_gpu) PYTHONPATH=XXXX-27/XXXX-5/pylibs \
  "$SKIN_PY" "$CODE"/make_try4orig_lam_augmented.py || exit 1

step "resnet metadata"
"$SKIN_PY" "$CODE"/make_try4orig_lam_metadata.py || exit 1
step "resnet training"
rm -rf "$OUT"/disease_resnet_aug20_try4orig_lam_256
CUDA_VISIBLE_DEVICES=$(pick_gpu) "$NNENV/python" "$CLS_CODE"/train_resnet_calibrated.py \
  --data_root /XXXX-31/XXXX-11/XXXX-5/try4orig_lam_aug20 \
  --out "$OUT"/disease_resnet_aug20_try4orig_lam_256 \
  --size 256 --epochs 20 --batch_size 32 --lr 1e-4 --workers 4 || exit 1

step "nnunet dataset build"
"$NNENV/python" "$CODE"/make_nnunet_dataset_try4orig_lam.py || exit 1
step "plan_and_preprocess"
"$NNENV/nnUNetv2_plan_and_preprocess" -d 507 -c 2d --verify_dataset_integrity || exit 1
cp "$nnUNet_raw"/Dataset507_GVHD_Erythema_Try4OrigLamAug20/splits_final_fold0.json \
   "$nnUNet_preprocessed"/Dataset507_GVHD_Erythema_Try4OrigLamAug20/splits_final.json

step "nnunet training"
CUDA_VISIBLE_DEVICES=$(pick_gpu) "$NNENV/nnUNetv2_train" 507 2d 0 -tr nnUNetTrainer_250epochs || exit 1
step "prediction"
"$NNENV/nnUNetv2_predict" \
  -i "$nnUNet_raw"/Dataset507_GVHD_Erythema_Try4OrigLamAug20/imagesTs \
  -o "$OUT"/preds_507 -d 507 -c 2d -f 0 -tr nnUNetTrainer_250epochs --disable_tta || exit 1

step "eval"
"$SKIN_PY" "$CODE"/eval_dice.py --preds "$OUT"/preds_507 \
  --raw "$nnUNet_raw"/Dataset507_GVHD_Erythema_Try4OrigLamAug20 --out "$OUT"/dice_507.json
echo ALL DONE
