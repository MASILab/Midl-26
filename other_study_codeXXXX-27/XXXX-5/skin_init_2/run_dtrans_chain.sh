#!/usr/bin/env bash
# Disease-transfer arm: healthy train patches painted with donor lesions
# (gate-exact masks). GPU 1 fixed per request.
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
GPU=1
step () { echo; echo "=============== [$(date '+%F %T')] $* ==============="; }

step "disease-transfer augmentation"
CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=XXXX-27/XXXX-5/pylibs \
  "$SKIN_PY" "$CODE"/make_try4lpips_dtrans_augmented.py || exit 1

step "resnet metadata"
"$SKIN_PY" "$CODE"/make_try4lpips_dtrans_metadata.py || exit 1
step "resnet training"
rm -rf "$OUT"/disease_resnet_aug20_try4lpips_dtrans_256
CUDA_VISIBLE_DEVICES=$GPU "$NNENV/python" "$CLS_CODE"/train_resnet_calibrated.py \
  --data_root /XXXX-31/XXXX-11/XXXX-5/try4lpips_dtrans_aug20 \
  --out "$OUT"/disease_resnet_aug20_try4lpips_dtrans_256 \
  --size 256 --epochs 20 --batch_size 32 --lr 1e-4 --workers 4 || exit 1

step "nnunet dataset build"
"$NNENV/python" "$CODE"/make_nnunet_dataset_try4lpips_dtrans.py || exit 1
step "plan_and_preprocess"
"$NNENV/nnUNetv2_plan_and_preprocess" -d 508 -c 2d --verify_dataset_integrity || exit 1
cp "$nnUNet_raw"/Dataset508_GVHD_Erythema_Try4LpipsDtransAug20/splits_final_fold0.json \
   "$nnUNet_preprocessed"/Dataset508_GVHD_Erythema_Try4LpipsDtransAug20/splits_final.json

step "nnunet training"
CUDA_VISIBLE_DEVICES=$GPU "$NNENV/nnUNetv2_train" 508 2d 0 -tr nnUNetTrainer_250epochs || exit 1
step "prediction"
"$NNENV/nnUNetv2_predict" \
  -i "$nnUNet_raw"/Dataset508_GVHD_Erythema_Try4LpipsDtransAug20/imagesTs \
  -o "$OUT"/preds_508 -d 508 -c 2d -f 0 -tr nnUNetTrainer_250epochs --disable_tta || exit 1

step "eval"
"$SKIN_PY" "$CODE"/eval_dice.py --preds "$OUT"/preds_508 \
  --raw "$nnUNet_raw"/Dataset508_GVHD_Erythema_Try4LpipsDtransAug20 --out "$OUT"/dice_508.json
echo ALL DONE
