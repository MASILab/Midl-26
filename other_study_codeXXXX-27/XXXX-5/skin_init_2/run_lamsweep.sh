#!/usr/bin/env bash
# Lambda-band sweep on ResNet: bands U(6,10) and U(14,18); U(10,14) already
# trained (0.8107 test / 0.7657 val). Selection by VAL AUROC only.
set -u
CODE=XXXX-27/XXXX-5/skin_init_2
SKIN_PY=XXXX-27/XXXX-1/skin_env/bin/python
NN_PY=XXXX-27/XXXX-5/conda/envs/nnunet/bin/python
CLS_CODE=XXXX-27/XXXX-5/code/skin_init/disease_resnet_classifier
OUT=/XXXX-31/XXXX-11/XXXX-5/comparison_midl
export TORCH_HOME=XXXX-27/XXXX-5/.cache/torch
GPU=2
echo "sweep GPU $GPU"
for TAGDHI in "b68 6 10" "b1418 14 18"; do
  set -- $TAGDHI
  TAG=$1; DLO=$2; DHI=$3
  echo "===== band $TAG dE[$DLO,$DHI] $(date '+%F %T') ====="
  CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=XXXX-27/XXXX-5/pylibs \
    "$SKIN_PY" "$CODE"/make_lamsweep_augmented.py --dlo $DLO --dhi $DHI --tag $TAG || exit 1
  "$SKIN_PY" "$CODE"/make_lamsweep_metadata.py --tag $TAG || exit 1
  rm -rf "$OUT"/disease_resnet_aug20_try4lpips_${TAG}_256
  CUDA_VISIBLE_DEVICES=$GPU "$NN_PY" "$CLS_CODE"/train_resnet_calibrated.py \
    --data_root /XXXX-31/XXXX-11/XXXX-5/try4lpips_${TAG}_aug20 \
    --out "$OUT"/disease_resnet_aug20_try4lpips_${TAG}_256 \
    --size 256 --epochs 20 --batch_size 32 --lr 1e-4 --workers 4 || exit 1
  "$NN_PY" -c "
import json
d=json.load(open('$OUT/disease_resnet_aug20_try4lpips_${TAG}_256/metrics.json'))['results']
print('$TAG VAL auroc %.4f auprc %.4f | TEST auroc %.4f auprc %.4f'%(
 d['val']['auroc'],d['val']['auprc'],d['test']['auroc'],d['test']['auprc']))"
done
echo SWEEP_DONE
