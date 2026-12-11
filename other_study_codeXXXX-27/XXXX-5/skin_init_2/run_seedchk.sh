#!/usr/bin/env bash
# Seed stability: does the b1418 test AUROC 0.8463 replicate?
set -u
CODE=XXXX-27/XXXX-5/skin_init_2
SKIN_PY=XXXX-27/XXXX-1/skin_env/bin/python
NN_PY=XXXX-27/XXXX-5/conda/envs/nnunet/bin/python
CLS_CODE=XXXX-27/XXXX-5/code/skin_init/disease_resnet_classifier
OUT=/XXXX-31/XXXX-11/XXXX-5/comparison_midl
GPU=2
run () {  # tag data_root seed
  rm -rf "$OUT/seedchk_$1"
  CUDA_VISIBLE_DEVICES=$GPU "$NN_PY" "$CLS_CODE"/train_resnet_calibrated.py \
    --data_root "$2" --out "$OUT/seedchk_$1" \
    --size 256 --epochs 20 --batch_size 32 --lr 1e-4 --workers 4 --seed $3 > /dev/null 2>&1
  "$NN_PY" -c "
import json
d=json.load(open('$OUT/seedchk_$1/metrics.json'))
r=d['results']
print('$1 seed$3: val %.4f test %.4f auprc %.4f (best_ep %s)'%(
 r['val']['auroc'],r['test']['auroc'],r['test']['auprc'],d['best_epoch']))"
}
B1418=/XXXX-31/XXXX-11/XXXX-5/try4lpips_b1418_aug20
NOAUG=/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease
run b1418_s1 "$B1418" 1
run b1418_s2 "$B1418" 2
run b1418_s3 "$B1418" 3
run noaug_s1 "$NOAUG" 1
echo SEEDCHK_DONE
