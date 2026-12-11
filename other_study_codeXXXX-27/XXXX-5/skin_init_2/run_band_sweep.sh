#!/usr/bin/env bash
# Delta-E band sweep for SCCI and try7 augmentations (the try4+LPIPS bands
# b68/lam/b1418 already exist). SCCI banding blends its precomputed translation
# outputs (CPU); try7 bands regenerate with the try7 checkpoint (GPU 1).
# ResNet evals wait for the 506 replicate queue (dice_506_r3.json / QUEUE_B_DONE)
# so they never contend with nnUNet, then run sequentially on GPU 2.
set -u
CODE=XXXX-27/XXXX-5/skin_init_2
OUT=/XXXX-31/XXXX-11/XXXX-5/comparison_midl
SKIN_PY=XXXX-27/XXXX-1/skin_env/bin/python
NN_PY=XXXX-27/XXXX-5/conda/envs/nnunet/bin/python
CLS_CODE=XXXX-27/XXXX-5/code/skin_init/disease_resnet_classifier
export TORCH_HOME=XXXX-27/XXXX-5/.cache/torch
step () { echo; echo "=============== [$(date '+%F %T')] $* ==============="; }

# 1. SCCI bands (CPU only)
for B in "b68 6 10" "lam 10 14" "b1418 14 18"; do
  set -- $B
  step "scci band $1 dE[$2,$3]"
  "$SKIN_PY" "$CODE"/make_band_scci.py --tag "$1" --dlo "$2" --dhi "$3" || exit 1
  "$SKIN_PY" "$CODE"/make_band_metadata.py --src scci --tag "$1" || exit 1
done

# 2. try7 bands (GPU 1; lam = U(10,14) already exists)
for B in "b68 6 10" "b1418 14 18"; do
  set -- $B
  step "try7 band $1 dE[$2,$3]"
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=XXXX-27/XXXX-5/pylibs \
    "$SKIN_PY" "$CODE"/make_try7_band_augmented.py --tag "$1" --dlo "$2" --dhi "$3" || exit 1
  "$SKIN_PY" "$CODE"/make_band_metadata.py --src try7 --tag "$1" || exit 1
done

# 3. wait for the nnUNet replicate queue to drain (cap 5 h)
step "waiting for 506 replicates"
deadline=$((SECONDS + 18000))
while [ ! -f "$OUT/dice_506_r3.json" ] && ! grep -q QUEUE_B_DONE "$OUT/queueB.log" 2>/dev/null; do
  [ "$SECONDS" -gt "$deadline" ] && break
  sleep 120
done

# 4. ResNet evals (GPU 2)
for A in scci_b68 scci_lam scci_b1418 try7_b68 try7_b1418; do
  step "resnet $A"
  rm -rf "$OUT/disease_resnet_aug20_${A}_256"
  CUDA_VISIBLE_DEVICES=2 "$NN_PY" "$CLS_CODE"/train_resnet_calibrated.py \
    --data_root /XXXX-31/XXXX-11/XXXX-5/${A}_aug20 \
    --out "$OUT/disease_resnet_aug20_${A}_256" \
    --size 256 --epochs 20 --batch_size 32 --lr 1e-4 --workers 4 || exit 1
  "$NN_PY" -c "
import json
d=json.load(open('$OUT/disease_resnet_aug20_${A}_256/metrics.json'))['results']
print('$A VAL auroc %.4f auprc %.4f | TEST auroc %.4f auprc %.4f'%(
 d['val']['auroc'],d['val']['auprc'],d['test']['auroc'],d['test']['auprc']))"
done
echo BAND_SWEEP_DONE
