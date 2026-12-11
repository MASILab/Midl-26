#!/usr/bin/env bash
# Launch the try4+LPIPS semi-supervised run (try7-style 50% LPIPS mixture in w_rec).
# Same hyperparameters as the original minimal run; new --out; unlabeled_root
# points at the existing British-spelling dataset (256_unlabeled_patches no longer exists).
set -eu
cd XXXX-27/XXXX-5/skin_init_2/semisupervised_try4_lpips

# pick the GPU with the most free memory
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
echo "$(date '+%F %T') launching on GPU $GPU"

export PYTHONUNBUFFERED=1
UNLAB_ROOT=${UNLAB_ROOT:-/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_unlabelled_patches}
CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=XXXX-27/XXXX-5/pylibs \
  nohup XXXX-27/XXXX-1/skin_env/bin/python train.py \
    --data_root /XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease \
    --unlabeled_root "$UNLAB_ROOT" \
    --out /XXXX-31/XXXX-11/XXXX-5/oct_NIH/try4_unsupervised/minimal_lpips \
    --skin_dim 2 --skin_hw 64 --pig_dim 16 --disease_dim 2 --disease_hw 32 \
    --decolour rand --lesion_dropout_p 0.1  --pig_positives healthy \
    --w_rec 1.0 --w_base 0.5 \
    --w_dcon 0.45 --w_pig 0.3 --w_gate 0.6 \
    --w_con 0 --w_kl 0 --w_sparse 0 \
    --w_ita 0 --w_piginv 0 --w_tone 0 \
    --lr 1e-5 --batch_sets 16 --epochs 300 \
    --unsup_ramp 10 --w_unsup 1 --unlab_ratio 2 --w_sparse_unlab 0 \
    > /XXXX-31/XXXX-11/XXXX-5/oct_NIH/try4_unsupervised/minimal_lpips.log 2>&1 &

echo "PID $!  log: /XXXX-31/XXXX-11/XXXX-5/oct_NIH/try4_unsupervised/minimal_lpips.log"
