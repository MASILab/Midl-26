#!/usr/bin/env bash
# Queue A (GPU 1): training-seed replicates for the model-level LPIPS claim.
# Both arms train on the SAME data (XXXX-5 copy of 256_unlabelled_patches) —
# the existing seed-42 pair is data-confounded (original minimal used the old
# 5878-row dataset). 3 runs x ~4.3 h.
set -u
DATA=/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease
UNLAB=/XXXX-31/XXXX-11/XXXX-5/256_unlabelled_patches
LPIPS_CODE=XXXX-27/XXXX-5/skin_init_2/semisupervised_try4_lpips
ORIG_CODE=XXXX-27/XXXX-1/skin_init_2/semisupervised_try4
OUTBASE=/XXXX-31/XXXX-11/XXXX-5/oct_NIH/try4_unsupervised
PY=XXXX-27/XXXX-1/skin_env/bin/python
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=XXXX-27/XXXX-5/pylibs
run_train () {  # code out seed
  cd "$1"
  CUDA_VISIBLE_DEVICES=1 nohup "$PY" train.py \
    --data_root $DATA --unlabeled_root $UNLAB --out "$2" \
    --skin_dim 2 --skin_hw 64 --pig_dim 16 --disease_dim 2 --disease_hw 32 \
    --decolour rand --lesion_dropout_p 0.1 --pig_positives healthy \
    --w_rec 1.0 --w_base 0.5 --w_dcon 0.45 --w_pig 0.3 --w_gate 0.6 \
    --w_con 0 --w_kl 0 --w_sparse 0 --w_ita 0 --w_piginv 0 --w_tone 0 \
    --lr 1e-5 --batch_sets 16 --epochs 300 \
    --unsup_ramp 10 --w_unsup 1 --unlab_ratio 2 --w_sparse_unlab 0 \
    --seed "$3" > "$2.log" 2>&1
  echo "done $2 $(date '+%F %T')"
}
echo "start lpips_s1 $(date '+%F %T')"
run_train "$LPIPS_CODE" "$OUTBASE/minimal_lpips_s1" 1
echo "start try4_s42_newdata $(date '+%F %T')"
run_train "$ORIG_CODE" "$OUTBASE/try4_seed42_newdata" 42
echo "start try4_s1 $(date '+%F %T')"
run_train "$ORIG_CODE" "$OUTBASE/try4_seed1" 1
echo "QUEUE_A_DONE $(date '+%F %T')"
