#!/usr/bin/env bash
# Whole experiment, start to finish (run inside tmux / screen, it takes days):
#   1. G1 on GPU 1 and G2 on GPU 2, in parallel (try10/experiments_dgate.txt explains them)
#   2. inference + factor swaps + automatic choice of the best config
#      (try10/command_dgate_analysis.txt)
#   3. hands training with the chosen config, on GPU 1
#   4. hands inference + comparison against LaMa (single patch, whole hand) and cgDDI;
#      the baselines' cached results are reused, not recomputed
# Usage:  bash XXXX-27/XXXX-1/XXXX-18/try10/run_dgate.sh
set -euo pipefail

BASE=XXXX-27/XXXX-1/XXXX-18
ENV=XXXX-27/XXXX-1/XXXX-30               # python environment for every step
GVHD_DATA=/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease
UNLAB=/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_unlabelled_patches/
GVHD_OUT=/XXXX-31/XXXX-11/XXXX-1/workspace-2/try10
LOGS=$BASE/try10/gvhd_1

cd $BASE/try10
# stop early if the server copy is older than this experiment
grep -q -- "--gate_recon_grad" train.py \
  || { echo "train.py has no --gate_recon_grad: git pull first"; exit 1; }
[ -f $BASE/inference/analysis/factor_analysis_composite/select_config.py ] \
  || { echo "select_config.py missing: git pull first"; exit 1; }
source $ENV/bin/activate
mkdir -p $LOGS

COMMON="--data_root $GVHD_DATA --unlabeled_root $UNLAB \
  --skin_dim 2 --skin_hw 64 --pig_dim 32 --disease_dim 2 --disease_hw 32 \
  --decolour rmmd --lesion_dropout_p 0.0 --upsample resize \
  --w_tcons 0.0 --w_rec 1 --w_pig 0.2 \
  --w_dcon 0.2 --dcon_target dense --w_tone 0.0 \
  --w_gate 1.2 --gate_dice_mix 0 --zd_gate_grad 0.3 \
  --inject_ratio 0.5 --inject_start 30 --w_inj 1.0 \
  --unsup_ramp 10 --w_unsup 1 --unlab_ratio 2 --unlab_min_skin 1 \
  --lr 8e-6 --batch_sets 32 --epochs 200 --resume"

# ---- 1. G1 (GPU 1) and G2 (GPU 2) in parallel -----------------------------------------
G1=soft_dice_rmmd_dcon_zdgate_resize            # dense dcon + mask gradient into Z_d
G2=soft_dice_rmmd_dcon_zdgate_maskgate_resize   # G1 + gate trained only by mask losses
echo "$(date)  training G1 on GPU 1 -> $LOGS/gvhd_try10_$G1.txt"
CUDA_VISIBLE_DEVICES=1 python train.py $COMMON --out $GVHD_OUT/$G1 \
  > $LOGS/gvhd_try10_$G1.txt 2>&1 &
P1=$!
echo "$(date)  training G2 on GPU 2 -> $LOGS/gvhd_try10_$G2.txt"
CUDA_VISIBLE_DEVICES=2 python train.py $COMMON --gate_recon_grad 0 --out $GVHD_OUT/$G2 \
  > $LOGS/gvhd_try10_$G2.txt 2>&1 &
P2=$!
trap 'kill $P1 $P2 2>/dev/null' INT TERM        # Ctrl-C stops both trainings

s1=0; wait $P1 || s1=$?
s2=0; wait $P2 || s2=$?
trap - INT TERM
if [ $s1 -ne 0 ] || [ $s2 -ne 0 ]; then
  echo "$(date)  training failed (G1 exit $s1, G2 exit $s2): see the logs above"; exit 1
fi
echo "$(date)  G1 and G2 done"

# ---- 2-4. analysis, config choice, hands run + hands comparison (GPU 1) ----------------
# (command_dgate_analysis.txt activates the same environment itself.)
bash $BASE/try10/command_dgate_analysis.txt
echo "$(date)  done. Hands comparison: /XXXX-31/XXXX-11/XXXX-1/workspace-2/inpaint_test_info/experiments/comparison_nooverlap_try10_dgate/summary.txt"
echo "Choice: $(grep -m1 'CHOSEN for hands' \
  XXXX-27/XXXX-1/visuals/try10_gvhd/factor_swaps_dgate/selection/selection.txt)"