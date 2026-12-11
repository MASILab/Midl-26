#!/usr/bin/env bash
# Start the paper's two jobs in the background (they survive logout), each with its log.
#
#   HANDS_GPU=0 AUG_GPUS=1,2 bash final_paper/launch.sh          # both
#   HANDS_GPU=0 bash final_paper/launch.sh hands                 # hands comparison only
#   AUG_GPUS=1,2 bash final_paper/launch.sh aug                  # augmentation study only
#   BLEND_GPUS=1,2 bash final_paper/launch.sh blend              # blend-strength study only
#   DISEASE_GPUS=1,2 bash final_paper/launch.sh disease          # disease-only augmentation only
#   SCCI_UNLAB_GPUS=1,2 bash final_paper/launch.sh scci_unlab    # SCCI retrained with unlabeled patches
#
#   hands  final_paper/hands_inpainting.sh  -> $FINAL/hands_inpainting
#   aug    aug_pipeline/run.sh              -> $FINAL/gvhd_augmentation
#          (arms scheduled over AUG_GPUS; JOBS_PER_GPU / MIN_FREE_GB as in aug_pipeline)
#   blend  aug_pipeline/run_blend.sh        -> $FINAL/gvhd_blend   (only when named)
#          the final comparison: none, SCCI, try10_soft_dice_rmmd_dis_grad,
#          try7_tcons_lesion_pooled_dis, each balanced and balanced_anylabel (linked from
#          $FINAL/gvhd_augmentation), plus the 3 balanced arms blended at LAMS
#          (default 0.25 0.5 0.75): 9 new arms
#   disease aug_pipeline/run_disease.sh     -> $FINAL/gvhd_augmentation (only when named)
#          2 new arms, synthetic erythema patches only: scci_disease and
#          try9_soft_dice_rmmd_disease; table in gvhd_augmentation/disease_only.md
#   scci_unlab aug_pipeline/run_scci_unlab.sh -> $FINAL/gvhd_augmentation (only when named)
#          SCCI retrained on labeled + unlabeled training patches (model, latents in
#          $FINAL/scci_unlab), then 4 new arms scci_unlab_{random,balanced,balanced_anylabel,
#          disease}; table in gvhd_augmentation/scci_unlab.md
# Logs and PIDs: $FINAL/logs/<job>.{log,pid}. A job whose PID is still running is not
# started twice. Stop one: kill -- -$(cat $FINAL/logs/<job>.pid)   (its whole process group)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
FINAL=${FINAL:-/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper}
W=/XXXX-31/XXXX-11/XXXX-1/workspace-2
AUG_RUNS=(
  "$W/try10/soft_dice_rmmd_dis_grad"
  "$W/try10/soft_dice_rmmd"
  "try7=$W/gvhd_experiments/tcons_lesion_pooled_dis"
)
[ $# -gt 0 ] || set -- hands aug
mkdir -p "$FINAL/logs" || exit 1

start () {          # start NAME command...  (own session, so it outlives this shell)
  local NAME=$1; shift
  local PIDF=$FINAL/logs/$NAME.pid LOG=$FINAL/logs/$NAME.log
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
    echo "$NAME already running (pid $(cat "$PIDF")); log $LOG"; return
  fi
  echo "===== [$(date '+%F %T')] start $NAME: $*" >> "$LOG"
  setsid nohup "$@" >> "$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDF"
  echo "$NAME started (pid $!); log $LOG"
}

for J in "$@"; do
  case "$J" in
    hands)
      [ -n "${HANDS_GPU:-}" ] || { echo "set HANDS_GPU"; exit 1; }
      start hands_inpainting env CUDA_VISIBLE_DEVICES="$HANDS_GPU" FINAL="$FINAL" \
        bash "$HERE/hands_inpainting.sh" ;;
    aug)
      [ -n "${AUG_GPUS:-}" ] || { echo "set AUG_GPUS"; exit 1; }
      start gvhd_augmentation env CUDA_VISIBLE_DEVICES="$AUG_GPUS" \
        bash "$REPO/aug_pipeline/run.sh" "$FINAL/gvhd_augmentation" "${AUG_RUNS[@]}" ;;
    blend)
      [ -n "${BLEND_GPUS:-}" ] || { echo "set BLEND_GPUS"; exit 1; }
      F=(scci try10_soft_dice_rmmd_dis_grad try7_tcons_lesion_pooled_dis)
      start gvhd_blend env CUDA_VISIBLE_DEVICES="$BLEND_GPUS" \
        LINK="${F[*]/%/_balanced_anylabel}" \
        bash "$REPO/aug_pipeline/run_blend.sh" "$FINAL/gvhd_blend" "$FINAL/gvhd_augmentation" \
        "${F[@]/%/_balanced}" ;;
    disease)
      [ -n "${DISEASE_GPUS:-}" ] || { echo "set DISEASE_GPUS"; exit 1; }
      start gvhd_disease env CUDA_VISIBLE_DEVICES="$DISEASE_GPUS" \
        bash "$REPO/aug_pipeline/run_disease.sh" "$FINAL/gvhd_augmentation" \
        "$W/gvhd_experiments_ablation/try9_soft_dice_rmmd" ;;
    scci_unlab)
      [ -n "${SCCI_UNLAB_GPUS:-}" ] || { echo "set SCCI_UNLAB_GPUS"; exit 1; }
      start gvhd_scci_unlab env CUDA_VISIBLE_DEVICES="$SCCI_UNLAB_GPUS" \
        bash "$REPO/aug_pipeline/run_scci_unlab.sh" "$FINAL/gvhd_augmentation" "$FINAL/scci_unlab" ;;
    *) echo "unknown job $J (hands | aug | blend | disease | scci_unlab)"; exit 1 ;;
  esac
done
echo "outputs: $FINAL/hands_inpainting/comparison_best_auroc/summary.txt, $FINAL/gvhd_augmentation/{breakdown,stats}.md"
