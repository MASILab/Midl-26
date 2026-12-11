#!/usr/bin/env bash
# Hands pseudo-healthy comparison for the paper: the try10 hands run vs the earlier
# models and the inpainting baselines, on the no-overlap hands test set.
#
#   CUDA_VISIBLE_DEVICES=0 bash final_paper/hands_inpainting.sh
#   (or in the background with final_paper/launch.sh hands)
#
# Every model row uses its best_auroc.pt (the checkpoint used everywhere else in the
# paper), inferred here on the no-overlap test split with vae_inference.py, and scored
# with compare_runs.py (same flags and seed as the earlier hands comparisons). The
# earlier saved hands outputs came from best_pig.pt, so none are reused: every model row
# is re-inferred into this folder, and every row (baselines included) is scored here
# with the current compare_runs.py, so all rows share one checkpoint rule and one code
# version. Re-running resumes (inference skips done patches; compare_runs reuses this
# folder's own _cache). Output folders carry "best_auroc" so they can never be confused
# with an earlier best_pig run.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
source XXXX-27/XXXX-1/XXXX-30/bin/activate

FINAL=${FINAL:-/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper}
OUT=$FINAL/hands_inpainting
HANDS_RUN=${HANDS_RUN:-/XXXX-31/XXXX-11/XXXX-1/workspace-2/experiments/try10/hands_soft_dice_rmmd_dcon}
HANDS_NAME=${HANDS_NAME:-try10_$(basename "$HANDS_RUN" | sed 's/^hands_//')}
GVHD_REF=${GVHD_REF:-/XXXX-31/XXXX-11/XXXX-1/workspace-2/try10/soft_dice_rmmd_dis_grad}   # config check only
IT=/XXXX-31/XXXX-11/XXXX-1/workspace-2/inpaint_test_info
GX=$IT/experiments
FD=$IT/dataset/hands_fake_disease_nooverlap
E=/XXXX-31/XXXX-11/XXXX-1/workspace-2/experiments
CK=best_auroc.pt
# NAME | training run dir | model code the run was trained with
MODELS=(
  "$HANDS_NAME|$HANDS_RUN|$REPO/try10/model.py"
  "try7|$E/hands_pigrec_try7|/XXXX-31/XXXX-11/XXXX-1/workspace/code/try7/model.py"
  "try7_base|$E/hands_pigrec_try7_baseline|/XXXX-31/XXXX-11/XXXX-1/workspace/code/try7/model.py"
  "try9_nodrop_notcons|$E/hands_pigrec_try9_nodrop_notcons|$REPO/try9/model.py"
  "try9_nodrop|$E/hands_pigrec_try9_nodrop|$REPO/try9/model.py"
)
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "set CUDA_VISIBLE_DEVICES"; exit 1; }
mkdir -p "$OUT"
echo "[$(date '+%F %T')] hands comparison on GPU $CUDA_VISIBLE_DEVICES -> $OUT"

# --- 0. inputs; which settings the hands run was trained with ------------------------------
ls "$FD/XXXX-34"
for D in lama_patch_nooverlap lama_whole_hand_patches cgddi_whole_hand_patches; do
  [ -d "$GX/$D" ] || { echo "missing baseline inference: $GX/$D"; exit 1; }
done
python - "$HANDS_RUN/$CK" "$GVHD_REF/best_auroc.pt" <<'EOF' | tee "$OUT/hands_run_config_vs_gvhd.txt" \
  || echo "[warn] config check failed (see above); continuing"
import sys, torch
h, g = (torch.load(p, map_location='cpu', weights_only=False) for p in sys.argv[1:3])
a, b = (c['args'] if isinstance(c['args'], dict) else vars(c['args']) for c in (h, g))
print(f'hands checkpoint: {sys.argv[1]} (epoch {h.get("epoch")})')
print(f'args that differ from the GVHD run {sys.argv[2]}:')
for k in sorted(set(a) | set(b)):
    if a.get(k) != b.get(k):
        print(f'  {k:24s} hands={a.get(k)!r:40s} gvhd={b.get(k)!r}')
EOF

# --- 1. inference of every model row on the no-overlap hands test set ----------------------
# Check the "[name] epoch N" line each prints: a small N means an early checkpoint.
# One model's problem never stops the others. Per row (written to row_modes.txt):
#   full    all test patches have images + latents -> full comparison
#   images  all images, some latents missing -> scored from base_output images only,
#           like the inpainting baselines (latent-based columns NaN)
#   skip    no best_auroc.pt / model code, inference failed, or images missing -> left
#           out of the table (never replaced by another checkpoint); reported at the end
cd "$REPO/inference"
ROWS=(); SKIPPED=()
: > "$OUT/row_modes.txt"
note () { echo "$1: $2" | tee -a "$OUT/row_modes.txt"; }
for M in "${MODELS[@]}"; do
  IFS='|' read -r N RUN MPY <<< "$M"
  INF=$OUT/${N}_best_auroc_nooverlap
  if [ ! -f "$RUN/$CK" ] || [ ! -f "$MPY" ]; then
    note "$N" "skip (missing $RUN/$CK or $MPY)"; SKIPPED+=("$N"); continue
  fi
  if ! python -u vae_inference.py --ckpt "$RUN/$CK" --model_script "$MPY" \
      --data-root "$FD" --out "$INF" \
      --splits test --batch-size 200 --workers 8 --device auto --seed 42 --resume; then
    echo "[warn] $N: vae_inference.py failed; checking what it wrote"
  fi
  MODE=$(python "$HERE/row_mode.py" "$INF" "$FD" test)
  case "$MODE" in
    full)   ROWS+=(--run "$N=$INF"); note "$N" "full ($INF)" ;;
    images) ROWS+=(--run "$N=$INF:base_output"); note "$N" "images only, some latents missing ($INF)" ;;
    *)      note "$N" "$MODE ($INF)"; SKIPPED+=("$N") ;;
  esac
done
[ ${#ROWS[@]} -gt 0 ] || { echo "no model row can be scored; see $OUT/row_modes.txt"; exit 1; }

# --- 2. comparison: model rows + inpainting baselines --------------------------------------
cd "$REPO/inference/analysis"
python -u compare_runs.py \
  "${ROWS[@]}" \
  --run lama_patch_zero=$GX/lama_patch_nooverlap:zero_output \
  --run lama_patch_guided=$GX/lama_patch_nooverlap:guided_output \
  --run lama_whole=$GX/lama_whole_hand_patches:pseudo_healthy_output \
  --run cgddi_whole=$GX/cgddi_whole_hand_patches:pseudo_healthy_output \
  --out "$OUT/comparison_best_auroc" \
  --path_map /workspace-global=$IT \
  --splits test --batch_size 256 --workers 16 \
  --swap_pairs 512 --device cuda --seed 42 --resume
cp "$OUT/row_modes.txt" "$OUT/comparison_best_auroc/row_modes.txt"
cat "$OUT/comparison_best_auroc/summary.txt"
echo; echo "row modes:"; cat "$OUT/row_modes.txt"
if [ ${#SKIPPED[@]} -gt 0 ]; then
  echo "[!!] NOT in the table: ${SKIPPED[*]} (reasons in $OUT/row_modes.txt)"
fi
echo "[$(date '+%F %T')] done: $OUT/comparison_best_auroc/summary.txt"
