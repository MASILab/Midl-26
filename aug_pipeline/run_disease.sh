#!/usr/bin/env bash
# Disease-only augmentation: a separate experiment written into the main study's output.
# The budget is the same as every run.sh arm (FRAC of the training set, 848), but every
# synthetic patch is erythema. The tone split follows plan.py `disease`: erythema patches
# move toward the training set's tone shares (605 dark, 243 light). Two arms, trained
# with run.sh's recipe (lib.sh), with ResNet + nnU-Net:
#   scci_disease      SCCI pigmentation swaps among erythema patches (plan disease_pig)
#   <model>_disease   the model, one third each (plan disease): pigmentation swap, texture
#                     swap, and disease transplant onto healthy skin
#
#   CUDA_VISIBLE_DEVICES=1,2 bash run_disease.sh OUT MODEL_RUN
#
#     OUT        run.sh output root. Settings come from OUT/settings.txt; arms go to
#                OUT/<arm>, logs to OUT/logs/<arm>.log, plans to OUT/plans/disease{,_pig}.
#     MODEL_RUN  trained run dir with best_auroc.pt, PATH or tryN=PATH (as in run.sh)
# Only these two arms are scheduled, so arms run.sh may still be training are never touched.
# At the end: breakdown.py on OUT, then OUT/disease_only.md (95% CIs per arm, arm_ci.py).
# Paired tests (disease vs balanced, try9 vs SCCI): stats.py, as run.sh's last step does.
# Re-running skips finished steps and arms.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
[ $# -eq 2 ] || { sed -n '2,20p' "$0"; exit 1; }
OUT=$1 SPEC=$2
GEN_PY=${GEN_PY:-XXXX-27/XXXX-1/XXXX-30/bin/python}            # generation (torch + model code)
NNENV=${NNENV:-XXXX-27/XXXX-5/conda/envs/nnunet/bin}                 # nnU-Net, ResNet, Dice (read-only)
PY=$NNENV/python
export TORCH_HOME=${TORCH_HOME:-XXXX-27/XXXX-5/.cache/torch}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
MIN_FREE_GB=${MIN_FREE_GB:-12}
LAUNCH_GAP=${LAUNCH_GAP:-0}                # all arms start at once (JOBS_PER_GPU set below)
POLL=${POLL:-30}

[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "set CUDA_VISIBLE_DEVICES, e.g. CUDA_VISIBLE_DEVICES=1,2 bash run_disease.sh ..."; exit 1; }
IFS=',' read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
[ -f "$OUT/settings.txt" ] || { echo "$OUT/settings.txt missing: OUT must be a run.sh output"; exit 1; }
OUT=$(cd "$OUT" && pwd)
ROOT= METADATA= NN_EPOCHS= SCCI_LATENTS= FRAC=
while IFS='=' read -r K V; do
  case "$K" in ROOT) ROOT=$V ;; METADATA) METADATA=$V ;; NN_EPOCHS) NN_EPOCHS=$V ;;
               SCCI_LATENTS) SCCI_LATENTS=$V ;; FRAC) FRAC=$V ;; esac
done < "$OUT/settings.txt"
[ -n "$ROOT" ] && [ -n "$METADATA" ] && [ -n "$NN_EPOCHS" ] && [ -n "$SCCI_LATENTS" ] && [ -n "$FRAC" ] \
  || { echo "$OUT/settings.txt lacks ROOT/METADATA/NN_EPOCHS/SCCI_LATENTS/FRAC"; exit 1; }

# model run -> RUN, CODE (tryN), NAME (arm prefix), as in run.sh
case "$SPEC" in
  try[0-9]*=*) CODE=${SPEC%%=*}; RUN=${SPEC#*=} ;;
  *)           RUN=$SPEC; CODE=$(echo "$RUN" | grep -o 'try[0-9][0-9]*' | tail -1) ;;
esac
[ -n "$CODE" ] || { echo "$SPEC: path has no tryN; write it as tryN=$SPEC"; exit 1; }
[ -f "$REPO/$CODE/model.py" ] || { echo "$SPEC: no $REPO/$CODE/model.py"; exit 1; }
[ -f "${RUN%/}/best_auroc.pt" ] || { echo "no best_auroc.pt in $RUN"; exit 1; }
RUN=$(cd "$RUN" && pwd)
B=$(basename "$RUN"); case "$B" in "$CODE"_*) NAME=$B ;; *) NAME=${CODE}_$B ;; esac
mkdir -p "$OUT/logs" || exit 1
source "$HERE/lib.sh"          # arm() and schedule(): the same as run.sh

# ------------------------------------------------------------------ 1. plans (CPU, once)
for S in disease_pig disease; do
  if [ ! -f "$OUT/plans/$S/plan.csv" ]; then
    "$PY" "$HERE/plan.py" --metadata "$METADATA" --strategy "$S" --frac "$FRAC" \
      --out_dir "$OUT/plans/$S" --latent_names "$SCCI_LATENTS/fnames.txt" || exit 1
  fi
done

# ------------------------------------------------------------------ 2. arms + schedule
SUM=$(cksum < "$RUN/best_auroc.pt" | cut -d' ' -f1,2)
JOBS=("scci_disease|generate disease_pig --scci|scci"
      "${NAME}_disease|generate disease --model_dir $RUN --model_py $REPO/$CODE/model.py|$CODE $RUN/best_auroc.pt cksum $SUM")
# spread the arms over the GPUs, all at once: 2 GPUs -> one arm each; 1 GPU -> both on it
JOBS_PER_GPU=${JOBS_PER_GPU:-$(( (${#JOBS[@]} + ${#GPUS[@]} - 1) / ${#GPUS[@]} ))}
schedule

# ------------------------------------------------------------------ 3. tables
"$PY" "$HERE/breakdown.py" --out "$OUT" --metadata "$METADATA" --root "$ROOT"
"$PY" "$REPO/final_paper/arm_ci.py" "$OUT" --metadata "$METADATA" --md "$OUT/disease_only.md" --rows \
  "none=No aug." "scci_balanced=SCCI, balanced" "scci_balanced_anylabel=SCCI, balanced any-label" \
  "scci_disease=SCCI, disease only" "${NAME}_balanced=$NAME, balanced" \
  "${NAME}_balanced_anylabel=$NAME, balanced any-label" "${NAME}_disease=$NAME, disease only"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "FAILED arms: ${FAILED[*]} (see $OUT/logs/<arm>.log; re-run to resume)"; exit 1
fi
echo ALL DONE
