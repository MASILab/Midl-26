#!/usr/bin/env bash
# Texture (and disease) swaps, for one model: arms written into the main study's
# output, next to the run.sh arms. Balanced arms: same cells and counts
# (848: dark-healthy +232, dark-erythema +206, light-healthy +410), donor restriction (SCCI
# latents), generation (generate.py --model_dir), training and evaluation (lib.sh) as the
# run.sh <model>_balanced_anylabel arm. Each synthetic patch swaps ONE factor:
#   <model>_balanced_anylabel_ptd  erythema cells thirds pig/tex/dis, healthy cells halves
#                                  pig/tex; P and T donors = tone group g, any label;
#                                  mu donors = erythema patches, any group
#   <model>_balanced_healthy_pt    every cell halves pig/tex; P and T donors = HEALTHY
#                                  patches of tone group g; no disease swaps
#   <model>_balanced_anylabel_pt   every cell halves pig/tex; P and T donors = tone group
#                                  g, any label (= _ptd's donors); no disease swaps
#   <model>_random_ptd / <model>_random_healthy_pt
#                                  the same swap mixes on random's sources (SOURCE_LIST
#                                  from settings.txt) with donors from any tone group; a
#                                  dis row replaces its listed erythema source by a
#                                  healthy patch of the same tone group (plan.py)
#   <model>_balanced_anylabel_ptd_v2 / <model>_balanced_anylabel_pt_v2   (the v2 arms)
#                                  every dark-erythema patch keeps a LIGHT-skin lesion: its
#                                  source is a light erythema patch, as in pig-only; thirds
#                                  pig / pigtex / dis (ptd_v2: dis = dark healthy source + a
#                                  light patch's mu) or halves pig / pigtex (pt_v2); pigtex =
#                                  P donor AND T donor from the dark group. Healthy cells
#                                  halves pig / tex. P and T donors: group g, any label.
#                                  No erythema patch has its own lesion retextured.
# (no SCCI arms: SCCI only swaps P)
# STRATS (env) picks the arms, default the two v2 arms + balanced_anylabel_pt;
# e.g. STRATS="random_ptd random_healthy_pt".
# Never list an arm that is still running from an earlier call: it would be started twice.
#
#   CUDA_VISIBLE_DEVICES=0 bash run_swaps.sh OUT MODEL_RUN
#
#     OUT        run.sh output root. Settings come from OUT/settings.txt; arms go to
#                OUT/<arm>, logs to OUT/logs/<arm>.log, plans to OUT/plans/<strategy>.
#     MODEL_RUN  trained run dir with best_auroc.pt, PATH or tryN=PATH (as in run.sh)
# All listed arms start at once (JOBS_PER_GPU = arms / GPUs, rounded up).
# At the end: breakdown.py and stats.py on OUT (stats.md gains the contrasts of the two
# arms vs <model>_balanced_anylabel and with each other), then OUT/swaps.md (arm_ci.py).
# Re-running skips finished steps.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
[ $# -eq 2 ] || { sed -n '2,40p' "$0"; exit 1; }
STRATS=${STRATS:-balanced_anylabel_ptd_v2 balanced_anylabel_pt_v2 balanced_anylabel_pt}
OUT=$1 SPEC=$2
GEN_PY=${GEN_PY:-XXXX-27/XXXX-1/XXXX-30/bin/python}            # generation (torch + model code)
NNENV=${NNENV:-XXXX-27/XXXX-5/conda/envs/nnunet/bin}                 # nnU-Net, ResNet, Dice (read-only)
PY=$NNENV/python
export TORCH_HOME=${TORCH_HOME:-XXXX-27/XXXX-5/.cache/torch}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
MIN_FREE_GB=${MIN_FREE_GB:-12}
LAUNCH_GAP=${LAUNCH_GAP:-0}                # all arms start at once (JOBS_PER_GPU set below)
POLL=${POLL:-30}

[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "set CUDA_VISIBLE_DEVICES, e.g. CUDA_VISIBLE_DEVICES=0 bash run_swaps.sh ..."; exit 1; }
IFS=',' read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
[ -f "$OUT/settings.txt" ] || { echo "$OUT/settings.txt missing: OUT must be a run.sh output"; exit 1; }
OUT=$(cd "$OUT" && pwd)
ROOT= METADATA= NN_EPOCHS= SCCI_LATENTS= FRAC= SOURCE_LIST=
while IFS='=' read -r K V; do
  case "$K" in ROOT) ROOT=$V ;; METADATA) METADATA=$V ;; NN_EPOCHS) NN_EPOCHS=$V ;;
               SCCI_LATENTS) SCCI_LATENTS=$V ;; FRAC) FRAC=$V ;; SOURCE_LIST) SOURCE_LIST=$V ;; esac
done < "$OUT/settings.txt"
[ -n "$ROOT" ] && [ -n "$METADATA" ] && [ -n "$NN_EPOCHS" ] && [ -n "$SCCI_LATENTS" ] && [ -n "$FRAC" ] \
  && [ -n "$SOURCE_LIST" ] || { echo "$OUT/settings.txt lacks ROOT/METADATA/NN_EPOCHS/SCCI_LATENTS/FRAC/SOURCE_LIST"; exit 1; }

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
for S in $STRATS; do
  if [ ! -f "$OUT/plans/$S/plan.csv" ]; then
    EXTRA=(--latent_names "$SCCI_LATENTS/fnames.txt")          # as run.sh
    case "$S" in random*) EXTRA+=(--source_list "$SOURCE_LIST") ;; esac
    "$PY" "$HERE/plan.py" --metadata "$METADATA" --strategy "$S" --frac "$FRAC" \
      --out_dir "$OUT/plans/$S" "${EXTRA[@]}" || exit 1
  fi
done

# ------------------------------------------------------------------ 2. arms + schedule
SUM=$(cksum < "$RUN/best_auroc.pt" | cut -d' ' -f1,2)
JOBS=()
for S in $STRATS; do
  JOBS+=("${NAME}_$S|generate $S --model_dir $RUN --model_py $REPO/$CODE/model.py|$CODE $RUN/best_auroc.pt cksum $SUM")
done
# all listed arms at once, spread over the GPUs
JOBS_PER_GPU=${JOBS_PER_GPU:-$(( (${#JOBS[@]} + ${#GPUS[@]} - 1) / ${#GPUS[@]} ))}
schedule

# ------------------------------------------------------------------ 3. tables
"$PY" "$HERE/breakdown.py" --out "$OUT" --metadata "$METADATA" --root "$ROOT"
"$PY" "$HERE/stats.py" --out "$OUT" --metadata "$METADATA" --root "$ROOT"
"$PY" "$REPO/final_paper/arm_ci.py" "$OUT" --metadata "$METADATA" --md "$OUT/swaps.md" --rows \
  "none=No aug." "scci_balanced_anylabel=SCCI, balanced any-label" \
  "${NAME}_balanced_anylabel=$NAME, balanced any-label (pig only)" \
  "${NAME}_balanced_healthy_pt=$NAME, balanced (pig / tex, healthy donors)" \
  "${NAME}_balanced_anylabel_ptd=$NAME, balanced any-label (pig / tex / dis)" \
  "${NAME}_balanced_anylabel_pt=$NAME, balanced any-label (pig / tex)" \
  "${NAME}_balanced_anylabel_pt_v2=$NAME, balanced v2 (pig / pig+tex)" \
  "${NAME}_balanced_anylabel_ptd_v2=$NAME, balanced v2 (pig / pig+tex / dis)" \
  "${NAME}_random=$NAME, random (pig only)" \
  "${NAME}_random_healthy_pt=$NAME, random (pig / tex, healthy donors)" \
  "${NAME}_random_ptd=$NAME, random (pig / tex / dis)" \
  "${NAME}_disease=$NAME, disease only"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "FAILED arms: ${FAILED[*]} (see $OUT/logs/<arm>.log; re-run to resume)"; exit 1
fi
echo ALL DONE
