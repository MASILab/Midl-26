#!/usr/bin/env bash
# All experiments in README.md, arms run in parallel on the GPUs you give it.
#
#   CUDA_VISIBLE_DEVICES=1 bash run.sh OUT MODEL_RUN [MODEL_RUN ...]
#   CUDA_VISIBLE_DEVICES=0,2 JOBS_PER_GPU=3 bash run.sh OUT RUN_A try7=RUN_B
#
#     OUT        output root
#     MODEL_RUN  trained run dir containing best_auroc.pt, as PATH or tryN=PATH.
#                Its model code is <repo>/tryN/model.py: N from "tryN=" if given,
#                else from the last "tryN" in PATH (error if neither). Arms are named
#                tryN_<run dir name>.
#
# Scheduling: every arm is one job pinned to one GPU from CUDA_VISIBLE_DEVICES
# (nvidia-smi numbering; CUDA_DEVICE_ORDER=PCI_BUS_ID is set so they agree).
# A new arm starts on a GPU only if that GPU runs fewer than JOBS_PER_GPU of our
# arms AND has at least MIN_FREE_GB free; after each launch the scheduler waits
# LAUNCH_GAP seconds so the new job's memory shows up before the next check.
# Plans are made first, once per strategy, so parallel arms never write the same file.
# Per-arm logs: OUT/logs/<arm>.log. Re-running skips finished steps and arms.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
OUT=$1; shift

ROOT=${ROOT:-/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease}
METADATA=${METADATA:-$ROOT/XXXX-34}
FRAC=${FRAC:-0.2}
NN_EPOCHS=${NN_EPOCHS:-100}
SOURCE_LIST=${SOURCE_LIST:-/XXXX-31/XXXX-11/XXXX-5/scci/gvhd_aug20_rel.csv}   # earlier 20% source list (random)
SCCI_LATENTS=${SCCI_LATENTS:-/XXXX-31/XXXX-11/XXXX-5/comparison_midl/scci_gvhd/experiment/gvhd_latents/latents}
GEN_PY=${GEN_PY:-XXXX-27/XXXX-1/XXXX-30/bin/python}            # generation (torch + model code)
NNENV=${NNENV:-XXXX-27/XXXX-5/conda/envs/nnunet/bin}                 # nnU-Net, ResNet, Dice (read-only)
PY=$NNENV/python
export TORCH_HOME=${TORCH_HOME:-XXXX-27/XXXX-5/.cache/torch}         # cached pretrained weights (read-only)
export CUDA_DEVICE_ORDER=PCI_BUS_ID
JOBS_PER_GPU=${JOBS_PER_GPU:-2}
MIN_FREE_GB=${MIN_FREE_GB:-12}
LAUNCH_GAP=${LAUNCH_GAP:-120}
POLL=${POLL:-30}
STRATEGIES="random balanced balanced_anylabel"

[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "set CUDA_VISIBLE_DEVICES, e.g. CUDA_VISIBLE_DEVICES=1 bash run.sh ..."; exit 1; }
IFS=',' read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
# model runs -> parallel arrays M_RUN (abs path), M_CODE (tryN), M_NAME (arm prefix)
M_RUN=(); M_CODE=(); M_NAME=()
for SPEC in "$@"; do
  case "$SPEC" in
    try[0-9]*=*) CODE=${SPEC%%=*}; RUN=${SPEC#*=} ;;
    *)           RUN=$SPEC; CODE=$(echo "$RUN" | grep -o 'try[0-9][0-9]*' | tail -1) ;;
  esac
  [ -n "$CODE" ] || { echo "$SPEC: path has no tryN; write it as tryN=$SPEC"; exit 1; }
  [ -f "$REPO/$CODE/model.py" ] || { echo "$SPEC: no $REPO/$CODE/model.py"; exit 1; }
  [ -f "${RUN%/}/best_auroc.pt" ] || { echo "no best_auroc.pt in $RUN"; exit 1; }
  RUN=$(cd "$RUN" && pwd)
  B=$(basename "$RUN"); case "$B" in "$CODE"_*) NAME=$B ;; *) NAME=${CODE}_$B ;; esac
  for N in ${M_NAME[@]+"${M_NAME[@]}"}; do
    [ "$N" = "$NAME" ] && { echo "two model runs would both be named $NAME"; exit 1; }
  done
  M_RUN+=("$RUN"); M_CODE+=("$CODE"); M_NAME+=("$NAME")
done
mkdir -p "$OUT/logs" || exit 1

# Everything shared by all arms is fixed per OUT: adding a model later reuses the
# finished arms only if these are unchanged (else use a new OUT).
SETTINGS=$(printf '%s\n' "FRAC=$FRAC" "NN_EPOCHS=$NN_EPOCHS" "ROOT=$ROOT" "METADATA=$METADATA" \
  "SOURCE_LIST=$SOURCE_LIST" "SCCI_LATENTS=$SCCI_LATENTS")
if [ -f "$OUT/settings.txt" ]; then
  [ "$(cat "$OUT/settings.txt")" = "$SETTINGS" ] || {
    echo "settings differ from the ones $OUT was made with (use a new OUT, or the old settings):"
    diff <(cat "$OUT/settings.txt") <(echo "$SETTINGS"); exit 1; }
else
  echo "$SETTINGS" > "$OUT/settings.txt"
fi

source "$HERE/lib.sh"          # arm() and schedule(): shared with run_blend.sh

# ------------------------------------------------------------------ 1. plans (CPU, once)
for S in $STRATEGIES dup_balanced; do
  if [ ! -f "$OUT/plans/$S/plan.csv" ]; then
    EXTRA=(--latent_names "$SCCI_LATENTS/fnames.txt")
    [ "$S" = random ] && EXTRA+=(--source_list "$SOURCE_LIST")
    "$PY" "$HERE/plan.py" --metadata "$METADATA" --strategy "$S" --frac "$FRAC" \
      --out_dir "$OUT/plans/$S" "${EXTRA[@]}" || exit 1
  fi
done

# ------------------------------------------------------------------ 2. arm list
# ARM|KIND ARGS (see arm() in lib.sh)|identity. The identity (generator + checkpoint
# checksum) is stored in OUT/<arm>/generator.txt; an arm with results is skipped only
# if it was made by the same generator, so adding a model never reuses or overwrites
# another model's arm (e.g. two runs with the same <parent>_<name>, or a retrained run).
JOBS=("none|none|none" "dup_balanced|generate dup_balanced|duplicates")
for S in $STRATEGIES; do JOBS+=("scci_$S|generate $S --scci|scci"); done
for i in ${M_RUN[@]+"${!M_RUN[@]}"}; do
  RUN=${M_RUN[$i]}; MPY=$REPO/${M_CODE[$i]}/model.py
  SUM=$(cksum < "$RUN/best_auroc.pt" | cut -d' ' -f1,2)
  for S in $STRATEGIES; do
    JOBS+=("${M_NAME[$i]}_$S|generate $S --model_dir $RUN --model_py $MPY|${M_CODE[$i]} $RUN/best_auroc.pt cksum $SUM")
  done
done

# ------------------------------------------------------------------ 3. schedule
schedule

# ------------------------------------------------------------------ 4. breakdown + stats
"$PY" "$HERE/breakdown.py" --out "$OUT" --metadata "$METADATA" --root "$ROOT"
"$PY" "$HERE/stats.py" --out "$OUT" --metadata "$METADATA" --root "$ROOT"     # paired tests + sensitivity
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "FAILED arms: ${FAILED[*]} (see $OUT/logs/<arm>.log; re-run to resume)"; exit 1
fi
echo ALL DONE
