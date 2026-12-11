#!/usr/bin/env bash
# Quality-controlled, distribution-guided augmentation with one model (try9_soft_dice_rmmd).
# See qc_aug/README.md for the design.
#
#   CUDA_VISIBLE_DEVICES=0 bash qc_aug/run.sh MAIN_OUT OUT MODEL_RUN
#
#     MAIN_OUT   the main study's run.sh output (settings.txt; baselines none,
#                scci_balanced_anylabel, try9_soft_dice_rmmd_balanced_anylabel are read from it)
#     OUT        this experiment's output dir (new)
#     MODEL_RUN  trained run dir with best_auroc.pt, PATH or tryN=PATH (as in run.sh)
# Steps (each skipped when its output exists; re-running resumes):
#   1 reference.py   no-swap reconstructions of the training patches -> QC thresholds, bins
#   2 candidates.py  round 1: 5 x the cell's additions per eligible (cell, swap type);
#     qc_select.py   QC + the five configurations; if a configuration lacks accepted
#                    candidates, another round for the short (cell, type), up to MAX_ROUNDS
#                    (default 3); after that the configuration is logged as failed
#   3 ResNet18       build_data.py + train_resnet.py, lib.sh's recipe (seed 42), every
#                    complete configuration at once (spread over the GPUs)
#   4 evaluate.py    validation selection (mean of val AUROC I-III and IV-VI) -> selected.json
#   5 nnU-Net        lib.sh arm (kind "list") for the selected configuration and qc_balanced_pt
#   6 evaluate.py    final tables with Dice -> OUT/results.md
set -u
QC_DIR=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$QC_DIR")
HERE=$REPO/aug_pipeline                          # lib.sh runs aug_pipeline's scripts from HERE
[ $# -eq 3 ] || { sed -n '2,24p' "$0"; exit 1; }
MAIN_OUT=$1 OUT=$2 SPEC=$3
GEN_PY=${GEN_PY:-XXXX-27/XXXX-1/XXXX-30/bin/python}            # torch + model code
NNENV=${NNENV:-XXXX-27/XXXX-5/conda/envs/nnunet/bin}                 # nnU-Net, ResNet (read-only)
PY=$NNENV/python
export TORCH_HOME=${TORCH_HOME:-XXXX-27/XXXX-5/.cache/torch}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
MAX_ROUNDS=${MAX_ROUNDS:-3}
MIN_FREE_GB=${MIN_FREE_GB:-12}
LAUNCH_GAP=${LAUNCH_GAP:-0}
POLL=${POLL:-30}

[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "set CUDA_VISIBLE_DEVICES"; exit 1; }
IFS=',' read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
[ -f "$MAIN_OUT/settings.txt" ] || { echo "$MAIN_OUT/settings.txt missing"; exit 1; }
MAIN_OUT=$(cd "$MAIN_OUT" && pwd)
ROOT= METADATA= NN_EPOCHS= SCCI_LATENTS= FRAC=
while IFS='=' read -r K V; do
  case "$K" in ROOT) ROOT=$V ;; METADATA) METADATA=$V ;; NN_EPOCHS) NN_EPOCHS=$V ;;
               SCCI_LATENTS) SCCI_LATENTS=$V ;; FRAC) FRAC=$V ;; esac
done < "$MAIN_OUT/settings.txt"
[ -n "$ROOT" ] && [ -n "$METADATA" ] && [ -n "$NN_EPOCHS" ] && [ -n "$SCCI_LATENTS" ] && [ -n "$FRAC" ] \
  || { echo "$MAIN_OUT/settings.txt lacks ROOT/METADATA/NN_EPOCHS/SCCI_LATENTS/FRAC"; exit 1; }
case "$SPEC" in
  try[0-9]*=*) CODE=${SPEC%%=*}; RUN=${SPEC#*=} ;;
  *)           RUN=$SPEC; CODE=$(echo "$RUN" | grep -o 'try[0-9][0-9]*' | tail -1) ;;
esac
[ -n "$CODE" ] && [ -f "$REPO/$CODE/model.py" ] && [ -f "${RUN%/}/best_auroc.pt" ] \
  || { echo "$SPEC: need tryN in the path (or tryN=PATH), $REPO/tryN/model.py and best_auroc.pt"; exit 1; }
RUN=$(cd "$RUN" && pwd)
SUM=$(cksum < "$RUN/best_auroc.pt" | cut -d' ' -f1,2)
mkdir -p "$OUT/logs" || exit 1
OUT=$(cd "$OUT" && pwd)
ID="qc_aug $CODE $RUN/best_auroc.pt cksum $SUM"
SET="MAIN_OUT=$MAIN_OUT
MODEL=$ID
ROOT=$ROOT
METADATA=$METADATA
FRAC=$FRAC
NN_EPOCHS=$NN_EPOCHS
LATENT_NAMES=$SCCI_LATENTS/fnames.txt"
if [ -f "$OUT/settings.txt" ]; then
  [ "$(cat "$OUT/settings.txt")" = "$SET" ] || { echo "$OUT/settings.txt differs from this call:"; diff "$OUT/settings.txt" <(echo "$SET"); exit 1; }
else
  echo "$SET" > "$OUT/settings.txt"
fi
log () { echo "[$(date '+%F %T')] $*"; }
COMMON=(--out "$OUT" --metadata "$METADATA" --frac "$FRAC")
MODEL=(--root "$ROOT" --model_dir "$RUN" --model_py "$REPO/$CODE/model.py")

# ------------------------------------------------------------------ 1. reference
if [ ! -f "$OUT/reference.csv" ]; then
  log "reference (no-swap reconstructions of the training patches)"
  ( cd "$QC_DIR" && "$GEN_PY" reference.py "${COMMON[@]}" "${MODEL[@]}" ) > "$OUT/logs/reference.log" 2>&1 \
    || { echo "reference failed: $OUT/logs/reference.log"; exit 1; }
fi

# ------------------------------------------------------------------ 2. candidates + QC + configurations
R=1
while :; do
  if [ ! -f "$OUT/candidates/round_$R/candidates.csv" ]; then
    NEED=(); [ "$R" -gt 1 ] && NEED=(--need "$OUT/need.json")
    log "candidates round $R"
    ( cd "$QC_DIR" && "$GEN_PY" candidates.py "${COMMON[@]}" "${MODEL[@]}" --round "$R" \
        --latent_names "$SCCI_LATENTS/fnames.txt" ${NEED[@]+"${NEED[@]}"} ) > "$OUT/logs/candidates_round_$R.log" 2>&1 \
      || { echo "candidates failed: $OUT/logs/candidates_round_$R.log"; exit 1; }
  fi
  FINAL=(); [ "$R" -ge "$MAX_ROUNDS" ] && FINAL=(--final)
  log "QC + configurations (after round $R)"
  "$PY" "$QC_DIR/qc_select.py" "${COMMON[@]}" ${FINAL[@]+"${FINAL[@]}"} > "$OUT/logs/select.log" 2>&1
  RC=$?
  [ $RC -eq 0 ] && break
  [ $RC -eq 3 ] || { echo "select failed: $OUT/logs/select.log"; exit 1; }
  R=$((R + 1))
done
CONFIGS=$("$PY" -c "import json; print(' '.join(json.load(open('$OUT/configs.json'))['complete']))")
"$PY" -c "import json; c = json.load(open('$OUT/configs.json')); [print('FAILED (insufficient accepted candidates, see qc_report.md):', k) for k in c['failed']]; [print('NOT REWRITTEN (an existing aug_list differs):', k) for k in c['existing_list_differs']]"
log "complete configurations: $CONFIGS"

# ------------------------------------------------------------------ 3. ResNet18 (lib.sh recipe, seed 42)
i=0; PIDS=()
for C in $CONFIGS; do
  A=$OUT/$C RAW=$OUT/$C/nnUNet/raw/Dataset600_GVHD
  if [ -f "$A/generator.txt" ] && [ "$(cat "$A/generator.txt")" != "$ID" ]; then
    echo "ERROR $C: made by '$(cat "$A/generator.txt")'"; continue
  fi
  echo "$ID" > "$A/generator.txt"
  [ -f "$A/resnet/metrics.json" ] && continue
  G=${GPUS[$((i % ${#GPUS[@]}))]}; i=$((i + 1))
  log "resnet $C on GPU $G -> $OUT/logs/$C.log"
  ( export CUDA_VISIBLE_DEVICES=$G
    if [ ! -f "$RAW/dataset.json" ]; then
      "$PY" "$HERE/build_data.py" --metadata "$METADATA" --root "$ROOT" --aug_list "$A/aug/aug_list.csv" \
        --resnet_dir "$A/resnet_data" --nnunet_dir "$RAW" || exit 1
    fi
    "$PY" "$HERE/train_resnet.py" --data_root "$A/resnet_data" --out "$A/resnet" \
      --size 256 --epochs 20 --batch_size 32 --lr 1e-4 --workers 4 --seed 42 ) > "$OUT/logs/$C.log" 2>&1 &
  PIDS+=($!)
done
for p in ${PIDS[@]+"${PIDS[@]}"}; do wait "$p"; done
for C in $CONFIGS; do [ -f "$OUT/$C/resnet/metrics.json" ] || echo "ResNet FAILED: $C (see $OUT/logs/$C.log)"; done

# ------------------------------------------------------------------ 4. validation selection
"$PY" "$QC_DIR/evaluate.py" --out "$OUT" --main_out "$MAIN_OUT" --metadata "$METADATA" > "$OUT/logs/evaluate.log" 2>&1 \
  || { echo "evaluate failed: $OUT/logs/evaluate.log"; exit 1; }
BEST=$("$PY" -c "import json; print(json.load(open('$OUT/selected.json'))['best'] or '')")
log "selected on validation: ${BEST:-none}"

# ------------------------------------------------------------------ 5. nnU-Net (selected + balanced PT)
source "$HERE/lib.sh"
JOBS=()
for C in $BEST qc_balanced_pt; do
  case " $CONFIGS " in *" $C "*) ;; *) echo "skip nnU-Net for $C: configuration not complete"; continue ;; esac
  case " ${JOBS[*]-} " in *"$C|"*) continue ;; esac
  JOBS+=("$C|list|$ID")
done
JOBS_PER_GPU=${JOBS_PER_GPU:-$(( (${#JOBS[@]} + ${#GPUS[@]} - 1) / ${#GPUS[@]} ))}
[ ${#JOBS[@]} -gt 0 ] && schedule

# ------------------------------------------------------------------ 6. final tables
"$PY" "$QC_DIR/evaluate.py" --out "$OUT" --main_out "$MAIN_OUT" --metadata "$METADATA" > "$OUT/logs/evaluate.log" 2>&1 \
  || { echo "evaluate failed: $OUT/logs/evaluate.log"; exit 1; }
log "results: $OUT/results.md, QC: $OUT/qc_report.md, configurations: $OUT/configs_summary.csv"
[ ${#FAILED[@]} -eq 0 ] || { echo "FAILED nnU-Net arms: ${FAILED[*]}"; exit 1; }
echo ALL DONE
