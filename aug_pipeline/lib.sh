# Shared by run.sh and run_blend.sh (sourced, not run). The training recipe of every
# arm of both studies lives only here, so the two studies train identically.
# Needs: OUT ROOT METADATA NN_EPOCHS GEN_PY NNENV PY HERE SCCI_LATENTS, and for
# schedule: GPUS JOBS_PER_GPU MIN_FREE_GB LAUNCH_GAP POLL JOBS.

# ------------------------------------------------------------------ one arm
# arm NAME KIND [args]: make the arm's synthetic patches, then train and evaluate.
# Runs on whatever single GPU CUDA_VISIBLE_DEVICES holds. Finished steps are skipped.
#   none                               no synthetic patches
#   generate STRATEGY [generate args]  generate.py on OUT/plans/STRATEGY
#                                      (--scci | --model_dir RUN --model_py PY | nothing = duplicates)
#   blend FULL_AUG_LIST LAMBDA         blend.py: source + LAMBDA * (full swap - source)
#   list                               OUT/NAME/aug/aug_list.csv already exists (qc_aug)
arm () {
  local ARM=$1 KIND=$2; shift 2
  local A=$OUT/$ARM D=Dataset600_GVHD
  local TR=nnUNetTrainer_${NN_EPOCHS}epochs AUG=()
  export nnUNet_raw=$A/nnUNet/raw nnUNet_preprocessed=$A/nnUNet/preprocessed nnUNet_results=$A/nnUNet/results
  local RAW=$nnUNet_raw/$D
  step () { echo; echo "=========== [$(date '+%F %T')] $ARM (GPU $CUDA_VISIBLE_DEVICES): $* ==========="; }
  mkdir -p "$A" "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results" || return 1

  case "$KIND" in
    none) ;;
    generate)
      local S=$1; shift
      if [ ! -f "$A/aug/aug_list.csv" ]; then
        step "generate"
        "$GEN_PY" "$HERE/generate.py" --plan_dir "$OUT/plans/$S" --root "$ROOT" --out_dir "$A/aug" \
          --scci_latents "$SCCI_LATENTS" "$@" || return 1
      fi ;;
    list)                                          # aug list written beforehand (qc_aug/qc_select.py)
      [ -f "$A/aug/aug_list.csv" ] || { echo "$A/aug/aug_list.csv missing"; return 1; } ;;
    blend)
      if [ ! -f "$A/aug/aug_list.csv" ]; then
        step "blend (lambda $2)"
        "$GEN_PY" "$HERE/blend.py" --aug_list "$1" --lam "$2" --root "$ROOT" --out_dir "$A/aug" || return 1
      fi ;;
    *) echo "unknown arm kind '$KIND'"; return 1 ;;
  esac
  [ "$KIND" = none ] || AUG=(--aug_list "$A/aug/aug_list.csv")
  if [ ! -f "$RAW/dataset.json" ]; then
    step "build data"
    "$PY" "$HERE/build_data.py" --metadata "$METADATA" --root "$ROOT" ${AUG[@]+"${AUG[@]}"} \
      --resnet_dir "$A/resnet_data" --nnunet_dir "$RAW" || return 1
  fi
  if [ ! -f "$A/resnet/metrics.json" ]; then
    step "resnet"
    "$PY" "$HERE/train_resnet.py" --data_root "$A/resnet_data" --out "$A/resnet" \
      --size 256 --epochs 20 --batch_size 32 --lr 1e-4 --workers 4 --seed 42 || return 1
  fi
  if [ ! -f "$nnUNet_preprocessed/$D/nnUNetPlans.json" ]; then
    step "nnunet plan_and_preprocess"
    "$NNENV/nnUNetv2_plan_and_preprocess" -d 600 -c 2d --verify_dataset_integrity || return 1
  fi
  cp "$RAW/splits_final_fold0.json" "$nnUNet_preprocessed/$D/splits_final.json" || return 1
  if [ ! -f "$nnUNet_results/$D/${TR}__nnUNetPlans__2d/fold_0/checkpoint_final.pth" ]; then
    step "nnunet train ($TR)"
    local CONT=()                                  # resume an interrupted training
    [ -f "$nnUNet_results/$D/${TR}__nnUNetPlans__2d/fold_0/checkpoint_latest.pth" ] && CONT=(--c)
    "$NNENV/nnUNetv2_train" 600 2d 0 -tr "$TR" ${CONT[@]+"${CONT[@]}"} || return 1
  fi
  if [ ! -f "$A/dice.json" ]; then
    step "nnunet predict + dice"
    "$NNENV/nnUNetv2_predict" -i "$RAW/imagesTs" -o "$A/preds" \
      -d 600 -c 2d -f 0 -tr "$TR" --disable_tta || return 1
    "$PY" "$HERE/eval_dice.py" --preds "$A/preds" --raw "$RAW" --root "$ROOT" --out "$A/dice.json" || return 1
  fi
  step "done"
}

# ------------------------------------------------------------------ scheduler
# schedule: run every JOBS entry "ARM|KIND ARGS|ID" as one background job pinned to one
# GPU from GPUS. A new arm starts on a GPU only if that GPU runs fewer than JOBS_PER_GPU
# of our arms AND has at least MIN_FREE_GB free; after each launch it waits LAUNCH_GAP s
# so the new job's memory shows up before the next check. ID is stored in
# OUT/<arm>/generator.txt: an arm made by something else is never touched, and an arm
# with results is skipped. Failed arms are appended to FAILED.
PID_GPU=(); PID_ARM=(); FAILED=()      # indexed by PID (sparse arrays; works in bash 3.2+)
free_mb () { nvidia-smi --id="$1" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '; }
running_on () { local n=0 p; for p in "${!PID_GPU[@]}"; do [ "${PID_GPU[$p]}" = "$1" ] && n=$((n + 1)); done; echo $n; }
reap () {
  local p
  for p in "${!PID_GPU[@]}"; do
    if ! kill -0 "$p" 2>/dev/null; then
      wait "$p"; local rc=$?
      echo "[$(date '+%F %T')] ${PID_ARM[$p]} finished on GPU ${PID_GPU[$p]} (exit $rc)"
      [ $rc -eq 0 ] || FAILED+=("${PID_ARM[$p]}")
      unset "PID_GPU[$p]" "PID_ARM[$p]"
    fi
  done
}
schedule () {
  local J ARM WHAT ID STAMP GPU G
  echo "GPUs ${GPUS[*]}, up to $JOBS_PER_GPU arms per GPU, need ${MIN_FREE_GB} GB free to start one; ${#JOBS[@]} arms"
  for J in "${JOBS[@]}"; do
    IFS='|' read -r ARM WHAT ID <<< "$J"
    STAMP=$OUT/$ARM/generator.txt
    if [ -f "$STAMP" ] && [ "$(cat "$STAMP")" != "$ID" ]; then
      echo "ERROR $ARM: $OUT/$ARM was made by '$(cat "$STAMP")', not '$ID'; not touching it"
      FAILED+=("$ARM"); continue
    fi
    if [ -f "$OUT/$ARM/dice.json" ] && [ -f "$OUT/$ARM/resnet/metrics.json" ]; then
      echo "skip $ARM (results exist)"; continue
    fi
    mkdir -p "$OUT/$ARM" && echo "$ID" > "$STAMP"
    while :; do
      reap
      GPU=""
      for G in "${GPUS[@]}"; do
        if [ "$(running_on "$G")" -lt "$JOBS_PER_GPU" ] && [ "$(free_mb "$G")" -ge $((MIN_FREE_GB * 1024)) ]; then
          GPU=$G; break
        fi
      done
      [ -n "$GPU" ] && break
      sleep "$POLL"
    done
    echo "[$(date '+%F %T')] start $ARM on GPU $GPU -> $OUT/logs/$ARM.log"
    # shellcheck disable=SC2086   (WHAT holds separate words: KIND and its arguments)
    ( export CUDA_VISIBLE_DEVICES=$GPU; arm "$ARM" $WHAT ) > "$OUT/logs/$ARM.log" 2>&1 &
    PID_GPU[$!]=$GPU; PID_ARM[$!]=$ARM
    sleep "$LAUNCH_GAP"
  done
  while [ ${#PID_GPU[@]} -gt 0 ]; do reap; [ ${#PID_GPU[@]} -gt 0 ] && sleep "$POLL"; done
}
