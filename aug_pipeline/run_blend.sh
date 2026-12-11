#!/usr/bin/env bash
# Blend-strength study (balanced sampling only): no augmentation vs SCCI vs one model,
# with each synthetic patch blended toward its source by one global strength lambda:
#     x_lambda = x_src + lambda * (x_full - x_src)            (blend.py)
#
#   CUDA_VISIBLE_DEVICES=1,2 bash run_blend.sh OUT MAIN ARM [ARM ...]
#
#     OUT   new output root (never MAIN)
#     MAIN  output root of the main study (run.sh); read only
#     ARM   main-study arm whose full swaps get blended, e.g. scci_balanced
#           try10_soft_dice_rmmd_balanced. Its MAIN/<ARM>/aug/aug_list.csv must exist.
#
# Every lambda and every generator blend the full swaps MAIN already made, so they share
# the same sources, donors, cells and full swaps; blend.py reads only images, so SCCI and
# the model are treated identically. lambda = 1 IS the main-study arm: it and `none` are
# linked into OUT (symlinks to MAIN, read only), not retrained. Only the blended arms
# OUT/<ARM>_blend<lambda> are trained, with the training recipe of run.sh (lib.sh) and
# ROOT, METADATA, NN_EPOCHS read from MAIN/settings.txt, so they match the linked arms.
# Pick lambda on VALIDATION (status.py prints val AUROC / val Dice), then read test.
#
# LINK (optional): more main-study arms linked into OUT for the tables only (not blended),
# e.g. LINK="scci_balanced_anylabel ...", so OUT holds the whole comparison.
# Env: LAMS (default "0.25 0.5 0.75"), JOBS_PER_GPU (default: all arms at once, i.e.
# arms / GPUs rounded up, at most 8), MIN_FREE_GB (12), LAUNCH_GAP (30 s), POLL (30 s).
# Re-running skips finished arms and steps; adding a lambda to LAMS adds only its arms.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
[ $# -ge 3 ] || { sed -n '2,24p' "$0"; exit 1; }
OUT=$1 MAIN=$2; shift 2
ARMS=("$@")
LAMS=${LAMS:-0.25 0.5 0.75}
LINK=${LINK:-}
GEN_PY=${GEN_PY:-XXXX-27/XXXX-1/XXXX-30/bin/python}            # blend.py (torch)
NNENV=${NNENV:-XXXX-27/XXXX-5/conda/envs/nnunet/bin}                 # nnU-Net, ResNet, Dice (read-only)
PY=$NNENV/python
export TORCH_HOME=${TORCH_HOME:-XXXX-27/XXXX-5/.cache/torch}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
MIN_FREE_GB=${MIN_FREE_GB:-12}
LAUNCH_GAP=${LAUNCH_GAP:-30}
POLL=${POLL:-30}

[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "set CUDA_VISIBLE_DEVICES, e.g. CUDA_VISIBLE_DEVICES=1,2 bash run_blend.sh ..."; exit 1; }
IFS=',' read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
[ -f "$MAIN/settings.txt" ] || { echo "$MAIN/settings.txt missing: MAIN must be a run.sh output"; exit 1; }
MAIN=$(cd "$MAIN" && pwd)
mkdir -p "$OUT/logs" || exit 1
OUT=$(cd "$OUT" && pwd)
[ "$OUT" != "$MAIN" ] || { echo "OUT must not be MAIN"; exit 1; }

# training settings = MAIN's (ROOT, METADATA, NN_EPOCHS; SCCI_LATENTS unused here)
ROOT= METADATA= NN_EPOCHS= SCCI_LATENTS=
while IFS='=' read -r K V; do
  case "$K" in ROOT) ROOT=$V ;; METADATA) METADATA=$V ;; NN_EPOCHS) NN_EPOCHS=$V ;; SCCI_LATENTS) SCCI_LATENTS=$V ;; esac
done < "$MAIN/settings.txt"
[ -n "$ROOT" ] && [ -n "$METADATA" ] && [ -n "$NN_EPOCHS" ] || { echo "$MAIN/settings.txt lacks ROOT/METADATA/NN_EPOCHS"; exit 1; }
SETTINGS=$(printf 'MAIN=%s\n' "$MAIN"; cat "$MAIN/settings.txt")
if [ -f "$OUT/settings.txt" ]; then
  [ "$(cat "$OUT/settings.txt")" = "$SETTINGS" ] || {
    echo "$OUT was made from other settings (use a new OUT):"; diff <(cat "$OUT/settings.txt") <(echo "$SETTINGS"); exit 1; }
else
  echo "$SETTINGS" > "$OUT/settings.txt"
fi
source "$HERE/lib.sh"          # arm() and schedule(): the same as run.sh

# ------------------------------------------------------------------ 1. link none, lambda = 1, LINK
for L in $LAMS; do
  awk -v l="$L" 'BEGIN { exit !(l + 0 > 0 && l + 0 < 1) }' || { echo "LAMS: $L is not in (0, 1)"; exit 1; }
done
for A in none "${ARMS[@]}" $LINK; do
  [ -d "$MAIN/$A" ] || { echo "no $MAIN/$A"; exit 1; }
  if [ -L "$OUT/$A" ]; then
    [ "$(readlink "$OUT/$A")" = "$MAIN/$A" ] || { echo "$OUT/$A links elsewhere: $(readlink "$OUT/$A")"; exit 1; }
  elif [ -e "$OUT/$A" ]; then
    echo "$OUT/$A exists and is not a link to $MAIN/$A; not touching it"; exit 1
  else
    ln -s "$MAIN/$A" "$OUT/$A" || exit 1
  fi
  [ -f "$MAIN/$A/dice.json" ] && [ -f "$MAIN/$A/resnet/metrics.json" ] \
    || echo "note: $MAIN/$A has no results yet; it joins the tables once run.sh finishes it"
done

# ------------------------------------------------------------------ 2. arm list
JOBS=()
for A in "${ARMS[@]}"; do
  FULL=$MAIN/$A/aug/aug_list.csv
  [ -f "$FULL" ] || { echo "no $FULL (has run.sh generated $A yet?)"; exit 1; }
  SUM=$(cksum < "$FULL" | cut -d' ' -f1,2)
  for L in $LAMS; do
    JOBS+=("${A}_blend$L|blend $FULL $L|blend $L of $FULL cksum $SUM")
  done
done
N=${#JOBS[@]}; G=${#GPUS[@]}
JOBS_PER_GPU=${JOBS_PER_GPU:-$(( (N + G - 1) / G > 8 ? 8 : (N + G - 1) / G ))}
NP=$(nproc 2>/dev/null || echo '?')
echo "$N blended arms (lambda: $LAMS) from: ${ARMS[*]}; linked: none ${ARMS[*]} $LINK"
echo "CPU cores: $NP. Each nnU-Net job starts nnUNet_n_proc_DA (${nnUNet_n_proc_DA:-default 12}) augmentation workers."

# ------------------------------------------------------------------ 3. schedule
schedule

# ------------------------------------------------------------------ 4. tables
"$PY" "$HERE/breakdown.py" --out "$OUT" --metadata "$METADATA" --root "$ROOT"
"$PY" "$HERE/stats.py" --out "$OUT" --metadata "$METADATA" --root "$ROOT"
"$PY" "$HERE/status.py" "$OUT" --root "$ROOT" --metadata "$METADATA" --level patch | tee "$OUT/status_patch.txt"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "FAILED arms: ${FAILED[*]} (see $OUT/logs/<arm>.log; re-run to resume)"; exit 1
fi
echo ALL DONE
