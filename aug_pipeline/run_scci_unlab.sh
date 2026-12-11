#!/usr/bin/env bash
# SCCI retrained on labeled + unlabeled training patches (the unlabeled patches the
# try7/try9/try10 generators train on), then every SCCI arm rerun with it, next to the
# existing scci_* arms in the same output:
#   scci_unlab_random  scci_unlab_balanced  scci_unlab_balanced_anylabel  scci_unlab_disease
# Same plans (OUT/plans/{random,balanced,balanced_anylabel,disease_pig}), same SCCI code, env,
# training config and augmentation settings as the scci_* arms; only the training images,
# hence the checkpoint and its donor latents, differ. Arms train with run.sh's recipe (lib.sh).
#
#   CUDA_VISIBLE_DEVICES=1,2 bash run_scci_unlab.sh OUT [WORK]
#
#     OUT   run.sh output root: settings from OUT/settings.txt, plans from OUT/plans,
#           arms to OUT/<arm>, logs to OUT/logs/
#     WORK  SCCI training dir (default OUT/../scci_unlab): train_list.csv, train.yaml,
#           latents.yaml, augment_template.yaml (scci_unlab_setup.py), and SCCI's own
#           experiment/gvhd_scci_unlab (model) and experiment/gvhd_latents_unlab (latents)
# SCCI training: XXXX-5's config, except SCCI_EPOCHS (default 50; XXXX-5: 5) and SCCI_BATCH
# (default 256; XXXX-5: 16). Every epoch is saved (XXXX-5's save_every 1), ~0.7 GB each.
# Steps: 1. inputs  2. train SCCI (first GPU)  3. donor latents
#        4. the 4 arms, all at once  5. breakdown.md, stats.md, OUT/scci_unlab.md
# Re-running skips finished steps. A half-finished SCCI step stops the script: remove the
# folder it names and re-run.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
[ $# -ge 1 ] && [ $# -le 2 ] || { sed -n '2,25p' "$0"; exit 1; }
OUT=$1
GEN_PY=${GEN_PY:-XXXX-27/XXXX-1/XXXX-30/bin/python}            # generation (torch + model code)
NNENV=${NNENV:-XXXX-27/XXXX-5/conda/envs/nnunet/bin}                 # nnU-Net, ResNet, Dice (read-only)
PY=$NNENV/python
SCCI_PY=${SCCI_PY:-XXXX-27/XXXX-5/conda/envs/scci/bin/python}        # SCCI env (read-only)
SCCI_CODE=${SCCI_CODE:-XXXX-27/XXXX-5/code/disentangle-skin-colour}   # SCCI code (read-only)
SCCI_EXP=${SCCI_EXP:-/XXXX-31/XXXX-11/XXXX-5/comparison_midl/scci_gvhd/experiment}
SCCI_TPL=${SCCI_TPL:-XXXX-27/XXXX-5/skin_init_2/gvhd_augment20_s2.yaml}
UNLAB=${UNLAB:-/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_unlabelled_patches}
SCCI_EPOCHS=${SCCI_EPOCHS:-50}
SCCI_BATCH=${SCCI_BATCH:-32}
UNLAB_MIN_SKIN=${UNLAB_MIN_SKIN:-1}                                     # as the generators' --unlab_min_skin
export TORCH_HOME=${TORCH_HOME:-XXXX-27/XXXX-5/.cache/torch}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
MIN_FREE_GB=${MIN_FREE_GB:-12}
LAUNCH_GAP=${LAUNCH_GAP:-0}                # all arms start at once (JOBS_PER_GPU set below)
POLL=${POLL:-30}

[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "set CUDA_VISIBLE_DEVICES, e.g. CUDA_VISIBLE_DEVICES=1,2 bash run_scci_unlab.sh ..."; exit 1; }
IFS=',' read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
[ -f "$OUT/settings.txt" ] || { echo "$OUT/settings.txt missing: OUT must be a run.sh output"; exit 1; }
OUT=$(cd "$OUT" && pwd)
WORK=${2:-$(dirname "$OUT")/scci_unlab}
mkdir -p "$WORK" "$OUT/logs" || exit 1
WORK=$(cd "$WORK" && pwd)
ROOT= METADATA= NN_EPOCHS= SCCI_LATENTS=
while IFS='=' read -r K V; do
  case "$K" in ROOT) ROOT=$V ;; METADATA) METADATA=$V ;; NN_EPOCHS) NN_EPOCHS=$V ;; SCCI_LATENTS) SCCI_LATENTS=$V ;; esac
done < "$OUT/settings.txt"
[ -n "$ROOT" ] && [ -n "$METADATA" ] && [ -n "$NN_EPOCHS" ] && [ -n "$SCCI_LATENTS" ] \
  || { echo "$OUT/settings.txt lacks ROOT/METADATA/NN_EPOCHS/SCCI_LATENTS"; exit 1; }
STRATS="random balanced balanced_anylabel disease_pig"
for S in $STRATS; do
  [ -f "$OUT/plans/$S/plan.csv" ] || { echo "no $OUT/plans/$S/plan.csv (run run.sh and run_disease.sh first)"; exit 1; }
done
source "$HERE/lib.sh"          # arm() and schedule(): the same as run.sh

# ------------------------------------------------------------------ 1. inputs (CPU, once)
if [ ! -f "$WORK/augment_template.yaml" ]; then
  "$SCCI_PY" "$HERE/scci_unlab_setup.py" --work "$WORK" --metadata "$METADATA" --scci_exp "$SCCI_EXP" \
    --template "$SCCI_TPL" --unlabeled "$UNLAB" --min_skin "$UNLAB_MIN_SKIN" \
    --epochs "$SCCI_EPOCHS" --batch_size "$SCCI_BATCH" || exit 1
fi

# ------------------------------------------------------------------ 2-3. SCCI training, latents
G0=${GPUS[0]}
scci_step () {        # scci_step NAME SCRIPT CONFIG FILE: run SCRIPT in WORK, expect experiment/NAME/FILE
  local NAME=$1 D=$WORK/experiment/$1
  if [ -f "$D/DONE" ]; then echo "skip $NAME (done)"; return 0; fi
  if [ -e "$D" ]; then echo "$D exists but did not finish: remove it and re-run"; return 1; fi
  echo "[$(date '+%F %T')] $NAME on GPU $G0 -> $OUT/logs/$NAME.log"
  ( cd "$WORK" && CUDA_VISIBLE_DEVICES=$G0 "$SCCI_PY" "$SCCI_CODE/$2" -c "$3" ) > "$OUT/logs/$NAME.log" 2>&1 \
    || { echo "$NAME failed (see $OUT/logs/$NAME.log)"; return 1; }
  [ -f "$D/$4" ] || { echo "$NAME: no $D/$4"; return 1; }
  ! ls -d "${D}_"[0-9]* >/dev/null 2>&1 || { echo "$NAME: SCCI also wrote a numbered copy of $D"; return 1; }
  touch "$D/DONE"; echo "[$(date '+%F %T')] $NAME done"
}
scci_step gvhd_scci_unlab main.py "$WORK/train.yaml" model/latest.pt || exit 1
scci_step gvhd_latents_unlab main_extract_latents.py "$WORK/latents.yaml" latents/fnames.txt || exit 1
LAT=$WORK/experiment/gvhd_latents_unlab/latents
"$PY" - "$LAT/fnames.txt" "$SCCI_LATENTS/fnames.txt" "$OUT"/plans/{random,balanced,balanced_anylabel,disease_pig}/pools/*.csv <<'EOF' || exit 1
import csv, sys
def names(p):                   # as plan.py: the image names after the last '#' header
    L = open(p).read().splitlines()
    h = max(i for i, l in enumerate(L) if l.startswith('#'))
    return {l.split('.')[0] for l in L[h + 1:] if l.strip()}
new, old = names(sys.argv[1]), names(sys.argv[2])
print(f'donor latents: new {len(new)}, old {len(old)}, same images: {new == old}')
miss = {r['name'].split('.')[0] for p in sys.argv[3:] for r in csv.DictReader(open(p))} - new
assert not miss, f'{len(miss)} plan donors have no new latent, e.g. {sorted(miss)[:3]}'
print('every donor in the plans has a new latent')
EOF

# ------------------------------------------------------------------ 4. arms + schedule
CKPT=$WORK/experiment/gvhd_scci_unlab/model/latest.pt
SUM=$(cksum < "$CKPT" | cut -d' ' -f1,2)
JOBS=()
for S in $STRATS; do
  JOBS+=("scci_unlab_${S%_pig}|generate $S --scci --scci_template $WORK/augment_template.yaml --scci_latents $LAT|scci_unlab $CKPT cksum $SUM")
done
JOBS_PER_GPU=${JOBS_PER_GPU:-$(( (${#JOBS[@]} + ${#GPUS[@]} - 1) / ${#GPUS[@]} ))}
schedule

# ------------------------------------------------------------------ 5. tables
"$PY" "$HERE/breakdown.py" --out "$OUT" --metadata "$METADATA" --root "$ROOT"
"$PY" "$HERE/stats.py" --out "$OUT" --metadata "$METADATA" --root "$ROOT"
ROWS=("none=No aug.")
for S in random balanced balanced_anylabel disease; do
  ROWS+=("scci_$S=SCCI, $S" "scci_unlab_$S=SCCI + unlabeled, $S")
done
"$PY" "$REPO/final_paper/arm_ci.py" "$OUT" --metadata "$METADATA" --md "$OUT/scci_unlab.md" --rows "${ROWS[@]}"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "FAILED arms: ${FAILED[*]} (see $OUT/logs/<arm>.log; re-run to resume)"; exit 1
fi
echo ALL DONE
