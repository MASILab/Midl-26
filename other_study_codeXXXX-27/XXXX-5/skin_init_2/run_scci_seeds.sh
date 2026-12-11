#!/usr/bin/env bash
# SCCI multi-seed sweep: after the band-sweep ResNets drain (BAND_SWEEP_DONE),
# generate seed-2/3 SCCI translation sets (direct donor sampling, different
# torch seed => different donor pairing), band-blend each, build metadata, and
# run 6 calibrated ResNets (2 seeds x 3 bands). Finishes with a Fitzpatrick
# stratification refresh over every run.
set -u
CODE=XXXX-27/XXXX-5/skin_init_2
SCCIROOT=/XXXX-31/XXXX-11/XXXX-5/comparison_midl/scci_gvhd
OUT=/XXXX-31/XXXX-11/XXXX-5/comparison_midl
SCCI_PY=XXXX-27/XXXX-5/conda/envs/scci/bin/python
SKIN_PY=XXXX-27/XXXX-1/skin_env/bin/python
NN_PY=XXXX-27/XXXX-5/conda/envs/nnunet/bin/python
CLS_CODE=XXXX-27/XXXX-5/code/skin_init/disease_resnet_classifier
LAT=/XXXX-31/XXXX-11/XXXX-5/comparison_midl/scci_gvhd/experiment/gvhd_latents/latents
DONORS=/XXXX-31/XXXX-11/XXXX-5/comparison_midl/scci_seed_donors.csv
export TORCH_HOME=XXXX-27/XXXX-5/.cache/torch
step () { echo; echo "=============== [$(date '+%F %T')] $* ==============="; }

# 0. wait for the band-sweep ResNets to release GPU 2 (cap 8 h)
step "waiting for BAND_SWEEP_DONE"
deadline=$((SECONDS + 28800))
while ! grep -q BAND_SWEEP_DONE "$OUT/run_band_sweep.log" 2>/dev/null; do
  [ "$SECONDS" -gt "$deadline" ] && break
  sleep 180
done

# 1. seed-3 generation (seed-2 raw set already generated)
for SEED in 3 2; do
  RAW="$OUT/scci_seed${SEED}_raw"
  if [ "$SEED" = 3 ]; then
    step "scci seed-3 generation"
    python3 - <<EOF
import csv
from pathlib import Path
OUT = Path("$RAW")
OUT.mkdir(parents=True, exist_ok=True)
dirs = set()
for r in csv.DictReader(open("/XXXX-31/XXXX-11/XXXX-5/scci/gvhd_aug20_rel.csv")):
    dirs.add(str(Path(r["name"]).parent))
for d in dirs:
    (OUT / d).mkdir(parents=True, exist_ok=True)
print("subdirs ready:", len(dirs))
EOF
    (cd "$SCCIROOT" && CUDA_VISIBLE_DEVICES=2 "$SCCI_PY" \
      XXXX-27/XXXX-5/code/disentangle-skin-colour/main_augmenting_dataset.py \
      -c "$CODE/gvhd_augment20_s${SEED}.yaml" -o "$RAW" -r 1 \
      --sampling-mode direct --latent-dir "$LAT" --csv-file-list "$DONORS") || exit 1
  fi
  N=$(find "$RAW" -name "*.png" | wc -l)
  step "seed-$SEED raw images: $N"
  [ "$N" -lt 848 ] && { echo "seed $SEED incomplete"; exit 1; }

  # 2. band-blend + metadata
  for B in "b68 6 10" "lam 10 14" "b1418 14 18"; do
    set -- $B
    step "scci_s${SEED} band $1"
    "$SKIN_PY" "$CODE"/make_band_scci.py --tag "$1" --dlo "$2" --dhi "$3" \
      --srcdir "$RAW" --prefix "scci_s${SEED}" || exit 1
    "$SKIN_PY" "$CODE"/make_band_metadata.py --src scci --tag "$1" \
      --prefix "scci_s${SEED}" || exit 1
  done
done

# 3. ResNet evals (GPU 2)
for A in scci_s2_b68 scci_s2_lam scci_s2_b1418 scci_s3_b68 scci_s3_lam scci_s3_b1418; do
  step "resnet $A"
  rm -rf "$OUT/disease_resnet_aug20_${A}_256"
  CUDA_VISIBLE_DEVICES=2 "$NN_PY" "$CLS_CODE"/train_resnet_calibrated.py \
    --data_root /XXXX-31/XXXX-11/XXXX-5/${A}_aug20 \
    --out "$OUT/disease_resnet_aug20_${A}_256" \
    --size 256 --epochs 20 --batch_size 32 --lr 1e-4 --workers 4 || exit 1
  "$NN_PY" -c "
import json
d=json.load(open('$OUT/disease_resnet_aug20_${A}_256/metrics.json'))['results']
print('$A VAL auroc %.4f auprc %.4f | TEST auroc %.4f auprc %.4f'%(
 d['val']['auroc'],d['val']['auprc'],d['test']['auroc'],d['test']['auprc']))"
done

# 4. refresh Fitzpatrick stratification over every run
step "fitzpatrick refresh"
"$SKIN_PY" "$CODE"/fitz_stratify.py || true
"$SKIN_PY" "$CODE"/fitz_dice.py || true
echo SCCI_SEEDS_DONE
