#!/usr/bin/env bash
# Extra ResNet training seeds on arms that already exist (their OUT/<arm>/resnet_data), so arms
# can be compared by the mean over training runs instead of one run each. The recipe is
# lib.sh's ResNet step with only --seed changed (lib.sh trains seed 42 into OUT/<arm>/resnet).
#
#   CUDA_VISIBLE_DEVICES=0 SEEDS="1 2" PAR=4 bash resnet_seeds.sh OUT ARM [ARM ...]
#
# Writes OUT/<arm>/resnet_seed<S>/, logs OUT/logs/<arm>_resnet_seed<S>.log. Up to PAR runs
# at once on the given GPU. Re-running skips finished seeds. Summary:
#   python final_paper/seed_summary.py OUT ARM [ARM ...]
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
[ $# -ge 2 ] || { sed -n '2,12p' "$0"; exit 1; }
OUT=$1; shift
NNENV=${NNENV:-XXXX-27/XXXX-5/conda/envs/nnunet/bin}                 # as run.sh
PY=$NNENV/python
export TORCH_HOME=${TORCH_HOME:-XXXX-27/XXXX-5/.cache/torch}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
SEEDS=${SEEDS:-1 2}
PAR=${PAR:-4}
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "set CUDA_VISIBLE_DEVICES"; exit 1; }
mkdir -p "$OUT/logs"
for ARM in "$@"; do
  [ -d "$OUT/$ARM/resnet_data" ] || { echo "skip $ARM: no $OUT/$ARM/resnet_data (arm not built yet)"; continue; }
  for S in $SEEDS; do
    if [ -f "$OUT/$ARM/resnet_seed$S/metrics.json" ]; then echo "skip $ARM seed $S (done)"; continue; fi
    while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 20; done
    echo "[$(date '+%F %T')] start $ARM seed $S"
    "$PY" "$HERE/train_resnet.py" --data_root "$OUT/$ARM/resnet_data" --out "$OUT/$ARM/resnet_seed$S" \
      --size 256 --epochs 20 --batch_size 32 --lr 1e-4 --workers 4 --seed "$S" \
      > "$OUT/logs/${ARM}_resnet_seed$S.log" 2>&1 &
  done
done
wait
echo "done; failed runs have no metrics.json:"
for ARM in "$@"; do for S in $SEEDS; do
  [ -d "$OUT/$ARM/resnet_data" ] && [ ! -f "$OUT/$ARM/resnet_seed$S/metrics.json" ] && echo "  $ARM seed $S"
done; done
