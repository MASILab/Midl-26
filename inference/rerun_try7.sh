#!/bin/bash
# Re-run EVERYTHING that depends on the try7 checkpoint, now that it has
# reached epoch 199 (the previous inference dir was built from epoch 157).
# Every other run (try7_base, try5, try6, both LaMa arms) stays frozen: their
# compare_runs cache entries are left in place and --resume reuses them.
set -u
cd /workspace/code/inference
source /workspace/envs/dataset-env/bin/activate
export PYTHONUNBUFFERED=1

STAMP=$(date +%Y%m%d_%H%M%S)
LOG=/workspace-2/experiments/_logs/rerun_try7_$STAMP.log
exec > >(tee -a "$LOG") 2>&1

step () { echo; echo "=============== [$(date +%H:%M:%S)] $* ==============="; }
die  () { echo "!!! FAILED at: $*"; exit 1; }

# ---- 1. archive the epoch-157 inference so nothing is silently half-updated.
# If an archive already exists this is a restart: the old run is safe, so the
# directory here is a partial attempt and just gets removed.
step "archive old try7 inference"
OLD=/workspace-2/experiments/try7_pigrec
if [ -d "$OLD" ]; then
  if compgen -G "${OLD}_ep157_*" > /dev/null; then
    echo "archive already exists ($(ls -d ${OLD}_ep157_* | tr '\n' ' ')); removing partial $OLD"
    rm -rf "$OLD" || die "remove partial"
  else
    mv "$OLD" "${OLD}_ep157_$STAMP" || die "archive"
    echo "moved $OLD -> ${OLD}_ep157_$STAMP"
  fi
fi

# ---- 2. inference: encode + reconstruct every labeled patch, from scratch.
# No --resume on purpose -- the weights changed, so every cached PNG is stale.
step "vae_inference try7 (epoch 199)"
# Measured on this card (31.37 GiB) with the real loader, forward pass only:
#   bs 256 -> 14.54 GiB   bs 448 -> 25.43 GiB   bs 512 -> 29.05 GiB
#   bs 576 -> 29.31 GiB but only by making the allocator retry; bs 640 OOMs.
# A flat 58.1 MiB/sample. 480 is ~27.2 GiB, leaving ~4 GiB for fragmentation
# over 8528 patches. 896 and 640 were both tried and both OOM'd.
BS=${BS:-480}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -u vae_inference.py \
  --ckpt /workspace-2/experiments/hands_pigrec_try7/best_pig.pt \
  --model_script /workspace/code/try7/model.py \
  --data-root /workspace/dataset/hands_fake_disease \
  --out /workspace-2/experiments/try7_pigrec \
  --splits test val \
  --batch-size $BS --workers 16 \
  --device auto --seed 42 || die "vae_inference"

# vae_inference.py catches a failed forward pass per batch, writes those patches
# as status=error and still exits 0 -- so its exit code says nothing about
# whether the run is complete. Count the error rows directly.
errs () {
  python - <<'PYERR'
import csv, collections
rows = list(csv.DictReader(open('/workspace-2/experiments/try7_pigrec/manifest.csv')))
c = collections.Counter(r['status'] for r in rows)
print('manifest statuses:', dict(c), 'total', len(rows), flush=True)
print(sum(1 for r in rows if r['status'] not in ('generated', 'reused')))
PYERR
}

step "verify the manifest"
N=$(errs | tail -1)
echo "error rows: $N"
if [ "$N" != "0" ]; then
  # --resume only counts a patch done when its status is generated/reused, so a
  # smaller second pass redoes exactly the failures and keeps everything else.
  step "repair pass at batch 256 for $N failed patches"
  python -u vae_inference.py \
    --ckpt /workspace-2/experiments/hands_pigrec_try7/best_pig.pt \
    --model_script /workspace/code/try7/model.py \
    --data-root /workspace/dataset/hands_fake_disease \
    --out /workspace-2/experiments/try7_pigrec \
    --splits test val \
    --batch-size 256 --workers 8 \
    --device auto --seed 42 --resume || die "repair pass"
  N=$(errs | tail -1)
  echo "error rows after repair: $N"
  [ "$N" = "0" ] || die "still $N error rows -- refusing to compute metrics on a broken run"
fi

# ---- 3. latent PCA + latent swaps
step "latent PCA"
cd /workspace/code/inference/swaps
python -u inference_plot_latents.py \
  --inference_dir /workspace-2/experiments/try7_pigrec --splits test val || die "latent pca"

for SP in test val; do
  step "latent swaps ($SP)"
  python -u inference_swap.py \
    --inference_dir /workspace-2/experiments/try7_pigrec --split $SP --n 20 || die "swaps $SP"
done

# ---- 4. metrics. Drop ONLY try7 from each cache, then --resume: every other
# run reports '[SKIP] ... cached' and is not touched.
cd /workspace/code/inference/analysis
for OUT in /workspace-2/experiments/comparison_try5-6_lama \
           /workspace-2/experiments/comparison_try5-6_lama_test; do
  step "invalidate try7 cache in $OUT"
  rm -fv "$OUT/_cache/try7.json"
done

RUNS=(
  --run try7=/workspace-2/experiments/try7_pigrec
  --run try7_base=/workspace-2/experiments/try7_pigrec_baseline
  --run try5=/workspace-2/experiments/try5_lesion_dropout_try1
  --run try6=/workspace-2/experiments/try6_hands_tcons_sanity
  --run lama_zero=/workspace/experiments/lama_inpaint_inference:zero_output
  --run lama_guided=/workspace/experiments/lama_inpaint_inference:guided_output
)

step "compare_runs (pooled val+test report)"
python -u compare_runs.py "${RUNS[@]}" \
  --out /workspace-2/experiments/comparison_try5-6_lama \
  --splits val test --batch_size 256 --workers 16 \
  --swap_pairs 512 --device cuda --seed 42 --resume || die "compare_runs pooled"

step "compare_runs (test-only report)"
python -u compare_runs.py "${RUNS[@]}" \
  --out /workspace-2/experiments/comparison_try5-6_lama_test \
  --splits val test --batch_size 256 --workers 16 \
  --swap_pairs 512 --device cuda --seed 42 --resume --report_split test || die "compare_runs test"

# ---- 5. downstream artefacts that read the try7 PNGs / CSV
step "LaTeX tables"
python make_latex_table.py --out removal_table.tex || die "latex pooled"
python make_latex_table.py --csv /workspace-2/experiments/comparison_try5-6_lama_test/comparison.csv \
  --split test --out removal_table_test.tex || die "latex test"

step "removal example figures"
python -u removal_examples_figure.py \
  --ours_label "Ours (lesion dropout + recolour)" \
  --split test --lesion_frac 0.02 0.98 \
  --pick random --seed 7 --min_ref_texture_pct 40 --device cuda || die "removal figures"

step "factor ablation diagnostic"
python -u factor_ablation_diagnostic.py \
  --inference_dir /workspace-2/experiments/try7_pigrec \
  --out /workspace-2/experiments/factor_ablation_try7 \
  --split test --n 6 --n_metrics 128 --device cuda --seed 42 || die "factor ablation"

step "ALL DONE"
echo "log: $LOG"
