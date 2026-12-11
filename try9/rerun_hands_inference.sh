#!/usr/bin/env bash
# The three try9 hands runs (try9/hands_final.txt) vs the inpainting baselines, on the
# no-overlap hands test set: inference with each run's CK (default last.pt), then one
# compare_runs table. Baseline scores are reused from the paper comparison's cache.
#   CUDA_VISIBLE_DEVICES=0 bash try9/rerun_hands_inference.sh
#   CK=best_auroc.pt CUDA_VISIBLE_DEVICES=0 bash try9/rerun_hands_inference.sh
set -euo pipefail
source XXXX-27/XXXX-1/XXXX-30/bin/activate
REPO=XXXX-27/XXXX-1/XXXX-18
CK=${CK:-last.pt}
E=/XXXX-31/XXXX-11/XXXX-1/workspace-2/experiments
IT=/XXXX-31/XXXX-11/XXXX-1/workspace-2/inpaint_test_info
GX=$IT/experiments
H=/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/hands_inpainting
CMP=$H/comparison_try9_${CK%.pt}
RUNS=(soft_dice_rmmd soft_dice_hopefully_final soft_dice_hopefully_final_no_tone)
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "set CUDA_VISIBLE_DEVICES"; exit 1; }

cd "$REPO/inference"
ROWS=()
for R in "${RUNS[@]}"; do
    N=try9_${R}_${CK%.pt}
    python -u vae_inference.py --ckpt "$E/hands_pigrec_try9_$R/$CK" --model_script "$REPO/try9/model.py" \
        --data-root "$IT/dataset/hands_fake_disease_nooverlap" --out "$H/${N}_nooverlap" \
        --splits test --batch-size 200 --workers 8 --device auto --seed 42 --resume
    ROWS+=(--run "$N=$H/${N}_nooverlap")
done

mkdir -p "$CMP/_cache"          # baselines already scored in the paper comparison
for B in lama_patch_zero lama_patch_guided lama_whole cgddi_whole; do
    [ -f "$CMP/_cache/$B.json" ] || [ ! -f "$H/comparison_best_auroc/_cache/$B.json" ] \
        || cp "$H/comparison_best_auroc/_cache/$B.json" "$CMP/_cache/"
done
cd analysis
python -u compare_runs.py "${ROWS[@]}" \
    --run lama_patch_zero=$GX/lama_patch_nooverlap:zero_output \
    --run lama_patch_guided=$GX/lama_patch_nooverlap:guided_output \
    --run lama_whole=$GX/lama_whole_hand_patches:pseudo_healthy_output \
    --run cgddi_whole=$GX/cgddi_whole_hand_patches:pseudo_healthy_output \
    --out "$CMP" --path_map /workspace-global=$IT \
    --splits test --batch_size 256 --workers 16 --swap_pairs 512 --device cuda --seed 42 --resume
cat "$CMP/summary.txt"
