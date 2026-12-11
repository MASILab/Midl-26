#!/usr/bin/env bash
# 4 runs on 2 GPUs. Question: does the supervised disease swap (--inj_swap, Z_d detached
# from every reconstruction loss) keep skin tone out of Z_d and still reconstruct lesions?
#   GVHD, all = dis_grad's settings with Z_d detached + resize decoder:
#     SWAP    --inj_swap, with dcon (dense)
#     NODCON  --inj_swap, without dcon
#     NOINJ   no transplant loss (--w_inj 0): what transplants + swap add
#   hands: the better of SWAP / NODCON (select_config.py: best disentanglement = lowest
#     disease leak index, among runs whose test PSNR is within 1 dB of the better one),
#     200 epochs -> inference -> comparison against LaMa / cgDDI.
# Order:  1. GPU_A: SWAP              GPU_B: NODCON
#         2. GPU_A: NOINJ             GPU_B: factor swaps on SWAP+NODCON -> pick -> hands
#         3. evaluation + factor swaps over all three GVHD runs
# Re-running resumes training and skips what is done.
set -uo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

BASE=XXXX-27/XXXX-1/XXXX-18
GVHD_DATA=/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease
UNLAB=/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_unlabelled_patches/
GVHD_OUT=/XXXX-31/XXXX-11/XXXX-1/workspace-2/try10
OUT=XXXX-27/XXXX-1/visuals/try10_gvhd
IT=/XXXX-31/XXXX-11/XXXX-1/workspace-2/inpaint_test_info
GX=$IT/experiments
FD=$IT/dataset/hands_fake_disease_nooverlap
INF=$BASE/inference
FA=$INF/analysis/factor_analysis_composite
LOGS=$BASE/try10/gvhd_1
FS_SEL=$OUT/factor_swaps_swap_select    # SWAP vs NODCON, for the hands choice ($FS_SEL/selection)
FS=$OUT/factor_swaps_swap_resize        # all three GVHD runs

GPU_A=0
GPU_B=2

SWAP=soft_dice_rmmd_swap_resize
NODCON=${SWAP}_nodcon
NOINJ=soft_dice_rmmd_noinj_resize

# dis_grad's settings (experiments.txt run 2.5) without --no_detach_mu, + resize decoder.
CFG=(
    --skin_dim 2 --skin_hw 64 --pig_dim 32 --disease_dim 2 --disease_hw 32
    --decolour rmmd --lesion_dropout_p 0.0 --upsample resize
    --w_tcons 0.0 --w_rec 1 --w_pig 0.2
    --w_dcon 0.2 --dcon_target dense
    --w_tone 0.0 --w_gate 1.2 --gate_dice_mix 0
    --inject_ratio 0.5 --inject_start 30 --w_inj 1.0
    --lr 8e-6 --batch_sets 32 --resume
)
GVHD_UNLAB=(--unlabeled_root "$UNLAB" --unsup_ramp 10 --w_unsup 1 --unlab_ratio 2 --unlab_min_skin 1)
REFS=(
    --run "try9_soft_dice_rmmd=$OUT/try9_soft_dice_rmmd/inference"     # first: fixes the swap pairs
    --run "try10_soft_dice_rmmd=$OUT/soft_dice_rmmd/inference"
    --run "try10_dis_grad=$OUT/soft_dice_rmmd_dis_grad/inference"
)

mkdir -p "$LOGS"
cd "$BASE/try10" || exit 1
grep -q -- "--inj_swap" train.py && grep -q "def compose" model.py && grep -q "_supervised_swap" utils.py \
    && grep -q -- "--psnr_margin" "$FA/select_config.py" \
    || { echo "model.py, utils.py, train.py and select_config.py need the --inj_swap versions: pull first"; exit 1; }
if pgrep -f "train.py.*($SWAP|$NOINJ)" >/dev/null; then
    echo "a training from this script is still running (pgrep -af train.py): kill it first"; exit 1
fi
label() { echo "try10_${1#soft_dice_rmmd_}"; }


# ---- GVHD: train -> inference -> swap grid --------------------------------------------
gvhd_run() {    # NAME GPU [extra train flags]
    local N=$1; export CUDA_VISIBLE_DEVICES=$2; shift 2
    cd "$BASE/try10"
    if [ ! -f "$GVHD_OUT/$N/metrics.json" ]; then
        python -u train.py --data_root "$GVHD_DATA" --out "$GVHD_OUT/$N" \
            "${GVHD_UNLAB[@]}" "${CFG[@]}" "$@" --epochs 200 \
            2>&1 | tee -a "$LOGS/gvhd_try10_$N.txt" || { echo "[fail] training $N"; return 1; }
    fi
    cd "$INF"
    python -u vae_inference.py --ckpt "$GVHD_OUT/$N/last.pt" --model_script "$BASE/try10/model.py" \
        --data-root "$GVHD_DATA" --out "$OUT/$N/inference" \
        --splits test --batch-size 32 --workers 8 --device auto --seed 42 --resume \
        || { echo "[fail] inference $N"; return 1; }
    python -u swaps/inference_swap.py --inference_dir "$OUT/$N/inference" --split test --n 20 \
        || echo "[warn] swap grid $N failed"
    echo "[done] $N"
}

# ---- factor swaps over the reference runs + the given GVHD runs -------------------------
factor_swaps() {    # OUT_DIR NAME...
    local D=$1; shift
    local RUNS=() N
    for N in "$@"; do
        [ -f "$OUT/$N/inference/config.json" ] || { echo "[fail] no inference for $N"; return 1; }
        RUNS+=(--run "$(label "$N")=$OUT/$N/inference")
    done
    cd "$FA"
    python -u factor_swaps.py "${REFS[@]}" "${RUNS[@]}" --out "$D" \
        --splits test --pairs 5000 --min_ita_gap 10 --fig_rows 3 --gallery_n 10 \
        || { echo "[fail] factor_swaps $D"; return 1; }
    for N in "$@"; do
        python -u make_swap_table.py --csv "$D/summary.csv" --run "$(label "$N")"
    done
}

# ---- pick SWAP or NODCON, then hands -> inference -> comparison against inpainting ------
# select_config.py: guards vs dis_grad (pigment/texture swaps keep working, lesion Dice
# holds) and test PSNR within 1 dB of the better candidate; then the lowest disease leak
# index; if the other is within noise of it, the simpler one (no dcon).
hands_run() {
    export CUDA_VISIBLE_DEVICES=$GPU_B
    factor_swaps "$FS_SEL" "$SWAP" "$NODCON" || return 1
    cd "$FA"
    python -u select_config.py \
        --swaps "$FS_SEL" --reference try10_dis_grad \
        --candidate "$(label "$SWAP")=$GVHD_OUT/$SWAP" \
        --candidate "$(label "$NODCON")=$GVHD_OUT/$NODCON" \
        --psnr_margin 1.0 --hands_epochs 200 --gpu "$GPU_B" \
        || { echo "[fail] selection: no hands run (see the guards above)"; return 1; }
    local J=$FS_SEL/selection/hands_run.json
    local HNAME HOUT
    HNAME=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['name'])" "$J")
    HOUT=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['out'])" "$J")
    local HINF=$GX/try10_${HNAME}_nooverlap CMP=$GX/comparison_nooverlap_try10_$HNAME
    if [ ! -f "$HOUT/metrics.json" ]; then
        echo "training $HNAME; log: $(python -c "import json,sys; print(json.load(open(sys.argv[1]))['log'])" "$J")"
        bash "$FS_SEL/selection/hands_command.sh" || { echo "[fail] hands training"; return 1; }
    fi
    cd "$INF"
    python -u vae_inference.py --ckpt "$HOUT/last.pt" --model_script "$BASE/try10/model.py" \
        --data-root "$FD" --out "$HINF" \
        --splits test --batch-size 32 --workers 8 --device auto --seed 42 --resume \
        || { echo "[fail] hands inference"; return 1; }
    mkdir -p "$CMP/_cache"      # reuse the inpainting baselines' cached scores
    local B SRC
    for B in lama_patch_zero lama_patch_guided lama_whole cgddi_whole; do
        for SRC in "$GX/comparison_nooverlap/_cache" "$GX/comparison_nooverlap_try10_dgate/_cache"; do
            [ -f "$CMP/_cache/$B.json" ] || [ ! -f "$SRC/$B.json" ] || cp "$SRC/$B.json" "$CMP/_cache/"
        done
    done
    cd "$INF/analysis"
    python -u compare_runs.py \
        --run "try10_$HNAME=$HINF" \
        --run "lama_patch_zero=$GX/lama_patch_nooverlap:zero_output" \
        --run "lama_patch_guided=$GX/lama_patch_nooverlap:guided_output" \
        --run "lama_whole=$GX/lama_whole_hand_patches:pseudo_healthy_output" \
        --run "cgddi_whole=$GX/cgddi_whole_hand_patches:pseudo_healthy_output" \
        --out "$CMP" --path_map "/workspace-global=$IT" \
        --splits test --batch_size 32 --workers 16 \
        --swap_pairs 512 --device cuda --seed 42 --resume \
        2>&1 | tee -a "$CMP.log" || { echo "[fail] hands comparison"; return 1; }
    echo "[done] hands: $FS_SEL/selection/selection.txt, $CMP/summary.txt"
}


trap 'trap - INT TERM; kill 0' INT TERM
# 1. the two swap runs
( gvhd_run "$SWAP"   "$GPU_A" --inj_swap             2>&1 | sed -u "s/^/[gvhd swap]   /" ) &
( gvhd_run "$NODCON" "$GPU_B" --inj_swap --w_dcon 0  2>&1 | sed -u "s/^/[gvhd nodcon] /" ) &
wait
# 2. the no-transplant baseline, and meanwhile the hands choice + hands
( gvhd_run "$NOINJ" "$GPU_A" --w_inj 0  2>&1 | sed -u "s/^/[gvhd noinj]  /" ) &
( hands_run                             2>&1 | sed -u "s/^/[hands]       /" ) &
wait

# 3. evaluation + factor swaps over all three GVHD runs
export CUDA_VISIBLE_DEVICES=$GPU_A
NEW=()
for N in "$SWAP" "$NODCON" "$NOINJ"; do
    if [ -f "$OUT/$N/inference/config.json" ]; then NEW+=("$N")
    else echo "[warn] no inference for $N: left out of the analysis"; fi
done
[ ${#NEW[@]} -gt 0 ] || { echo "no GVHD run finished; nothing to analyse"; exit 1; }
EVAL=(); for N in "${NEW[@]}"; do EVAL+=(--run "$(label "$N")=$OUT/$N/inference"); done
cd "$FA"
python -u eval_unpaired.py "${REFS[@]}" "${EVAL[@]}" \
    --out "$OUT/evaluation" --batch_size 32 --resume \
    || echo "[warn] eval_unpaired failed"
factor_swaps "$FS" "${NEW[@]}"

echo "===== done"
echo "GVHD evaluation:   $OUT/evaluation"
echo "GVHD factor swaps: $FS/summary.txt"
echo "hands choice:      $FS_SEL/selection/selection.txt"
echo "hands comparison:  $GX/comparison_nooverlap_try10_hands_*  (see [hands] lines above)"
