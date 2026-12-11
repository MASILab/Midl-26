# ============================================================================
# NON-OVERLAPPING TEST SET  -  full remake, start to finish
# ----------------------------------------------------------------------------
# Why remake: the original test patches sit as close as 64px apart
# (make_hands_patches.py --min-distance 64), so 256x256 diseased patches overlap
# and whole-hand composites look "mushed". A post-hoc filter would drop to 739
# patches. Instead we RE-EXTRACT with true non-overlap: hands fit ~2.0 windows
# each -> 1875 windows over 934 test photos, so we can match (or exceed) the
# original 1108 diseased patches, all non-overlapping.
#
# No SAM re-run: resampling reuses the eroded skin masks already on disk. Only
# the TEST split is remade; train/val and the trained checkpoints are untouched.
# Because EVERY resampled window is non-overlapping, any subset BioSkin marks
# diseased is non-overlapping too, so build_whole_images runs with --overlap error.
#
ENV=/workspace/envs/dataset-env/bin/python
PHOTOS=/workspace-2/dataset/Hands                               # original jpgs (metadata path is stale)
SMASKS=/workspace/dataset/hands_patches_parallel/skin_masks     # existing eroded SAM masks
NEW=/workspace-global/dataset/hands_patches_nooverlap_test      # resampled label=0 crops
FD=/workspace-global/dataset/hands_fake_disease_nooverlap       # BioSkin fake-disease test set
# ============================================================================


# --- 0. Resample non-overlapping test patches (reuses skin masks, CPU, fast) -
#   ~1875 windows / 934 photos (2.0/photo). Raise --max-per-photo for more.
cd /workspace/code
$ENV bioskin/test_set_reconstruction/resample_test_patches.py \
  --metadata /workspace/dataset/hands_fake_disease/XXXX-34 \
  --photos-root $PHOTOS \
  --skin-masks-dir $SMASKS \
  --out $NEW \
  --max-per-photo 6


# --- 1. BioSkin fake-disease on the resampled patches -----------------------
# All appearance params match the original dataset's run_config (mode mixed,
# texture-prob 0.5, severity 1.0, radius 0.2-0.6, delta_hb/o2 0.5-0.99, seed 42)
# -- those are the script defaults, so only --n-prop is set. 0.59 of 1875 ~=
# 1108 diseased (matches the original count); use 1.0 for all 1875 diseased.wat
cd /workspace/code/bioskin/
$ENV synthetic_erythema.py \
  --data-root $NEW \
  --split test \
  --n-prop 0.3 \
  --out $FD \
  --batch-size 180000 \
  --bioskin-dir /workspace/code/BioSkin \
  --model /workspace/code/BioSkin/pretrained_models/BioSkin \
  --device cuda --seed 42 --resume 


# --- 2. Encode + reconstruct every labeled patch (your model) ---------------
# try7 full + try7 baseline, now on the NON-OVERLAPPING test set ($FD).
cd /workspace/code/inference
$ENV vae_inference.py \
  --ckpt /workspace-2/experiments/hands_pigrec_try7/best_pig.pt \
  --model_script /workspace/code/try7/model.py \
  --data-root $FD \
  --out /workspace-global/experiments/try7_nooverlap \
  --splits test --batch-size 128 --workers 64 \
  --device auto --seed 42 --resume

$ENV vae_inference.py \
  --ckpt /workspace-2/experiments/hands_pigrec_try7_baseline/best_pig.pt \
  --model_script /workspace/code/try7/model.py \
  --data-root $FD \
  --out /workspace-global/experiments/try7_base_nooverlap \
  --splits test --batch-size 128 --workers 64 \
  --device auto --seed 42 --resume


# --- 3. LaMa patch-level (zero + guided) on the new test set ----------------
cd /workspace/code/inpaint
$ENV lama_inpaint_inference.py \
  --data-root $FD \
  --out /workspace-global/experiments/lama_patch_nooverlap \
  --splits test --resume


# --- 4. Build whole-hand images (non-overlap guaranteed) --------------------
# --patch-feather-px 0 = pixel-identical hard paste (crops later equal the patch
# input exactly). --overlap error is a safety assertion and must NOT fire.
# --photos-root fixes the stale /workspace/dataset/Hands path in the metadata.
cd /workspace/code
$ENV bioskin/test_set_reconstruction/build_whole_images.py \
  --synthetic-root $FD \
  --out /workspace-global/dataset/whole_hand_nooverlap \
  --photos-root $PHOTOS \
  --skin-masks-dir $SMASKS \
  --patch-feather-px 0 \
  --overlap error \
  --device cuda --resume


# --- 5. Whole-hand inpainting: LaMa + cgDDI (Kandinsky 2.2) ------------------
cd /workspace/code/inpaint
$ENV lama_whole_hand.py \
  --data-root /workspace-global/dataset/whole_hand_nooverlap \
  --out /workspace-global/experiments/lama_whole_hand --resume

cd /workspace/code/inpaint
$ENV crop_whole_to_patches.py \
  --patch-metadata $FD/XXXX-34 \
  --whole-metadata /workspace-global/dataset/whole_hand_nooverlap/XXXX-34 \
  --inpaint-dir /workspace-global/experiments/lama_whole_hand \
  --out /workspace-global/experiments/lama_whole_hand_patches \
  --patch-data-root $FD


# --- 6. Crop whole-hand outputs back to the 256x256 patch windows -----------
# config.json records data_root=$FD, size=256, so compare_runs scores the
# IDENTICAL region + healthy_reference as the patch-level runs.
cd /workspace/code/inpaint
$ENV kadinsky_whole_hand.py \
  --data-root /workspace-global/dataset/whole_hand_nooverlap \
  --out /workspace-global/experiments/cgddi_whole_hand --resume  

$ENV crop_whole_to_patches.py \
  --patch-metadata $FD/XXXX-34 \
  --whole-metadata /workspace-global/dataset/whole_hand_nooverlap/XXXX-34 \
  --inpaint-dir /workspace-global/experiments/cgddi_whole_hand \
  --out /workspace-global/experiments/cgddi_whole_hand_patches \
  --patch-data-root $FD


# --- 7. compare_runs over the identical patch set ---------------------------
# Every run is test-only on the same pair_ids, so --splits test is correct.
cd /workspace/code/inference/analysis
$ENV compare_runs.py \
  --run try7=/workspace-global/experiments/try7_nooverlap \
  --run try7_base=/workspace-global/experiments/try7_base_nooverlap \
  --run lama_patch_zero=/workspace-global/experiments/lama_patch_nooverlap:zero_output \
  --run lama_patch_guided=/workspace-global/experiments/lama_patch_nooverlap:guided_output \
  --run lama_whole=/workspace-global/experiments/lama_whole_hand_patches:pseudo_healthy_output \
  --run cgddi_whole=/workspace-global/experiments/cgddi_whole_hand_patches:pseudo_healthy_output \
  --out /workspace-global/experiments/comparison_nooverlap \
  --splits test --batch_size 128 --workers 64 \
  --swap_pairs 512 --device cuda --seed 42 --resume


# --- 8. Removal-example figures (ours vs whole-hand LaMa) --------------------
cd /workspace/code/inference/analysis
$ENV removal_examples_figure.py \
  --ours /workspace-global/experiments/try7_nooverlap \
  --other /workspace-global/experiments/lama_whole_hand_patches \
  --other_column pseudo_healthy_output \
  --ours_label "Ours (patch)" --other_label "LaMa (whole hand)" \
  --data_root $FD \
  --out /workspace/code/inference/figures/removal_examples_nooverlap \
  --split test --lesion_frac 0.02 0.98 \
  --pick random --seed 7 --min_ref_texture_pct 40 --n 3 --device cuda
# swap --other to cgddi_whole_hand_patches for the diffusion baseline figures.


sync && runpodctl stop pod 22fxjtcso13179