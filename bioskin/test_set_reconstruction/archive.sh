cd /workspace/code/bioskin/test_set_reconstruction
source /workspace/envs/dataset-env/bin/activate
python build_whole_images.py \
  --synthetic-root /workspace/dataset/hands_fake_disease \
  --photos-root /workspace-2/dataset/Hands \
  --out /workspace-global/dataset/whole_hand_test \
  --bioskin-dir /workspace/code/BioSkin \
  --bioskin-script /workspace/code/bioskin/synthetic_erythema.py \
  --split test --device cuda --batch-size 60000 --overlap last

# LAMA WHOLE HAND
python /workspace/code/inpaint/lama_whole_hand.py \
  --data-root /workspace-global/dataset/whole_hand_test \
  --out /workspace-global/experiments/lama_whole_hand \
  --resume

# cgddi whole hand 
python /workspace/code/inpaint/kadinsky_whole_hand.py \
  --data-root /workspace-global/dataset/whole_hand_test \
  --out /workspace-global/experiments/cgddi_whole_hand \
  --resume

# NOW COMPUT EALL BOTH SINGLE PATCH AND WHOLE HAND
# TRY 7 X 2: SINGLE PATCH
# LAMA: SINGLE PATCH, WHLE HAND
# CGDDI : WHOLE HAND
cd /workspace/code/inference/analysis
python -u compare_runs.py \
  --run try7=/workspace-2/experiments/try7_pigrec \
  --run try7_base=/workspace-2/experiments/try7_pigrec_baseline \
  --run lama_zero=/workspace/experiments/lama_inpaint_inference:zero_output \
  --run lama_whole=/workspace-global/experiments/lama_whole_hand:pseudo_healthy_output \
  --run cgddi_whole=/workspace-global/experiments/cgddi_whole_hand:pseudo_healthy_output \
  --out /workspace-global/experiments/comparison_try7_including_whole \
  --splits test --batch_size 80 --workers 16 \
  --swap_pairs 512 --device cuda --seed 42 --resume

cd /workspace/code/inference/analysis
python -u removal_examples_figure.py \
  --ours /workspace-2/experiments/try7_pigrec \
  --other /workspace/experiments/lama_inpaint_inference \
  --other_column guided_output \
  --ours_label "Ours" \
  --out /workspace/code/inference/figures/removal_examples \
  --split test --lesion_frac 0.02 0.98 \
  --pick random --seed 7 --min_ref_texture_pct 20 \
  --n 20 --device cuda 

sync && runpodctl stop pod a2l0f4abz2uqek