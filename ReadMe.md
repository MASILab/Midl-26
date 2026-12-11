# Replicating the paper's three tables (try9 only)

For each table:
- the model checkpoints and how they were trained;
- the inference runs and their output folders;
- where the figure PNGs came from;
- the exact commands that give the LaTeX, plus any hand edits made afterwards.

How to read this file:
- **Recorded** means a script in the repo, or a command from an earlier session's transcript, shows it.
- **Not recorded** means nothing does, so it is left open (listed at the end) rather than guessed.

Server paths are on XXXX-9. The repo there is `XXXX-27/XXXX-1/XXXX-18`, written `$REPO`.

```bash
source XXXX-27/XXXX-1/XXXX-30/bin/activate          # generators, inference, analysis, tables
REPO=XXXX-27/XXXX-1/XXXX-18
```

The ResNet, nnU-Net and Dice steps run in XXXX-5's env, `XXXX-27/XXXX-5/conda/envs/nnunet/bin`.
`aug_pipeline` selects it itself, with `TORCH_HOME=XXXX-27/XXXX-5/.cache/torch`.

---

## Table 1: `tab:removal` (disease removal on BioSkin hands) and `fig:inpainting`

All commands here are recorded: from the session of 2026-12-08, `try9/rerun_hands_inference.sh` and
`BioSkin/test_set_reconstruction/commands_nooverlap.txt`.

### Data

| What | Path |
|---|---|
| Hands training set (BioSkin synthetic disease) | `/XXXX-31/XXXX-11/XXXX-1/workspace/dataset/hands_fake_disease` |
| Hands test set, no overlap (562 paired diseased / healthy patches used) | `/XXXX-31/XXXX-11/XXXX-1/workspace-2/inpaint_test_info/dataset/hands_fake_disease_nooverlap` |
| Whole-hand composites of that test set (input to whole-hand inpainting) | `/XXXX-31/XXXX-11/XXXX-1/workspace-2/inpaint_test_info/dataset/whole_hand_nooverlap` |

The baselines and the test set were made on the RunPod box. Their recorded paths start with
`/workspace-global`, which is `/XXXX-31/XXXX-11/XXXX-1/workspace-2/inpaint_test_info` on the server; that is
the `--path_map` used below. `/workspace/code` was the repo there.

**Number of subjects for the caption.** This counts the diseased test patches and the patients they
come from in the test set's metadata. Its columns are `split`, `label`, `patient_id`.

```bash
python -c "import csv; r=[x for x in csv.DictReader(open('/XXXX-31/XXXX-11/XXXX-1/workspace-2/inpaint_test_info/dataset/hands_fake_disease_nooverlap/XXXX-34')) if x['split']=='test' and x['label']=='1']; print(len(r),'diseased test patches from',len({x['patient_id'] for x in r}),'subjects')"
```

If it prints 562 patches, that subject count is the one the table used. The first `%` lines of
`removal_table_std.tex` (below) give the same count, taken on the pairs all four methods share.

### Models

**Ours = `try9_soft_dice_hopefully_final`, checkpoint `last.pt`**
- Checkpoint: `/XXXX-31/XXXX-11/XXXX-1/workspace-2/experiments/hands_pigrec_try9_soft_dice_hopefully_final/last.pt`.
- Model code: `$REPO/try9/model.py`.
- Training command, from the 2026-12-07 session (run from `$REPO/try9`):

```bash
CUDA_VISIBLE_DEVICES=1 python train.py \
    --data_root  /XXXX-31/XXXX-11/XXXX-1/workspace/dataset/hands_fake_disease\
    --out /XXXX-31/XXXX-11/XXXX-1/workspace-2/experiments/hands_pigrec_try9_soft_dice_hopefully_final \
    --skin_dim 2 --skin_hw 64 --pig_dim 32 --disease_dim 2 --disease_hw 32 \
    --decolour rmmd --lesion_dropout_p 0.0 \
    --w_tcons 0.0 \
    --w_rec 1 --rec_lesion_boost 0.0 \
    --w_pig 0.2 \
    --w_dcon 0.2 --dcon_target dense \
    --w_con 0 --w_tone 0.7 \
    --w_gate 1.2 --gate_dice_mix 0 \
    --inject_ratio 0.25 \
    --unsup_ramp 10 --w_unsup 1 --unlab_ratio 2 --unlab_min_skin 1 \
    --lr 8e-6 --batch_sets 40 --epochs 300 --resume > XXXX-27/XXXX-1/XXXX-18/try9/hands/hands_rmmd_minimal_hopefully_final.txt 2>&1
```

This command is not saved in any repo file: `try9/hands_final.txt` only has `hands_pigrec_try9_soft_dice_rmmd`.

**Baselines.** Inference ran on RunPod (`commands_nooverlap.txt`, steps 3–6). Outputs are under
`/XXXX-31/XXXX-11/XXXX-1/workspace-2/inpaint_test_info/experiments/`:

| Table row | Run name | Script (repo) | Output folder : image column |
|---|---|---|---|
| LaMa (Patch) | `lama_patch_zero` | `inpaint/lama_inpaint_inference.py --data-root <test set> --splits test` | `lama_patch_nooverlap` : `zero_output` |
| LaMa (Whole) | `lama_whole` | `inpaint/lama_whole_hand.py` on the whole-hand composites (`.../lama_whole_hand`), then `inpaint/crop_whole_to_patches.py` back to the patch windows | `lama_whole_hand_patches` : `pseudo_healthy_output` |
| Kandinsky (Whole) | `cgddi_whole` | `inpaint/kadinsky_whole_hand.py` (Kandinsky 2.2) on the composites (`.../cgddi_whole_hand`), then `inpaint/crop_whole_to_patches.py` | `cgddi_whole_hand_patches` : `pseudo_healthy_output` |

The whole-hand composites come from `bioskin/test_set_reconstruction/build_whole_images.py
--patch-feather-px 0 --overlap error` (step 4).

### Inference (Ours)

`try9/rerun_hands_inference.sh`, default `CK=last.pt`, already ran this. It infers three try9 hands
runs (`soft_dice_rmmd`, `soft_dice_hopefully_final`, `soft_dice_hopefully_final_no_tone`) and scores
them into `.../hands_inpainting/comparison_try9_last`.

```bash
CUDA_VISIBLE_DEVICES=0 bash $REPO/try9/rerun_hands_inference.sh
```

The command it runs for Ours:

```bash
cd $REPO/inference
python -u vae_inference.py \
  --ckpt /XXXX-31/XXXX-11/XXXX-1/workspace-2/experiments/hands_pigrec_try9_soft_dice_hopefully_final/last.pt \
  --model_script $REPO/try9/model.py \
  --data-root /XXXX-31/XXXX-11/XXXX-1/workspace-2/inpaint_test_info/dataset/hands_fake_disease_nooverlap \
  --out /XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/hands_inpainting/try9_soft_dice_hopefully_final_last_nooverlap \
  --splits test --batch-size 200 --workers 8 --device auto --seed 42 --resume
```

**Output:** `/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/hands_inpainting/try9_soft_dice_hopefully_final_last_nooverlap`
(`manifest.csv`, `config.json`, and `base_output/`, the pseudo-healthy images).

### Scoring and the exact LaTeX table

```bash
CK=last
H=/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/hands_inpainting
IT=/XXXX-31/XXXX-11/XXXX-1/workspace-2/inpaint_test_info
GX=$IT/experiments
OURS=try9_soft_dice_hopefully_final_$CK
OLD=$H/comparison_try9_$CK
CMP=$H/comparison_try9_${CK}_std

# scores for Ours + the three baselines only; cached scores reused from rerun_hands_inference.sh's comparison
mkdir -p "$CMP/_cache"
for R in $OURS lama_patch_zero lama_whole cgddi_whole; do
  [ -f "$CMP/_cache/$R.json" ] || { [ -f "$OLD/_cache/$R.json" ] && cp "$OLD/_cache/$R.json" "$CMP/_cache/"; }
done
cd $REPO/inference/analysis
CUDA_VISIBLE_DEVICES=0 python -u compare_runs.py \
  --run $OURS=$H/${OURS}_nooverlap \
  --run lama_patch_zero=$GX/lama_patch_nooverlap:zero_output \
  --run lama_whole=$GX/lama_whole_hand_patches:pseudo_healthy_output \
  --run cgddi_whole=$GX/cgddi_whole_hand_patches:pseudo_healthy_output \
  --out "$CMP" --path_map /workspace-global=$IT \
  --splits test --batch_size 256 --workers 16 --swap_pairs 512 --device cuda --seed 42 --resume

# the table
python make_latex_table.py --csv "$CMP/comparison.csv" --std --split test \
  --runs "$OURS=Ours" "lama_patch_zero=LaMa (Patch)" "lama_whole=LaMa (Whole)" "cgddi_whole=cgDDI (Whole)" \
  --out "$CMP/removal_table_std.tex"
```

**Outputs** (in `/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/hands_inpainting/comparison_try9_last_std/`):
- `comparison.csv` and `summary.txt`.
- `per_image/<run>.csv`: one row per image and metric; the tests and the figure use these.
- `removal_table_std.tex`: the table.

What `removal_table_std.tex` contains:
- **The table**, with defaults: metrics LPIPS / L1 / GMSD, inside the lesion and over the whole image;
  one row per method; 3 significant figures.
- **Bold / italics** from pairwise two-sided Wilcoxon signed-rank tests on per-subject mean
  differences, Holm over the 6 pairs, α = 0.05. Details in `inference/analysis/removal_stats.py`.
- **A second table** `tab:removal_sig` with every pairwise test.
- **`%` lines at the top** giving the number of paired references (562) and of subjects (the test's unit).

**From `removal_table_std.tex` to the manuscript table** (hand edits; no number or mark changes):
- `[htbp]` → `[H]`; `\footnotesize` → `\small`; `\tabcolsep` 2pt → 3pt.
- `tabular*{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}` → `\resizebox{\linewidth}{!}{` around
  `tabular{@{}lcccccc@{}}`.
- "cgDDI (Whole)" → "Kandinsky (Whole)".
- The caption replaced.

### Figure PNGs (`fig:inpainting`)

Recorded command, run right after the table in the same shell:

```bash
python -u removal_percentile_figure.py \
  --run $OURS=$H/${OURS}_nooverlap \
  --run lama_patch_zero=$GX/lama_patch_nooverlap:zero_output \
  --run lama_whole=$GX/lama_whole_hand_patches:pseudo_healthy_output \
  --run cgddi_whole=$GX/cgddi_whole_hand_patches:pseudo_healthy_output \
  --labels "Ours" "LaMa (Patch)" "LaMa (Whole)" "cgDDI (Whole)" \
  --per_image_dir "$CMP/per_image" \
  --out "$H/figures/typical_p40_60_$CK" \
  --path_map /workspace-global=$IT \
  --split test --n 40 --seed 0
```

**Output:** `/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/hands_inpainting/figures/typical_p40_60_last/`.
- `01_<pair_id>.png` … `40_<pair_id>.png`: one patch per PNG, showing Input | Healthy reference |
  Ours | LaMa (Patch) | LaMa (Whole) | cgDDI (Whole), with L1 / LPIPS / GMSD inside the lesion under each.
- `selection.txt`: the band and every picked patch with its numbers.

How the patches are picked:
- Patches where Ours' inside-lesion L1 lies between its 40th and 60th percentile.
- At most one per patient.
- Drawn at random with seed 0.

The per-image numbers are the same ones the table uses (`$CMP/per_image`).

**Not recorded:**
- Which of the 40 PNGs went into `figures/MIDL_Figs/inpainting.pdf`.
- How that PDF was assembled. Its caption ("40th–60th percentile of our method's L1 error") matches this command.

---

## Table 2: `tab:factor_swaps` and `fig:factor_swaps`

All recorded: `inference/analysis/factor_analysis_composite/command_factor_swaps_try9_soft_dice_rmmd.sh`
and `try9/experiments2.txt`.

### Data

| What | Path |
|---|---|
| cGVHD patches and split (`XXXX-34`; test = 1049 patches / 9 patients) | `/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease` |
| Unlabeled cGVHD patches (generator training) | `/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_unlabelled_patches/` |

### Model

**try9 `soft_dice_rmmd`, checkpoint `best_auroc.pt` (epoch 250)**
- Checkpoint: `/XXXX-31/XXXX-11/XXXX-1/workspace-2/gvhd_experiments_ablation/try9_soft_dice_rmmd/best_auroc.pt`.
- Model code: `$REPO/try9/model.py`.
- This is the same generator as Table 3.
- Training command (`try9/experiments2.txt`, "MINIMAL 1 BUT IS RMMD BETTER?", run from `$REPO/try9`):

```bash
CUDA_VISIBLE_DEVICES=1 python train.py \
    --data_root /XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease \
    --out /XXXX-31/XXXX-11/XXXX-1/workspace-2/gvhd_experiments_ablation/try9_soft_dice_rmmd \
    --unlabeled_root /XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_unlabelled_patches/ \
    --skin_dim 2 --skin_hw 64 --pig_dim 32 --disease_dim 2 --disease_hw 32 \
    --decolour rmmd --lesion_dropout_p 0.0 \
    --w_tcons 0.0 \
    --w_rec 1 --rec_lesion_boost 0.0 \
    --w_pig 0.2 \
    --w_dcon 0.2 --dcon_target pooled \
    --w_con 0 --w_tone 0.0 \
    --w_gate 1.2 --gate_dice_mix 0 \
    --inject_ratio 0.5 \
    --unsup_ramp 10 --w_unsup 1 --unlab_ratio 2 --unlab_min_skin 1 \
    --lr 8e-6 --batch_sets 32 --epochs 250 --resume > XXXX-27/XXXX-1/XXXX-18/try9/gvhd_1/gvhd_try9_rmmd_minimal_soft_dice.txt 2>&1
```

**Training log:** `$REPO/try9/gvhd_1/gvhd_try9_rmmd_minimal_soft_dice.txt`. It also holds the linear
probe the text cites (`pig_probe_auroc_test` 0.798).

### Inference, swaps and the numbers

One script does it all:

```bash
CUDA_VISIBLE_DEVICES=1 bash $REPO/inference/analysis/factor_analysis_composite/command_factor_swaps_try9_soft_dice_rmmd.sh
```

**1. Inference** on the test split. `--resume`: it skips if complete. The folder was first written by
`try10/command_gvhd_analysis.txt` step 0, with the same command.

```bash
cd $REPO/inference
python -u vae_inference.py --ckpt /XXXX-31/XXXX-11/XXXX-1/workspace-2/gvhd_experiments_ablation/try9_soft_dice_rmmd/best_auroc.pt \
  --model_script $REPO/try9/model.py --data-root /XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease \
  --out XXXX-27/XXXX-1/visuals/try10_gvhd/try9_soft_dice_rmmd/inference \
  --splits test --batch-size 1000 --workers 8 --device auto --seed 42 --resume
```

**2. Factor swaps**, metrics with patient-bootstrap 95% CIs, and the galleries:

```bash
cd $REPO/inference/analysis/factor_analysis_composite
python -u factor_swaps.py --run try9_soft_dice_rmmd=XXXX-27/XXXX-1/visuals/try10_gvhd/try9_soft_dice_rmmd/inference \
  --out XXXX-27/XXXX-1/visuals/factor_swaps_try9_soft_dice_rmmd \
  --splits test --pairs 5000 --min_ita_gap 10 --fig_rows 3 \
  --bands average --average_band 40 60 --rank_by ratio --gallery_n 10 --seed 42 \
  2>&1 | tee XXXX-27/XXXX-1/visuals/factor_swaps_try9_soft_dice_rmmd.log
```

**Outputs** (in `XXXX-27/XXXX-1/visuals/factor_swaps_try9_soft_dice_rmmd/`):
- `summary.txt` and `summary.csv`: the table's numbers. 934 pairs per swap, 9 recipient patients, 227
  diseased recipients.
- `try9_soft_dice_rmmd/pairs_*.csv`
- `try9_soft_dice_rmmd/factor_swaps.png`

### The exact LaTeX table

```bash
cd $REPO/inference/analysis/factor_analysis_composite
python make_swap_table.py --csv XXXX-27/XXXX-1/visuals/factor_swaps_try9_soft_dice_rmmd/summary.csv \
  --run try9_soft_dice_rmmd --out XXXX-27/XXXX-1/visuals/factor_swaps_try9_soft_dice_rmmd/swap_table.tex
```

**Columns:**
- Pigmentation Ratio = `<swap>__F_pig`
- Texture Ratio = `<swap>__F_tex`
- Visible Dice = `<swap>__vis_dice`

Each has `__ci_lo` / `__ci_hi`; rows are swaps `pig`, `texture`, `disease`.

**From `swap_table.tex` to the manuscript table** (hand edits; the values are the same, rounded):
- Values to 2 decimals (the script prints 3; `summary.txt` prints 2).
- Gray `\cellcolor` shading removed, and ↑ / ↓ put after each cell:
  - ↑ on the swapped factor's own ratio and on every Visible Dice cell;
  - ↓ on the other ratios.
- `\resizebox{\linewidth}` → `0.8\linewidth`; `[htbp]` → `[H]`.
- Label `tab:try9_soft_dice_rmmd_factor_swaps` → `tab:factor_swaps`.
- New caption.

Check: the pigmentation row is 0.84 [0.76, 0.89] / 0.16 [0.15, 0.17] / 0.77 [0.67, 0.88], the same as
`summary.txt`.

### Figure PNGs (`fig:factor_swaps`)

Written by step 2 above. **Folder:** `XXXX-27/XXXX-1/visuals/factor_swaps_try9_soft_dice_rmmd/try9_soft_dice_rmmd/`.

| Panel | Folder | Picked by |
|---|---|---|
| a. Pigmentation swap | `gallery_pig_swap/average_01.png` … `average_10.png` | 40th–60th percentile of the pigmentation ratio |
| b. Texture swap | `gallery_texture_swap/average_*.png` | 40th–60th percentile of the texture ratio |
| c. Disease swap (+ ΔE map, black where ΔE < 2.3) | `gallery_disease_swap/average_*.png` | 40th–60th percentile of visible Dice |

- Each gallery has a `gallery.csv` with the pair, its rank value, its percentile and every metric.
- `--seed 42` gives the same examples every run.
- The disease galleries were later redrawn with the same panel size and spacing as the other two.
  Same pairs, same numbers:

```bash
cd $REPO/inference/analysis/factor_analysis_composite
CUDA_VISIBLE_DEVICES=1 python -u factor_swaps.py --run try9_soft_dice_rmmd=XXXX-27/XXXX-1/visuals/try10_gvhd/try9_soft_dice_rmmd/inference \
  --out XXXX-27/XXXX-1/visuals/factor_swaps_try9_soft_dice_rmmd --splits test --redraw_galleries
```

**Not recorded:** which `average_*.png` went into `figures/MIDL_Figs/swaps.pdf`, and how that PDF was assembled.

---

## Table 3: `tab:fst_stratified` (cGVHD AUROC and Dice by FST)

### Data and fixed inputs

| What | Path |
|---|---|
| cGVHD patches and split (train 4240 / 39 patients, val 790 / 8, test 1049 / 9) | `/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease`, `.../XXXX-34` |
| Unlabeled cGVHD patches (SCCI-unlab training) | `/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_unlabelled_patches` |
| Random-sampling source list (848 training patches) | `/XXXX-31/XXXX-11/XXXX-5/scci/gvhd_aug20_rel.csv` |
| Original SCCI experiment and latents (read-only) | `/XXXX-31/XXXX-11/XXXX-5/comparison_midl/scci_gvhd/experiment`, `.../gvhd_latents/latents` |
| SCCI code, env, config template (read-only) | `XXXX-27/XXXX-5/code/disentangle-skin-colour`, `XXXX-27/XXXX-5/conda/envs/scci/bin/python`, `XXXX-27/XXXX-5/skin_init_2/gvhd_augment20_s2.yaml` |

### Models

| Role | Path |
|---|---|
| Ours (P and PTD swaps) | `/XXXX-31/XXXX-11/XXXX-1/workspace-2/gvhd_experiments_ablation/try9_soft_dice_rmmd/best_auroc.pt`, code `$REPO/try9/model.py` (the Table 2 model; training command above) |
| SCCI (P), retrained on labeled + unlabeled patches | `/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/scci_unlab/experiment/gvhd_scci_unlab/model/latest.pt`; donor latents `.../scci_unlab/experiment/gvhd_latents_unlab/latents`; configs `.../scci_unlab/{train,latents}.yaml` |
| ResNet-18 classifier (one per arm) | `$OUT/<arm>/resnet/`: `aug_pipeline/train_resnet.py --size 256 --epochs 20 --batch_size 32 --lr 1e-4 --workers 4 --seed 42`, best validation AUROC |
| nnU-Net 2d segmenter (one per arm, fold 0) | `$OUT/<arm>/nnUNet/results/Dataset600_GVHD/nnUNetTrainer_<NN_EPOCHS>epochs__nnUNetPlans__2d/fold_0/` |

Here `OUT=/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/gvhd_augmentation`.

### Arms (one folder each in `$OUT`)

| Table row | Arm folder |
|---|---|
| No Augmentation | `$OUT/none` |
| Balanced: Duplication | `$OUT/dup_balanced` |
| Balanced: SCCI (P) | `$OUT/scci_unlab_balanced_anylabel` |
| Balanced: Ours (P) | `$OUT/try9_soft_dice_rmmd_balanced_anylabel` |
| Balanced: Ours (PTD) | `$OUT/try9_soft_dice_rmmd_balanced_anylabel_ptd` |
| Random: SCCI (P) | `$OUT/scci_unlab_random` |
| Random: Ours (P) | `$OUT/try9_soft_dice_rmmd_random` |
| Random: Ours (PTD) | `$OUT/try9_soft_dice_rmmd_random_ptd` |

Inside each arm folder (`aug_pipeline/lib.sh`):
- **Synthetic patches:** `aug/aug_list.csv` and `aug/` (848 patches, training split only).
- **ResNet:** `resnet_data/` is the training set built by `build_data.py`. `resnet/` holds
  `metrics.json`, `test_predictions.csv` (per-patch `prob_erythema`, used for AUROC) and `val_predictions.csv`.
- **nnU-Net:** raw / preprocessed / results under `nnUNet/`; `preds/` holds the test predictions.
- **Dice:** `dice.json`, per-patch Dice on the 342 erythema test patches, from `eval_dice.py`.
- **Generator record:** `generator.txt`, the checkpoint and checksum that made the arm.
- **Logs:** `$OUT/logs/<arm>.log`.

Sampling plans (shared by SCCI and Ours): `$OUT/plans/<strategy>/{plan.csv,pools/}`.
Run settings: `$OUT/settings.txt`.

### Commands that made the arms

**Recorded** (`final_paper/launch.sh`):
- `aug` job: `bash aug_pipeline/run.sh $OUT <try10 and try7 runs>`. Made `none`, `dup_balanced`
  and the plans; the try10/try7 arms aren't in the table.
- `scci_unlab` job: `bash aug_pipeline/run_scci_unlab.sh $OUT /XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/scci_unlab`.
- Each job's start line, with its command, is in `/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/logs/<job>.log`.

**Not recorded:** the commands that made the four try9 arms. Most likely, from the scripts' usage lines:

```bash
cd $REPO
OUT=/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/gvhd_augmentation
TRY9=/XXXX-31/XXXX-11/XXXX-1/workspace-2/gvhd_experiments_ablation/try9_soft_dice_rmmd
CUDA_VISIBLE_DEVICES=<gpus> bash aug_pipeline/run.sh $OUT $TRY9                                      # try9_soft_dice_rmmd_{random,balanced,balanced_anylabel}
CUDA_VISIBLE_DEVICES=<gpus> STRATS="balanced_anylabel_ptd random_ptd" bash aug_pipeline/run_swaps.sh $OUT $TRY9   # the two _ptd arms
```

Both read `ROOT`, `METADATA`, `FRAC` (0.2), `NN_EPOCHS`, `SOURCE_LIST` and `SCCI_LATENTS` from, or
check them against, `$OUT/settings.txt`. To confirm what actually ran:

```bash
grep -h "===== " /XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/logs/*.log
for A in try9_soft_dice_rmmd_balanced_anylabel try9_soft_dice_rmmd_random try9_soft_dice_rmmd_balanced_anylabel_ptd try9_soft_dice_rmmd_random_ptd; do
  echo "== $A"; cat $OUT/$A/generator.txt; head -3 $OUT/logs/$A.log; done
cat $OUT/settings.txt /XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/scci_unlab/train.yaml
```

### Statistics and the exact LaTeX table

```bash
cd $REPO
OUT=/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/gvhd_augmentation
python -u aug_pipeline/stats.py --out $OUT --metadata /XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease/XXXX-34 \
  --root /XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease --n_boot 10000
OUT=$OUT bash final_paper/fst_table.sh
```

**What each step does:**
- **`stats.py`** writes `$OUT/stats.json` and `stats.md`: every arm vs `none`, as a paired, stratified
  patch bootstrap (10,000 resamples), with patient-cluster and leave-one-patient-out sensitivity checks.
- **`fst_table.sh`** runs `quick_ci.py $OUT --tex $OUT/fst_table.tex --txt $OUT/key_improvements.txt
  --csv $OUT/table_pvalues.csv`.

**How the cells are computed:**
- **Value:** the full test set.
- **± SD:** over the same 10,000 resamples.
- **Bold / underline:** significantly higher / lower than No Aug. (unadjusted two-sided p < 0.05).
- **Skin-tone bins:** patient-level; the patient's median healthy-patch ITA > 28° is I–III.
- **Every cell's p** is in `table_pvalues.csv`.

**From `fst_table.tex` to the manuscript table.** `quick_ci.py` writes two tables:
- `tab:fst_stratified`: AUROC Overall / I–III / IV–VI and Dice Overall.
- `tab:dice_stratified`: Dice Overall / I–III / IV–VI, with the methods as columns.

The manuscript's 6-column table was put together by hand:
1. AUROC columns: from `tab:fst_stratified`, as written.
2. Dice columns (Overall, I–III, IV–VI): the Dice cells of each method, from `tab:dice_stratified`
   (that method's column there). Dice Overall is the same in both tables.
3. Header: `\textbf{Augmentation}` → `\textbf{\smash{\shortstack[l]{Augmentation\\Strategy}}}`;
   `\multicolumn{4}` → AUROC 3 + Dice 3 with `\cmidrule(lr){2-4}\cmidrule(lr){5-7}`.
4. Row labels:
   - "No Aug." → "No Augmentation".
   - "Balanced augmentation" / "Random augmentation" → "Balanced (+20\%)" / "Random (+20\%)".
5. Balanced rows reordered to Duplication, SCCI (P), Ours (P), Ours (PTD); the script's order is
   Duplication, Ours (P), SCCI (P), Ours (PTD).
6. `\textwidth` table kept; caption removed (separate in the manuscript).

All numbers and marks are the script's.

**One arm vs No Augmentation:** `python final_paper/arm_vs_none.py --arm <arm>`. Same test; also writes
`$OUT/<arm>_vs_none.csv`.

### Figures

No manuscript figure is drawn from these arms. The problem figure (`fig:problem`) uses
`final_paper/figure_examples.py` (`--parts resnet …`). It reads the No Aug. arm's ResNet
predictions (`--arm none`) from this output.

---

## All model and inference paths (try9)

| What | Path |
|---|---|
| **Table 1** Ours checkpoint | `/XXXX-31/XXXX-11/XXXX-1/workspace-2/experiments/hands_pigrec_try9_soft_dice_hopefully_final/last.pt` |
| Table 1 Ours inference | `/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/hands_inpainting/try9_soft_dice_hopefully_final_last_nooverlap` |
| Table 1 baselines | `/XXXX-31/XXXX-11/XXXX-1/workspace-2/inpaint_test_info/experiments/{lama_patch_nooverlap,lama_whole_hand_patches,cgddi_whole_hand_patches}` |
| Table 1 scores, table | `/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/hands_inpainting/comparison_try9_last_std/` (`comparison.csv`, `per_image/`, `removal_table_std.tex`) |
| Table 1 all try9 hands rows (rmmd, hopefully_final, _no_tone) | `/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/hands_inpainting/comparison_try9_last/` |
| Table 1 figure PNGs | `/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/hands_inpainting/figures/typical_p40_60_last/` |
| **Tables 2 and 3** generator checkpoint | `/XXXX-31/XXXX-11/XXXX-1/workspace-2/gvhd_experiments_ablation/try9_soft_dice_rmmd/best_auroc.pt` |
| Table 2 inference (test split) | `XXXX-27/XXXX-1/visuals/try10_gvhd/try9_soft_dice_rmmd/inference` |
| Table 2 swaps, numbers, table | `XXXX-27/XXXX-1/visuals/factor_swaps_try9_soft_dice_rmmd/` (`summary.{txt,csv}`) |
| Table 2 figure PNGs | `XXXX-27/XXXX-1/visuals/factor_swaps_try9_soft_dice_rmmd/try9_soft_dice_rmmd/gallery_{pig,texture,disease}_swap/` |
| **Table 3** arms, stats, tables | `/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/gvhd_augmentation/` (`<arm>/`, `stats.{json,md}`, `fst_table.tex`, `table_pvalues.csv`) |
| Table 3 SCCI-unlab model and latents | `/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/scci_unlab/experiment/{gvhd_scci_unlab,gvhd_latents_unlab}/` |
| Launch logs | `/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/logs/` |

## Not recorded (left open)

1. **Table 1 and Table 2 figure PDFs** (`MIDL_Figs/inpainting.pdf`, `MIDL_Figs/swaps.pdf`): which of the
   gallery PNGs were used, and how they were assembled.
2. **Table 3:** the commands that made the four try9 arms. Check with the log / `generator.txt` commands
   in Table 3.
3. **Table 3 settings actually used:** `NN_EPOCHS` (`$OUT/settings.txt`) and SCCI-unlab epochs / batch
   (`scci_unlab/train.yaml`; script defaults 50 / 32).


## GVHD augmentation stats

in and out lesion a* diff: 
/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/gvhd_augmentation/aug_distribution/report.md, including comparing between for auroc


# QUICK RUN:

## TABLE 1: /XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/hands_inpainting/comparison_try9_last_std/removal_table_std.tex

source XXXX-27/XXXX-1/XXXX-30/bin/activate
cd XXXX-27/XXXX-1/XXXX-18/inference/analysis
CMP=/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/hands_inpainting/comparison_try9_last_std
python make_latex_table.py --csv $CMP/comparison.csv --std --split test \
  --runs "try9_soft_dice_hopefully_final_last=Ours" "lama_patch_zero=LaMa (Patch)" "lama_whole=LaMa (Whole)" "cgddi_whole=cgDDI (Whole)" \
  --out $CMP/removal_table_std.tex
 

## TABLE 3 (bootstrapping,so std changes slightly) /XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/gvhd_augmentation/fst_table.tex
source XXXX-27/XXXX-1/XXXX-30/bin/activate
cd XXXX-27/XXXX-1/XXXX-18
OUT=/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/gvhd_augmentation
OUT=$OUT bash final_paper/fst_table.sh
python -u aug_pipeline/stats.py --out $OUT --metadata /XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease/XXXX-34 --root /XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease --n_boot 10000


# TABLE 2:
cat XXXX-27/XXXX-1/visuals/factor_swaps_try9_soft_dice_rmmd/summary.txt