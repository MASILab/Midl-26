# Skin-tone augmentation study (GVHD erythema): experiments and sampling

## Run

```bash
CUDA_VISIBLE_DEVICES=1 bash aug_pipeline/run.sh OUT_DIR MODEL_RUN [MODEL_RUN ...]
```

`MODEL_RUN` = a trained run directory with `best_auroc.pt`, given as `PATH` or
`tryN=PATH`. Its model code is `<repo>/tryN/model.py`: N from `tryN=` if given, else from
the last `tryN` in the path (the script stops if there is none, e.g. try7 runs under
`gvhd_experiments/` need `try7=PATH`). try7, try9 and try10 share the
`encode`/`decode` interface used here. Arms are named `tryN_<run dir name>_<strategy>`
(`<run>_<strategy>` below). Everything is
written under `OUT_DIR`; XXXX-5's code, envs, checkpoints and lists are only read.

Plans are made first (CPU, once per strategy). Then every arm (section 5) is one job
on one GPU from `CUDA_VISIBLE_DEVICES` (nvidia-smi numbering). A new arm starts on a
GPU when that GPU runs fewer than `JOBS_PER_GPU` of our arms (default 2) **and** has at
least `MIN_FREE_GB` free (default 12); after each launch the scheduler waits
`LAUNCH_GAP` seconds (default 120) so the new job's memory is visible before the next
check. Per-arm log: `OUT_DIR/logs/<arm>.log`. A failed arm does not stop the others;
the script lists failed arms at the end and exits 1.

**Re-running and adding models.** Re-running with the same `OUT_DIR` skips every arm
that already has results (`dice.json` + `resnet/metrics.json`) and every finished step
of the others; an interrupted nnU-Net training continues from its last checkpoint. To
add a model later, run with just the new `MODEL_RUN`: the baselines, SCCI arms and earlier
model arms are skipped, and `breakdown.md` / `stats.md` cover every arm with results in `OUT_DIR`.
Two guards keep reused results comparable:
- `OUT_DIR/settings.txt` stores `FRAC`, `NN_EPOCHS`, `ROOT`, `METADATA`, the random
  source list and the SCCI latents. If any differ, the script stops (use a new `OUT_DIR`).
- `OUT_DIR/<arm>/generator.txt` stores which generator made the arm (for a model:
  checkpoint path + checksum). A different run with the same `<parent>_<name>`, or a
  retrained checkpoint, is reported as an error instead of being skipped or overwritten.

Other defaults (env vars): `FRAC=0.2`, `NN_EPOCHS=100`,
`ROOT=/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease`, `METADATA=$ROOT/XXXX-34`,
`GEN_PY` = `XXXX-30` python, `NNENV` = XXXX-5's nnunet env.

| file | role |
|---|---|
| `run.sh` | runs every arm, then the breakdown and the statistics |
| `lib.sh` | one arm's steps and the GPU scheduler, shared by `run.sh` and `run_blend.sh` |
| `run_blend.sh`, `blend.py` | blend-strength study (section 5b) |
| `plan.py` | sampling: which synthetic patches to make (training split only) |
| `generate.py` | makes them: your model, SCCI, or real duplicates |
| `build_data.py` | ResNet `XXXX-34` and nnU-Net raw dataset for an arm |
| `train_resnet.py` | XXXX-5's calibrated ResNet18 trainer, unchanged |
| `eval_dice.py` | XXXX-5's Dice scorer (only change: `--root` argument) |
| `breakdown.py` | test-set AUROC / Dice by Fitzpatrick bin, with CIs |
| `stats.py` | paired arm comparisons: CIs and p-values of differences, sensitivity analyses |

Outputs: `OUT_DIR/plans/<strategy>/{plan.csv, pools/}`,
`OUT_DIR/<arm>/{aug/aug_list.csv, resnet/metrics.json, resnet/test_predictions.csv, dice.json}`,
`OUT_DIR/breakdown.{md,json}`, `OUT_DIR/stats.{md,json}`.

## 1. Data and skin-tone groups

Split from `XXXX-34` (patient-level, unchanged): train 4240 patches / 39
patients, val 790 / 8, test 1049 / 9.

ITA categories (Chardon et al. 1991; Del Bino & Bernerd 2013): very light > 55°,
light 41–55°, intermediate 28–41°, tan 10–28°, brown −30–10°, dark < −30°, used as
proxies for Fitzpatrick I–VI. Two groups: **light = ITA > 28° (I–III), dark = ITA ≤ 28°
(IV–VI)**. 28° is the published intermediate/tan boundary (the 26° in XXXX-5's older
`fitz_stratify.py` is not a published boundary).

A patient's group = median ITA of the patient's healthy patches (all patches if none
are healthy), because erythema lowers ITA. Training split:

| group | healthy | diseased | P(diseased \| group) |
|---|---:|---:|---:|
| light | 1402 | 458 | 0.246 |
| dark | 2087 | 293 | 0.123 |

Dark skin is the majority of patches but half as likely to be diseased: tone and
label are correlated, which lets a classifier use "dark skin → healthy" as a
shortcut (Geirhos et al. 2020).

## 2. Sampling (`plan.py`)

Uses training patches only. Budget B = round(0.2 × 4240) = **848** synthetic patches
for every arm. Seed 0. One plan per strategy, written once to `OUT_DIR/plans/` and
used by **every** generator, so SCCI and your models get the same source images,
cells and donor pools. (Donor = the image whose skin colour is transferred.)

**random**: sources = the 848-image list used by all earlier 20% arms
(`/XXXX-31/XXXX-11/XXXX-5/scci/gvhd_aug20_rel.csv`); donor drawn uniformly from all
training patches.

**balanced** (proposed): move the training set toward the reweighing target of
Kamiran & Calders (2012), P\*(g, y) = P(g) · P(y): tone independent of label, with the
tone mix and the disease rate unchanged. Patches can only be added, so cell (g, y)
gets extra(g, y) = max(0, M · P(g) P(y) − n(g, y)), with M found by bisection so the
extras sum to 848 (largest-remainder rounding). No parameter is tuned. Result:

| cell | real | added | (real + added) / target share |
|---|---:|---:|---:|
| dark / diseased | 293 | 206 | 5019 |
| dark / healthy | 2087 | 232 | 5021 |
| light / healthy | 1402 | 410 | 5020 |
| light / diseased | 458 | 0 | 5895 (already above target) |

P(diseased | light) 0.246 → 0.202; P(diseased | dark) 0.123 → 0.177.
A synthetic patch for cell (g, y): source = a label-y training patch from the
**other** tone group (with a lesion mask if diseased), drawn without replacement;
donor = drawn uniformly from the label-y patches of group g (pool `g_y`).

**balanced_anylabel**: same cells and sources; donor pool = all patches of group g
(either label). Tests whether the donor must share the label.

**dup_balanced**: same cell counts; each synthetic patch is a duplicate of a real
patch of that cell (drawn with replacement). No generator: tests sampling alone
(upsampling, Idrissi et al. 2022).

All donor pools are restricted to images that have an SCCI latent
(`gvhd_latents/latents/fnames.txt`), for every method alike; `plan.py` prints how
many training patches that keeps.

## 3. Generators (`generate.py`)

**Your model** (`--model_dir`): x' = D(T_src, P_donor, μ_src). Texture T and disease
code μ come from the source, pigmentation P from the plan's donor, so the source's
lesion mask stays valid.

**SCCI** (`--scci`): run exactly as XXXX-5 ran it in `run_scci_seeds.sh`: their code
(`disentangle-skin-colour/main_augmenting_dataset.py`), scci env, checkpoint
(`gvhd_scci/model/latest.pt`), config (`gvhd_augment20_s2.yaml`), donor latents,
`--sampling-mode direct -r 1`. Only two config lines change: the source list path and
the log name. SCCI cannot take a donor per image; for each source it draws a donor
uniformly from the pool file (`DirectSampler.sample`). So it runs once per donor pool,
with that pool's sources and `--csv-file-list` = the plan's pool. **Same sources, same
pool, same uniform draw as your model; only the random draws differ.** SCCI logs go
to `OUT_DIR/<arm>/aug/scci/<pool>/`.

**Duplicates** (dup_balanced): the real image is reused.

`aug_list.csv` records ITA of source and output. The log prints how this ITA agrees
with the metadata ITA, and the mean ITA per cell for source, output and donor pool.

## 4. Downstream training: identical for every arm

- **Classification:** ResNet18 (ImageNet init), all real patches plus the 848
  synthetic patches as training rows. 256 px, 20 epochs, batch 32, lr 1e-4, seed 42.
  Checkpoint by validation AUROC, Platt calibration on validation.
- **Segmentation:** nnU-Net v2 2D, fold 0 = the metadata patient split, 100 epochs
  (`nnUNetTrainer_100epochs`). Trained on the erythema patches with a mask (751 train,
  127 val) plus the arm's synthetic diseased patches (their source masks). Predicted
  without TTA on the 342 test erythema patches. Dice via `eval_dice.py`.

Nothing is selected or tuned on the test set: sampling uses training data,
checkpoints use validation data, and the test set is read only by `breakdown.py` and
`stats.py`, after all training.

## 5. Experiments (`run.sh`)

| sampling | SCCI | your model (per `MODEL_RUN`) | duplicates | none |
|---|---|---|---|---|
| none | | | | `none` |
| random | `scci_random` | `<run>_random` | | |
| balanced | `scci_balanced` | `<run>_balanced` (**proposed**) | `dup_balanced` | |
| balanced_anylabel | `scci_balanced_anylabel` | `<run>_balanced_anylabel` | | |

- Across a row: generator effect (SCCI vs yours), same sampling.
- Down a column: sampling effect, same generator.
- `balanced` vs `dup_balanced`: new appearances vs repeated real patches, same counts.
- `balanced` vs `balanced_anylabel`: same-label donor.

Earlier try arms took the donor from the previous image in a batch of 8. Here every
donor is drawn uniformly from the pool (the rule SCCI uses), and nnU-Net trains for
100 epochs, so results are not directly comparable with the earlier 250-epoch numbers.

## 5c. Texture and disease swaps (`run_swaps.sh`; your model only)

Two arms with `balanced_anylabel`'s cells and counts (dark/diseased +206, dark/healthy
+232, light/healthy +410), donor restriction, generation, training and evaluation, but
each synthetic patch swaps one factor (`plan.py`, column `mode`; SCCI cannot swap T or μ):

| arm | erythema cell (+206) | healthy cells (+232, +410) | P and T donors |
|---|---|---|---|
| `<run>_balanced_anylabel` (run.sh) | pig | pig | group g, any label |
| `<run>_balanced_anylabel_ptd` | pig / tex / dis, thirds | pig / tex, halves | group g, any label |
| `<run>_balanced_healthy_pt` | pig / tex, halves | pig / tex, halves | group g, healthy |
| `<run>_balanced_anylabel_pt` | pig / tex, halves | pig / tex, halves | group g, any label |

pig = D(T_src, P_donor, μ_src), source from the other tone group (as balanced_anylabel);
tex = D(T_donor, P_src, μ_src), source from group g, label and mask = the source's;
dis = D(T_src, P_src, μ_donor), healthy group-g source + an erythema patch's μ (any
group), label erythema, mask = that patch's mask. Every source at most once; a texture
donor is never the source itself. stats.py compares each arm with
`<run>_balanced_anylabel`, and `_ptd` with `_healthy_pt`.

`<run>_random_ptd` and `<run>_random_healthy_pt` apply the same mixes to `random`'s
sources (`SOURCE_LIST`), split per source cell (erythema rows thirds pig/tex/dis or
halves pig/tex; healthy rows halves pig/tex), with P and T donors from any tone group
(ptd: any label; pt: healthy). A dis row replaces its listed erythema source by a
random healthy patch of the same tone group, so tone and label counts equal `random`'s.
stats.py compares them with `<run>_random`, with each other, and with their balanced
counterparts. `STRATS="..." bash run_swaps.sh ...` picks the arms (default: the two v2 arms and `balanced_anylabel_pt`).

**v2 arms** (`<run>_balanced_anylabel_ptd_v2`, `<run>_balanced_anylabel_pt_v2`). In v1 the
dark-erythema cell got fewer light-lesion-on-dark-skin patches (206 → 69 or 103), and tex rows
re-textured dark lesions (lesion visibility unchecked). v2 keeps every one of the 206 dark-erythema patches carrying a lesion
from a light-skin erythema patch, and the swaps only change the dark skin it lands on:

| arm | dark erythema (+206) | healthy cells (+232, +410) | P donors | T donors |
|---|---|---|---|---|
| `_ptd_v2` | pig / pigtex / dis, thirds | pig / tex, halves | group g, any label | group g, any label |
| `_pt_v2` | pig / pigtex, halves | pig / tex, halves | group g, any label | group g, any label |

pigtex = D(T_tdonor, P_donor, μ_src) on a light erythema source (plan column
`tex_donor_image`); dis (v2) = D(T_src, P_src, μ_donor) with a dark healthy source and
μ_donor from a light-group erythema patch. generate.py logs lesion redness (a* inside
minus outside the mask, `a_lesion_aug` / `a_lesion_source` in aug_list.csv) per cell and
mode; nothing is filtered on it. Seed 42 alone is noisy (two IV–VI erythema test
patients): `resnet_seeds.sh` trains extra ResNet seeds on built arms and
`final_paper/seed_summary.py` reports per-seed and mean ± SD AUROC on val and test.

## 5b. Blend strength (`run_blend.sh`, `blend.py`; balanced sampling only)

```bash
F="scci try10_soft_dice_rmmd_dis_grad try7_tcons_lesion_pooled_dis"
CUDA_VISIBLE_DEVICES=1,2 LINK="$(for g in $F; do printf '%s_balanced_anylabel ' $g; done)" \
  bash aug_pipeline/run_blend.sh OUT_BLEND MAIN_OUT $(for g in $F; do printf '%s_balanced ' $g; done)
```
(`final_paper/launch.sh blend` runs exactly this.) `OUT_BLEND` then holds the final comparison:
`none`, the three generators with `balanced` and `balanced_anylabel` (links to `MAIN_OUT`,
`LINK` = linked for the tables only), and the 9 blended arms `<gen>_balanced_blend<λ>`.

Each synthetic patch of a main-study arm is blended toward its source with one global
strength λ, the same for every patch and every generator:

    x_λ = x_src + λ · (x_full − x_src)      (clipped to [0, 1]; λ = 1 is the full swap)

- `x_full` is the patch `run.sh` already made for that arm (`MAIN_OUT/<arm>/aug/aug_list.csv`,
  read only), so every λ and every generator share the same sources, donors, cells,
  masks and full swaps. `blend.py` reads only the two images (both via `generate.load`,
  RGB, 256 × 256), so SCCI and model patches go through identical code. No per-patch λ:
  a λ chosen from each patch's colour difference would depend on the generator.
- λ = 1 is the main-study arm itself: it and `none` are linked into `OUT_BLEND`
  (symlinks, read only), not retrained. Only `<arm>_blend<λ>` arms are trained, with the
  recipe of section 4 (`lib.sh`) and `ROOT`, `METADATA`, `NN_EPOCHS` read from
  `MAIN_OUT/settings.txt`. `LAMS` (default `0.25 0.5 0.75`) sets the λ values.
- **Choose λ on validation:** `status.py` prints validation ResNet AUROC and nnU-Net
  Dice per arm; read the test tables only for the chosen λ (or report every λ).
  Validation also picks the ResNet checkpoint and calibration, equally for every arm.
- Blending moves a patch only part of the way to the donor's colour, so a patch meant
  for a dark cell may land at ITA > 28. `blend.py` logs, per cell, the share of patches
  whose own ITA is in the cell's tone group, for the full swap and the blend
  (`logs/<arm>.log`); report it with the results.
- `stats.md` adds two comparisons: `blend vs full swap` (same generator) and
  `generator (same lambda)` (your model vs SCCI at the same λ).
- Scheduling as in `run.sh`; by default every arm starts at once (`JOBS_PER_GPU` = arms
  per GPU, at most 8) as long as `MIN_FREE_GB` is free. All GPUs are compute-bound by
  then, so more jobs per GPU mainly avoid idle GPUs, not speed each job up. Each nnU-Net job
  also starts `nnUNet_n_proc_DA` augmentation workers (nnU-Net default 12); with many
  jobs on few CPU cores, set it lower (it changes speed, not the training).

## 6. Evaluation (`breakdown.py`, test set only)

Metrics for every arm: AUROC/AUPRC (ResNet, 1049 test patches, 342 positive) and mean
per-patch Dice plus patient-micro Dice (nnU-Net, 342 erythema patches). Each is
reported overall, for F1–3 vs F4–6, and per Fitzpatrick bin, at two levels:
patch-level (the patch's own ITA) and patient-level (median ITA of the patient's
healthy test patches). 95% CIs: percentile bootstrap over patches, 1000 resamples,
`default_rng(0)` per CI. On every quantity checked (test patients, factor-model
AUROCs and CIs at both levels, patient-level Dice) this matches XXXX-5's
`ita_fitzpatrick_breakdown` exactly. Primary outcome: dark group (F4–6) at patient level, with the light group
and overall reported alongside.

## 6b. Statistical comparisons (`stats.py`, test set only)

All arms are scored on the same test patches, so two arms are compared **paired**:
Δ = metric(A) − metric(B), for AUROC (1049 patches) and mean per-patch Dice (342
erythema patches); overall, F1–3, F4–6, and the gap F1–3 − F4–6 (Δ < 0: A has the
smaller gap); patient-level bins (primary) and patch-level bins.

Contrasts, each only when both arms have results: every arm vs `none`; generator
(`<model>_S` vs `scci_S`, same sampling S); `X_balanced` vs `X_random`; `X_balanced` vs
`X_balanced_anylabel` (donor label); `X_balanced` vs `dup_balanced` (X = SCCI and each
model). Fixed before any results were seen.

- **Primary test: paired bootstrap over test patches** (Efron & Tibshirani 1993; the
  bootstrap AUROC comparison of pROC, Robin et al. 2011). Each resample is applied to
  both arms; patches are resampled within each tone group; 10 000 resamples,
  `default_rng(0)`. 95% CI = percentile interval of Δ\*. Two-sided
  p = 2 · min(#(Δ\* ≤ 0) + 1, #(Δ\* ≥ 0) + 1) / (B + 1), the smallest α whose percentile
  interval excludes 0, with the +1 of Davison & Hinkley (1997). **Holm** (1979) adjusts
  over all contrasts in one table (same metric, subgroup and binning).
- **Sensitivity 1: patient cluster bootstrap** (Field & Welsh 2007). Resamples test
  patients (within tone group) and keeps all their patches. Patches of one patient
  are correlated, so the patch bootstrap is optimistic; this one is the honest
  version, but with 4–5 test patients per group it can only produce a few dozen
  distinct resamples, so its CIs and p-values are coarse.
- **Sensitivity 2: leave-one-patient-out.** Δ is recomputed with each test patient
  removed; the table gives its range and how many removals flip its sign (or leave
  it undefined). A result that one patient can flip is not robust.

Point estimates equal the `breakdown.md` values (checked). An arm compared with an
identical copy gives Δ = 0, CI [0, 0], p = 1 (checked). These analyses cover
test-sample variability only, not training randomness (one seed per arm).

## 7. Caveats

- ITA categories are a colour proxy, not a clinical Fitzpatrick assessment.
- Test set: 3 diseased light and 2 diseased dark patients; one seed per arm. Earlier
  nnU-Net replicates varied by about 0.005 Dice.
- The 20% budget halves the tone–label gap but cannot close it by adding patches only.
- Dark/diseased donors come from 10 training patients, so donor pigmentation repeats.
- nnU-Net only sees synthetic diseased patches (206 in balanced arms); healthy
  additions affect the ResNet only.

## References

- Chardon A, Cretois I, Hourseau C. Skin colour typology and suntanning pathways. *Int J Cosmet Sci* 1991;13:191–208.
- Del Bino S, Bernerd F. Variations in skin colour and the biological consequences of ultraviolet radiation exposure. *Br J Dermatol* 2013;169(Suppl 3):33–40.
- Kamiran F, Calders T. Data preprocessing techniques for classification without discrimination. *Knowl Inf Syst* 2012;33:1–33.
- Idrissi BY, Arjovsky M, Pezeshki M, Lopez-Paz D. Simple data balancing achieves competitive worst-group-accuracy. *CLeaR* 2022.
- Geirhos R, et al. Shortcut learning in deep neural networks. *Nat Mach Intell* 2020;2:665–673.
- Efron B, Tibshirani RJ. *An Introduction to the Bootstrap.* Chapman & Hall, 1993.
- Davison AC, Hinkley DV. *Bootstrap Methods and their Application.* Cambridge University Press, 1997.
- Robin X, et al. pROC: an open-source package for R and S+ to analyze and compare ROC curves. *BMC Bioinformatics* 2011;12:77.
- Holm S. A simple sequentially rejective multiple test procedure. *Scand J Stat* 1979;6:65–70.
- Field CA, Welsh AH. Bootstrapping clustered data. *J R Stat Soc B* 2007;69:369–390.
