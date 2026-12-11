# How the old table (`tab:fst_stratified`) was made

The old table compares three rows: no augmentation, SCCI, and "Ours" (try10
`soft_dice_rmmd_dis_grad`). All of it was run by XXXX-5 and is read only. The code is under
`other_study_code/` (copy the rest with `bash final_paper/copy_old_code.sh` on XXXX-9).
The results are in `/XXXX-31/XXXX-11/XXXX-5/comparison_midl/`, with local copies in
`other_study_code/XXXX-31/XXXX-11/XXXX-5/comparison_midl/`.

**Short answer:** this is ordinary random sampling, the same design as our `random`
arms, with no blending. Nothing in it leaks test data. Two things to know:

1. "Ours" was chosen out of five generators by **test** AUROC.
2. Every row is a single training run, and run-to-run noise is about as large as the
   differences between rows.

When we rerun the same design, try10 gives the same number. The baseline and SCCI move by
about seed noise (section 3).

## 1. Pipeline

| Step | Old table | Where |
|---|---|---|
| Data | `256_patches_more_disease`, patient-level split: train 4240 patches / 39 patients, val 790 / 8, test 1049 / 9 (342 erythema) | `disease_resnet_*_256.log` |
| Which patches get augmented | 848 training patches (20%), a fixed list: `/XXXX-31/XXXX-11/XXXX-5/scci/gvhd_aug20_rel.csv`. Same list for SCCI and try10. Each synthetic patch keeps its source's label and lesion mask. | `make_try9_try10_augmented.py` |
| Ours (try10) swap | Encode, then decode with the source's texture (`skin`) and disease map (`mu`) and **another patch's pigmentation**: `torch.roll(pig, 1, 0)` inside each batch of 8, loader `shuffle=False`. So the donor is the neighbouring patch in the list. Skin tone and label are ignored. **No blending** (full swap). | `make_try9_try10_augmented.py` (docstring: "pigmentation (pig) is rolled within each batch of 8"); the same loop is in `make_try7_lam_augmented.py:93,101` |
| SCCI swap | SCCI's own sampler with direct random donor sampling. No blending. | `run_scci_seeds.sh` (the seed-2/3 reruns of the same arm) |
| Classifier | XXXX-5's calibrated ResNet18, real + 848 synthetic, 20 epochs, checkpoint with the best **validation** AUROC (epoch 13 for no-aug), seed 42 | `train_resnet_calibrated.py`, `disease_resnet_{more_disease,aug20_scci,aug20_try10}_256` |
| Segmentation | nnU-Net 2d, fold 0 on the same patient split, **250 epochs**, one run per arm: Dataset501 (no aug), 502 (SCCI), 511 (try10) | `nnunet_50{1,2}_250ep.log`, `nnunet_511_250ep.log`, `dice_50{1,2}.json`, `dice_511.json` |
| Table | Each test patch binned by **its own** ITA. Bins: I > 55, II 41–55, III 28–41, IV 10–28, V −30–10, VI < −30. F1–3 = ITA > 28. 95% CI = percentile bootstrap over patches, 1000 resamples, not stratified. | `ita_fitzpatrick_breakdown.json` |

**The cutoff is 28, not 26.** The table script bins with `ita > 28`, and the JSON's
`ita_thresholds` says "III 28-41". The table's n (576 light / 473 dark test patches) is the
split at 28; at 26 it would be 618 / 431. The 26 comes from XXXX-5's older
`fitz_stratify.py` / `fitz_dice.py`, which cite no source. 28 is the published
intermediate/tan boundary (Chardon et al. 1991; Del Bino & Bernerd 2013). The caption
should say ITA > 28.

## 2. Old table with 95% CIs

| | AUROC overall | AUROC I–III | AUROC IV–VI | Dice overall | Dice I–III | Dice IV–VI |
|---|---|---|---|---|---|---|
| No aug | 0.835 [0.808, 0.860] | 0.878 [0.846, 0.908] | 0.771 [0.725, 0.819] | 0.880 [0.863, 0.895] | 0.883 [0.863, 0.904] | 0.876 [0.850, 0.902] |
| SCCI | 0.779 [0.745, 0.810] | 0.850 [0.816, 0.881] | 0.693 [0.639, 0.747] | 0.886 [0.871, 0.901] | 0.887 [0.865, 0.908] | 0.885 [0.865, 0.907] |
| Ours (try10) | 0.813 [0.783, 0.840] | 0.882 [0.854, 0.910] | 0.736 [0.689, 0.788] | 0.888 [0.872, 0.902] | 0.894 [0.876, 0.912] | 0.880 [0.853, 0.904] |

The CIs overlap for every pair. These are per-row CIs. For paired CIs and p-values on
the same patches, run `bash final_paper/old_table_stats.sh` on XXXX-9.

## 3. Old random vs our `random`

| | Old table | Our `random` (`aug_pipeline/run.sh`) |
|---|---|---|
| Sources | `gvhd_aug20_rel.csv`, 848 patches | the **same list** (`SOURCE_LIST`) |
| Donor | neighbouring patch in the list (roll inside a batch of 8). The list order is random: 5% of pairs are from the same patient, vs 3% for a uniform draw. | uniform draw from all training patches (`plan.py`) |
| Tone or label used to pick the donor | no | no |
| Blending | none | none |
| Generator checkpoint | as set in `make_try9_try10_augmented.py` (see it after copying) | `best_auroc.pt` |
| ResNet | 20 epochs, best val AUROC checkpoint, seed 42 | same |
| nnU-Net | 250 epochs | 100 epochs (`NN_EPOCHS`) |

The donor rules differ in detail, but both amount to a random donor, so the design is
the same. Test AUROC, patch-level bins as in the old table:

| | Old overall | New overall | Old IV–VI | New IV–VI |
|---|---|---|---|---|
| No aug | 0.8345 | 0.8100 | 0.7708 | 0.7494 |
| SCCI random | 0.7787 | 0.8021 | 0.6928 | 0.6974 |
| try10 dis_grad random | 0.8128 | 0.8109 | 0.7362 | 0.7197 |

try10 reproduces. The old "Ours beats SCCI by 0.034" came mostly from SCCI's one old run
being low; in the rerun SCCI and try10 are within 0.01. For scale, retraining the old
no-aug ResNet with seed 1 gave 0.8155, not 0.8345 (`run_seedchk.log`). The old Dice
advantage also depends on the run: no-aug's three nnU-Net runs gave 0.8797, 0.8750
and 0.8784, and try10 gave 0.8875 at 250 epochs. At 100 epochs, our no-aug gets 0.8888.

## 4. Anything iffy?

- **"Ours" was chosen on the test set (main issue).** Five generators were each scored on
  the test set with the same ResNet recipe: try4 0.7835, try4 + LPIPS 0.7933, try7 0.7852,
  try9 0.8086, try10 0.8128 (`ita_fitzpatrick_breakdown.json`, `classification`).
  nnU-Net sets 503–511 and the λ/band sweeps were scored on test too. "Ours" is the one
  with the highest test AUROC. Taking the best of five on test makes it look better than
  it is; the choice should be made on validation. (try10 did not have the best test Dice:
  503 / try7 had 0.8911 vs 0.8875. The table used try10 for both metrics, so it did not
  pick the best per metric.)
- **One training run per row.** Seed noise (±0.02 AUROC) is as large as the gaps between
  rows, and the CIs above do not include it.
- **Baseline Dice run.** The table used no-aug run 1 (0.8797), the best of its three runs.
  That favours the baseline, not "Ours".
- **The caption's ITA cutoff (26) is wrong**; the code used 28.
- **Not iffy:** same sources for every arm, no blending, the test patients are never
  trained on, and all three rows score the same 1049 / 342 test patches (checked by
  `old_table_stats.sh`).

## 5. Why dark-skin (IV–VI) AUROC differs between the old table and `stats.md`

The old table puts each **patch** in a bin by its own ITA. The primary section of our
`stats.md` puts each **patient** in a group by the median ITA of their healthy patches.
Erythema lowers ITA, so lesion patches from light-skinned patients drop into the
patch-level dark bin. On the test set (`try7/XXXX-34`):

- Patch-level dark bin (ITA ≤ 28): 473 patches, 161 erythema. **101 of the 161 (63%)
  come from light-skinned patients** (NIH-000007, -000028, -000126).
- Patient-level dark group: 4 patients, 278 patches, 83 erythema. **Only 2 patients
  have any erythema** (NIH-000018: 27, NIH-000060: 56).

So the patch-level dark AUROC (old table 0.771; ours 0.749 for no aug, section 3) is
mostly light-skinned lesions against dark-skinned healthy skin. The patient-level dark
AUROC (no aug 0.48 in `stats.md`) asks whether the model finds erythema on dark-skinned
patients. That number rests on 2 patients, so its CI is wide, and it is close to chance
for every arm. The two binnings answer different questions. When binned the same way,
XXXX-5's numbers and ours agree.
