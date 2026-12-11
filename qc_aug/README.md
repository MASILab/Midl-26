# Quality-controlled, distribution-guided augmentation (try9_soft_dice_rmmd)

One command, resumable (every step is skipped when its output exists):

```bash
CUDA_VISIBLE_DEVICES=0 nohup bash qc_aug/run.sh MAIN_OUT OUT MODEL_RUN > OUT.log 2>&1 &
```

`MAIN_OUT` is the main study's `run.sh` output. Its `settings.txt` gives ROOT, METADATA, FRAC,
NN_EPOCHS and SCCI_LATENTS. The baselines are read from it as they are:
- `none`
- `scci_balanced_anylabel`
- `try9_soft_dice_rmmd_balanced_anylabel` (no QC)

No SCCI generation is run.

## Steps

| step | script | output |
|---|---|---|
| 1 | `reference.py` (GPU): every training patch through try9 without a swap | `reference.csv` |
| 2 | `candidates.py` (GPU): one generation round of the candidate pool | `candidates/round_<R>/` |
|   | `qc_select.py` (CPU): QC thresholds, QC, the five configurations; exit 3 + `need.json` if a configuration is short | `thresholds.json`, `candidates_qc.csv`, `qc_acceptance.csv`, `qc_report.md`, `<config>/aug/aug_list.csv`, `configs.json`, `configs_summary.csv`, `distributions.csv`, `figures/distributions_<config>.png` |
| 3 | `aug_pipeline/build_data.py` + `train_resnet.py`, lib.sh's recipe, seed 42, every configuration at once | `<config>/resnet/` (history, best.pt, val/test predictions) |
| 4 | `evaluate.py`: validation selection | `selected.json` |
| 5 | lib.sh `arm <config> list`: nnU-Net for the selected configuration and `qc_balanced_pt` | `<config>/dice.json` |
| 6 | `evaluate.py`: final tables | `results.md`, `results.csv`, `histories.csv`, `figures/results.png` |

## Cells and swaps

The cells and counts are `balanced_anylabel`'s (`plan.allocate`, 20% of train = 848):
- dark/erythema +206
- dark/healthy +232
- light/healthy +410
- light/erythema 0

Every donor has an SCCI latent, as in `balanced_anylabel`. For a cell (g, y):

| mode | image | source | donor | label / mask |
|---|---|---|---|---|
| pig | D(T_src, P_donor, μ_src) | label-y patch of the other tone group | group g, any label | source's |
| tex | D(T_donor, P_src, μ_src) | label-y patch of group g | group g, any label, not the source | source's |
| dis | D(T_src, P_src, μ_donor) | healthy patch of group g | annotated erythema patch, any group | 1 / donor's |

**Candidate pool.** Round 1 draws 5 × the cell's additions per eligible (cell, mode), so
there are enough candidates even for P-only. Sources are cycled; donors are uniform; no
(mode, source, donor) is drawn twice.

## Quality control

Measures are defined in `qc.py`. The thresholds come from no-swap reconstructions of the
training patches. Each check uses the target tone group's reference when that group has at
least 50 reference patches, else both groups pooled. Thresholds are never relaxed.

| check | applies to | accept if |
|---|---|---|
| tone | all | healthy-skin ITA on the target side of 28° (one-sided) |
| visible Dice (try9 gate > 0.5 on the re-encoded candidate vs the intended mask) | erythema | ≥ p10 |
| SSIM structure term, healthy region, vs source | pig, dis | ≥ p10 |
| \|healthy-skin ITA − source's\| | tex, dis | ≤ p90 |
| mean \|try9 residual\| | healthy | ≤ p90 |

`qc_report.md` reports:
- acceptance and rejection reasons per mode and cell;
- acceptance by quintile of lesion contrast, coverage and healthy-skin ITA;
- a flag when dark acceptance is below 0.8 × light for the same mode and label, or when the
  lowest-contrast (subtlest) or lowest-ITA (darkest) quintile is below 0.8 × the cell's rate.

**Short configurations.** If a configuration lacks accepted candidates, another round is
generated for the short (cell, mode), up to `MAX_ROUNDS` (default 3). After that the
configuration is logged as failed and is not trained.

## Configurations

All use accepted candidates only, the same cells and counts, and each candidate at most
once. A source may recur with different donors.

| config | selection |
|---|---|
| `qc_balanced_p` | P only |
| `qc_balanced_pt` | P / T halves per cell |
| `qc_balanced_ptd` | erythema cells P / T / D thirds; healthy cells P / T halves |
| `qc_adaptive_pt` | deficit-proportional draws from accepted P + T |
| `qc_adaptive_ptd` | deficit-proportional draws from accepted P + T + D |

**Adaptive selection**, per cell:
- **Descriptors:**
  - healthy-skin ITA and texture, with quintiles of the tone group's training patches;
  - for erythema cells also lesion contrast vs the pseudo-healthy reconstruction (quintiles of
    the group's annotated erythema patches) and lesion coverage (quintiles of all annotated
    erythema patches).
- **Target and deficits:** the target is 0.2 × (real + added) per bin. Counts start from the
  cell's real patches, and deficit = max(0, target − count).
- **Draws:** each draw takes a candidate with probability ∝ the sum of its bins' deficits,
  then the counts are updated. When no remaining candidate fills a deficit, draws are uniform.
- **Swap mix:** the P/T/D mix is whatever this produces (`configs_summary.csv`).

## Selection and reporting

**Selection.** The best `qc_*` configuration has the highest mean of validation AUROC I–III
and validation AUROC IV–VI. It uses one ResNet run per configuration (seed 42, the same as
the baselines) and the existing patient-disjoint val split. Test results are never used for
selection. Note that val has one erythema patient per tone group.

**Reporting.**
- **Metrics:** AUROC and AUPRC, overall / I–III / IV–VI and the gap, on val and test, plus test
  Dice for the nnU-Net arms. Groups are patient level (median healthy ITA in the split, I–III =
  ITA > 28).
- **Uncertainty:** bootstrap SD and 95% CI from 1000 resamples of patches within each group
  (`default_rng(0)`).
