# eval_unpaired.py: evaluation without paired ground truth

For data like the GVHD `XXXX-34`: lesions have masks but no clean counterpart (no `healthy_reference` or pair id). Skin varies too much between patches to use another patch as a reference. So nothing here compares the baseline to "the patient's healthy skin", and there are no lesion-specific metrics. The evaluation focuses on **factor analysis** of the three codes (texture, pigmentation, disease), plus probes, unpaired realism and reconstruction.

`metric_kernels.py` must sit next to `eval_unpaired.py`, which reads `vae_inference.py` output folders.

```bash
python eval_unpaired.py --run adv_try1=/path/to/inference_dir_1 --run baseline=/path/to/inference_dir_2 --out /path/to/eval_out
```

- **Manifest columns needed:** `split`, `label`, `image`, `patient_id`, `set_id`, `latent_output`.
- **Optional columns:** `status`, `mask` (used only to keep lesion pixels out of tone averages and to outline lesions in figures), `ita` and `ita_valid` (for the pigmentation PCA; otherwise ITA is estimated from the image).
- **Base and recon images:** decoded in float from the saved latents, using the checkpoint named in `config.json`.

## What it reports

| Group | Metric | Ideal |
|---|---|---|
| **Factor analysis** | `factor_<F>_swap__<K>_code`: swap code F for a donor's (another patient), decode, re-encode with the model's own encoders. Where does code K land, between recipient (0) and donor (1)? | identity matrix |
| | `factor_transfer` (diagonal mean), `factor_leakage` (off-diagonal mean), `factor_score` = transfer − leakage | 1, 0, 1 |
| | `factor_<F>_swap__{tone,texture}_image`: the same question in image space (CIELAB tone of non-lesion pixels; grayscale VGG Gram), not relying on the encoders | pig swap: tone 1, texture 0; texture swap: tone 0, texture 1 |
| | `pig_swap_*`: tone of decode(T_r, P_donor, Z_r) vs the donor's real tone (RGB, CIEDE2000, ITA); `_preswap` is the same before swapping | low, well below `_preswap` |
| | `tex_swap_*`: decode(T_donor, P_r, Z_r) vs the donor's real patch (Gram, LPIPS) | low |
| **Probes** | `{disease,pig,texture}_probe_auc`: out-of-fold logistic probe for disease, grouped by patient | disease high, others 0.5 |
| | `pig_consistency_cosine`: pig code vs the other healthy codes of its set (code space only) | high |
| **Realism** | `fid/kid_base_vs_healthy`: diseased baselines vs real healthy patches (population level). Prefer KID at a few hundred images. | low |
| **Reconstruction** | `recon_psnr_all`, `recon_lpips_all`, `residual_selectivity_ratio` (residual use diseased / healthy), `healthy_residual_dependence` | high PSNR, high selectivity, ~0 dependence |

References in the factor matrix are the *re-encoded reconstructions* of recipient and donor, not their raw latents. That way the encoder's own error on generated images cancels out.

## Outputs

- `comparison.csv`: one row per run, with pooled and `val__` / `test__` columns. Swap and factor metrics are pooled only.
- `summary.txt`: category wins across runs, plus every metric.
- `<NAME>/factor_matrix.png`: the two matrices as heatmaps.
- `<NAME>/figures/`: disease removal, disease swap, pigmentation swap and texture swap grids, plus a per-patch CSV.
- `<NAME>/pca/`: disease PCA by label; pigmentation PCA by ITA and by label; texture PCA by label.

## Useful flags

| Flag | Effect |
|---|---|
| `--splits val test` | Which splits to evaluate (default). |
| `--report_split test` | Rank on test-only columns. |
| `--fig_split` / `--fig_n` | Split and number of rows used in the figures. |
| `--swap_pairs 512` | Number of pairs per swap analysis. |
| `--no_fid`, `--no_lpips`, `--no_figures`, `--no_pca` | Skip that part. |
| `--limit N` | Smoke test on N rows per split. |
| `--resume` | Reuse `<out>/<NAME>/metrics.json`. |
