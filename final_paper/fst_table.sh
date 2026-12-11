#!/usr/bin/env bash
# The two paper tables (tab:fst_stratified, tab:dice_stratified) from $OUT/stats.json
# (aug_pipeline/stats.py), into $OUT/fst_table.tex;
# every table cell's value, SD, delta vs No Aug., 95% CI and p into $OUT/table_pvalues.csv;
# key statistics (Ours P balanced, Ours PTD random, SCCI P random, and every significant improvement vs No Aug.) into $OUT/key_improvements.txt. Rows / arms: SECTIONS in quick_ci.py.
# stats.json must be current: rerun stats.py first if an arm finished since (quick_ci warns).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/gvhd_augmentation}
python "$HERE/quick_ci.py" "$OUT" --tex "$OUT/fst_table.tex" --txt "$OUT/key_improvements.txt" --csv "$OUT/table_pvalues.csv"
