#!/usr/bin/env bash
# Copy XXXX-5's code behind the OLD paper table (tab:fst_stratified) into this repo, so it is
# versioned next to final_paper/old_results.md. Run on XXXX-9 from the repo, then commit:
#
#   bash final_paper/copy_old_code.sh            # copies, then lists what it copied
#
# XXXX-5's files are only READ. Copies go to <repo>/other_study_code/<original path without
# the leading />, the layout already used there (e.g. other_study_codeXXXX-27/XXXX-5/...).
# Files already there with the same content are skipped; nothing in the repo is deleted.
# SEARCH_DIRS (space-separated) replaces the folders searched.
#
# What is copied: code files (.py .sh .yaml) under SEARCH that either
#   - have one of the NAMES below (the try9/try10 swap and nnU-Net set builders), or
#   - mention one of the PATTERNS below (the table script, the SCCI 20% arm, the 502/511
#     nnU-Net sets, the aug20 ResNet runs).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
DEST=${DEST:-$REPO/other_study_code}
read -r -a SEARCH <<< "${SEARCH_DIRS:-XXXX-27/XXXX-5/skin_init_2 XXXX-27/XXXX-5/code /XXXX-31/XXXX-11/XXXX-5/comparison_midl /XXXX-31/XXXX-11/XXXX-5/scci}"
NAMES=(make_try9_try10_augmented.py make_nnunet_datasets_try9_try10.py diagnose_try9_try10.py)
PATTERNS='ita_fitzpatrick_breakdown|Dataset502|Dataset511|gvhd_aug20|aug20_scci|aug20_try10|disease_resnet_more_disease'

LIST=$(mktemp)
for D in "${SEARCH[@]}"; do
  [ -d "$D" ] || { echo "note: no $D" >&2; continue; }
  # code files only, small, not inside run/data folders deeper than 3 levels
  find "$D" -maxdepth 3 -type f -size -1M \( -name '*.py' -o -name '*.sh' -o -name '*.yaml' \) 2>/dev/null
done | sort -u > "$LIST"

N=0
while IFS= read -r F; do
  B=$(basename "$F") HIT=
  for X in "${NAMES[@]}"; do [ "$B" = "$X" ] && HIT=1; done
  [ -n "$HIT" ] || grep -qE "$PATTERNS" "$F" 2>/dev/null || continue
  T=$DEST/${F#/}
  if [ -f "$T" ] && cmp -s "$F" "$T"; then continue; fi
  mkdir -p "$(dirname "$T")" && cp -p "$F" "$T" && { echo "copied ${F}"; N=$((N + 1)); }
done < "$LIST"
rm -f "$LIST"

for X in "${NAMES[@]}"; do
  find "$DEST" -name "$X" | grep -q . || echo "WARNING: $X not found under ${SEARCH[*]}; locate it (find / -name $X 2>/dev/null) and add its folder to SEARCH"
done
grep -rlq ita_fitzpatrick_breakdown "$DEST" --include=*.py \
  || echo "WARNING: no script writing ita_fitzpatrick_breakdown.json found; add its folder to SEARCH"
echo "$N files copied into $DEST. Review with: git -C $REPO status other_study_code"
