#!/usr/bin/env bash
# Watcher: wait until an unlabeled dataset becomes group-readable, then
# launch the training once. Polls every 5 min, max 7 days.
# Accepts either XXXX-1 chmod-ing the original tree or a copy under XXXX-5.
CAND_A=/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_unlabelled_patches
CAND_B=/XXXX-31/XXXX-11/XXXX-5/256_unlabelled_patches
LOG=/XXXX-31/XXXX-11/XXXX-5/oct_NIH/watcher.log
pick_root () {
  for D in "$CAND_A" "$CAND_B"; do
    IMGDIR=$(ls -d "$D"/NIH-* 2>/dev/null | head -1)
    [ -n "$IMGDIR" ] || continue
    IMG=$(ls "$IMGDIR" 2>/dev/null | grep '\.png$' | head -1)
    [ -n "$IMG" ] || continue
    if [ -r "$D/XXXX-34" ] && [ -r "$IMGDIR/$IMG" ]; then
      echo "$D"; return 0
    fi
  done
  return 1
}
echo "$(date '+%F %T') watcher started" >> "$LOG"
while true; do
  if ROOT=$(pick_root); then
    echo "$(date '+%F %T') dataset readable at $ROOT - launching training" >> "$LOG"
    UNLAB_ROOT="$ROOT" bash XXXX-27/XXXX-5/skin_init_2/launch_train.sh >> "$LOG" 2>&1
    echo "$(date '+%F %T') training launched" >> "$LOG"
    exit 0
  fi
  sleep 300
done
