#!/usr/bin/env bash
# Continue SCCI + unlabeled (run_scci_unlab.sh, 50 epochs) to TOTAL_EPOCHS (default 100), then
# redo the SCCI arms scci_unlab_balanced_anylabel and scci_unlab_random with the new checkpoint,
# in place in OUT, and refresh the tables. One command, resumable, for the background:
#
#   CUDA_VISIBLE_DEVICES=0,2 bash aug_pipeline/run_scci_unlab_e100.sh [OUT] [WORK]
#
#     OUT   default /XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/gvhd_augmentation
#     WORK  default OUT/../scci_unlab (as run_scci_unlab.sh and launch.sh)
#
# Steps (each skipped when done; re-run the same command after a crash, also on another
# machine that sees /XXXX-31 and has the same XXXX-27 envs: SCCI training resumes from its
# newest checkpoint, arms resume as in lib.sh):
#  0. checks: SCCI's trainer resumes as assumed below; the 50-epoch run finished and its
#     latest.pt is its last epoch; enough disk for the new checkpoints
#  1. configs in WORK: train_e100.yaml (= train.yaml + resume from the 50-epoch latest.pt,
#     new save dir, epochs = the remaining passes), latents_e100.yaml, augment_template_e100.yaml
#  2. SCCI training (first GPU) -> WORK/experiment/gvhd_scci_unlab_e100 (the 50-epoch run is
#     not touched); then the loss plot over all epochs (scci_losses.png in that folder)
#  3. donor latents -> WORK/experiment/gvhd_latents_unlab_e100
#  4. the old arms (made by the 50-epoch checkpoint) are MOVED to OUT/_old_scci_unlab_e50/
#     (with their logs), nothing is deleted
#  5. the arms again (lib.sh, same plans and recipe), one per GPU
#  6. breakdown.md, stats.md/json, scci_unlab.md, fst_table.tex, key_improvements.txt
#
# How SCCI resumes (trainer.py, checked in step 0): log.resume loads the model and optimizers
# (and epoch and global step, but Trainer.__init__ then sets both back to 0), and trains
# train.epochs more passes over the data. So each run counts epochs and steps from 0 in its
# own checkpoints and log.txt, while the weights continue. epochs = TOTAL - 50 gives TOTAL
# passes in all. The learning rate is constant either way (StepLR every 100 epochs).
# Progress across runs: every resume writes a line to NEW/segments.txt and NEW/log.txt,
#   ### scci_e100 segment base_step=<steps (of the 50-epoch run's size) done before it> unix=<launch time>
# The first run in NEW (from the 50-epoch checkpoint) has base_step = the 50-epoch global step.
# A checkpoint's progress = the base of the newest run launched before it was saved + its step.
# Other SCCI arms (scci_unlab_balanced, scci_unlab_disease) keep the 50-epoch checkpoint;
# STRATS="balanced_anylabel random balanced disease_pig" redoes them too.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
OUT=${1:-/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/gvhd_augmentation}
TOTAL=${TOTAL_EPOCHS:-100}
STRATS=${STRATS:-balanced_anylabel random}
GEN_PY=${GEN_PY:-XXXX-27/XXXX-1/XXXX-30/bin/python}
NNENV=${NNENV:-XXXX-27/XXXX-5/conda/envs/nnunet/bin}
PY=$NNENV/python
SCCI_PY=${SCCI_PY:-XXXX-27/XXXX-5/conda/envs/scci/bin/python}
SCCI_CODE=${SCCI_CODE:-XXXX-27/XXXX-5/code/disentangle-skin-colour}
export TORCH_HOME=${TORCH_HOME:-XXXX-27/XXXX-5/.cache/torch}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export nnUNet_n_proc_DA=${nnUNet_n_proc_DA:-6}      # fewer augmentation workers (RAM; the Dec 6 crashes)
MIN_FREE_GB=${MIN_FREE_GB:-12}
LAUNCH_GAP=${LAUNCH_GAP:-0}
POLL=${POLL:-30}

[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "set CUDA_VISIBLE_DEVICES, e.g. CUDA_VISIBLE_DEVICES=0,2"; exit 1; }
IFS=',' read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
[ -f "$OUT/settings.txt" ] || { echo "$OUT/settings.txt missing: OUT must be a run.sh output"; exit 1; }
OUT=$(cd "$OUT" && pwd)
WORK=${2:-$(dirname "$OUT")/scci_unlab}
WORK=$(cd "$WORK" && pwd) || exit 1
ROOT= METADATA= NN_EPOCHS= SCCI_LATENTS=
while IFS='=' read -r K V; do
  case "$K" in ROOT) ROOT=$V ;; METADATA) METADATA=$V ;; NN_EPOCHS) NN_EPOCHS=$V ;; SCCI_LATENTS) SCCI_LATENTS=$V ;; esac
done < "$OUT/settings.txt"
[ -n "$ROOT" ] && [ -n "$METADATA" ] && [ -n "$NN_EPOCHS" ] && [ -n "$SCCI_LATENTS" ] \
  || { echo "$OUT/settings.txt lacks ROOT/METADATA/NN_EPOCHS/SCCI_LATENTS"; exit 1; }
source "$HERE/lib.sh"          # arm() and schedule(): the recipe of every arm

OLD=$WORK/experiment/gvhd_scci_unlab
TRAIN=gvhd_scci_unlab_e$TOTAL
LATS=gvhd_latents_unlab_e$TOTAL
NEW=$WORK/experiment/$TRAIN
CKPT=$NEW/model/latest.pt
LAT=$WORK/experiment/$LATS/latents
G0=${GPUS[0]}
echo "[$(date '+%F %T')] OUT=$OUT WORK=$WORK TOTAL_EPOCHS=$TOTAL STRATS=($STRATS) GPUs ${GPUS[*]}"

# ------------------------------------------------------------------ 0. checks
[ -f "$OLD/DONE" ] && [ -f "$OLD/model/latest.pt" ] \
  || { echo "$OLD: the 50-epoch run did not finish (no DONE / model/latest.pt)"; exit 1; }
for P in "if ckpt_name := config['log']['resume']" "self.epoch = loaded['epoch']" \
         "self.global_step = loaded['global_step']" "start_epoch = self.epoch" \
         "for epoch in range(start_epoch, start_epoch + self.config['train']['epochs'])" \
         "if epoch % self.config['log']['save_every'] == 0"; do
  grep -qF "$P" "$SCCI_CODE/trainer.py" \
    || { echo "$SCCI_CODE/trainer.py has no line '$P': it may resume differently than this script assumes; stopping"; exit 1; }
done
grep -qF "if not args['overwrite'] and os.path.exists(self.dir)" "$SCCI_CODE/utility.py" \
  || { echo "$SCCI_CODE/utility.py: log.overwrite may not reuse the folder (needed to resume); stopping"; exit 1; }
if [ ! -f "$NEW/DONE" ]; then
  USED=$(du -sk "$OLD/model" | cut -f1); FREE=$(df -Pk "$WORK" | awk 'NR==2 {print $4}')
  echo "the 50-epoch run's checkpoints: $((USED / 1048576)) GB; continuing writes about as much again; free: $((FREE / 1048576)) GB"
  [ "$FREE" -gt $((USED * 11 / 10)) ] || [ -n "${FORCE:-}" ] \
    || { echo "not enough free disk (FORCE=1 to go on anyway)"; exit 1; }
fi

# ------------------------------------------------------------------ 1. configs
if [ ! -f "$WORK/augment_template_e$TOTAL.yaml" ]; then
  "$SCCI_PY" - "$WORK" "$OLD" "$TRAIN" "$LATS" "$TOTAL" <<'EOF' || exit 1
import copy, sys
from pathlib import Path
import torch, yaml
work, old, train, lats, total = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5])
tc = yaml.safe_load((work / 'train.yaml').read_text())
ran, every = tc['train']['epochs'], tc['log']['save_every']
ck = torch.load(old / 'model' / 'latest.pt', map_location='cpu')
e, gs = ck['epoch'], ck['global_step']
print(f'50-epoch run: train.yaml epochs {ran}, save_every {every}; latest.pt = epoch index {e}, global step {gs}')
assert e == ran - 1, (f'latest.pt is epoch index {e}, not the last one ({ran - 1}): resuming from it would '
                      f'repeat or lose epochs; stopping')
for f in ('optim_gen_latest.pt', 'optim_dis_latest.pt'):
    assert (old / 'model' / f).exists(), f'no {old}/model/{f}'
more = total - ran
assert more > 0, f'already {ran} epochs'
assert (more - 1) % every == 0, f'save_every {every} would not save the last epoch'
new = copy.deepcopy(tc)
new['log']['resume'] = str(old / 'model' / 'latest.pt')
new['log']['save'] = train
new['train']['epochs'] = more
(work / f'train_e{total}.yaml').write_text(yaml.dump(new))
print(f'train_e{total}.yaml: train.yaml + resume {new["log"]["resume"]}, save {train}, epochs {more} '
      f'({ran} + {more} = {total} passes)')
lc = yaml.safe_load((work / 'latents.yaml').read_text())
lc['log']['resume'] = str(work / 'experiment' / train / 'model' / 'latest.pt')
lc['log']['save'] = lats
(work / f'latents_e{total}.yaml').write_text(yaml.dump(lc))
print(f'latents_e{total}.yaml: latents.yaml + resume {lc["log"]["resume"]}, save {lats}')
t = (work / 'augment_template.yaml').read_text()
r = yaml.safe_load(t)['log']['resume']
assert Path(r).resolve() == (old / 'model' / 'latest.pt').resolve(), f'augment_template.yaml resumes from {r}'
line = f'  resume: {r}\n'
assert t.count(line) == 1, f'augment_template.yaml: expected one line {line!r}'
(work / f'augment_template_e{total}.yaml').write_text(t.replace(line, f'  resume: {lc["log"]["resume"]}\n'))
print(f'augment_template_e{total}.yaml: augment_template.yaml with resume -> {lc["log"]["resume"]}')
EOF
fi

# ------------------------------------------------------------------ 2-3. SCCI training, latents
scci_step () {        # scci_step NAME SCRIPT CONFIG FILE: run SCRIPT in WORK, expect experiment/NAME/FILE
  local NAME=$1 D=$WORK/experiment/$1
  if [ -f "$D/DONE" ]; then echo "skip $NAME (done)"; return 0; fi
  if [ -e "$D" ]; then echo "$D exists but did not finish: remove it and re-run"; return 1; fi
  echo "[$(date '+%F %T')] $NAME on GPU $G0 -> $OUT/logs/$NAME.log"
  ( cd "$WORK" && CUDA_VISIBLE_DEVICES=$G0 "$SCCI_PY" "$SCCI_CODE/$2" -c "$3" ) > "$OUT/logs/$NAME.log" 2>&1 \
    || { echo "$NAME failed (see $OUT/logs/$NAME.log)"; return 1; }
  [ -f "$D/$4" ] || { echo "$NAME: no $D/$4"; return 1; }
  ! ls -d "${D}_"[0-9]* >/dev/null 2>&1 || { echo "$NAME: SCCI also wrote a numbered copy of $D"; return 1; }
  touch "$D/DONE"; echo "[$(date '+%F %T')] $NAME done"
}
mkdir -p "$OUT/logs"
# Training resumes where it stopped (killed, crashed, or moved to another machine): from the
# newest checkpoint in NEW (saved every epoch, and every save_every_step steps), in the same
# folder (log.overwrite true: SCCI appends to log.txt). Progress is counted in passes over the
# data = steps / steps per epoch of the 50-epoch run, with the segment bases described at the
# top (SCCI restarts its own epoch and step counters at 0 on every resume); training runs
# until TOTAL passes.
progress () {         # progress CKPT -> "steps passes" done by that checkpoint, e.g. "16695 53.000"
  local out
  out=$("$SCCI_PY" -c '
import os, re, sys, torch, yaml
ck_p, old_p, cfg_p, seg_p = sys.argv[1:5]
old = torch.load(old_p, map_location="cpu")["global_step"]
spe = old / yaml.safe_load(open(cfg_p))["train"]["epochs"]
segs = [(0.0, old)]                     # (launch time, base step); the first run: no line
if os.path.exists(seg_p):
    for l in open(seg_p):
        m = re.match(r"### scci_e100 segment base_step=(\d+) unix=(\d+)", l)
        if m:
            segs.append((float(m.group(2)), int(m.group(1))))
t = os.path.getmtime(ck_p)
base = max((s for s in segs if s[0] <= t), key=lambda s: s[0])[1]
steps = base + torch.load(ck_p, map_location="cpu")["global_step"]
print(steps, "%.3f" % (steps / spe))' "$1" "$OLD/model/latest.pt" "$WORK/train.yaml" "$NEW/segments.txt") || return 1
  echo "${out##*$'\n'}"         # last line only: torch/MKL may print warnings to stdout first
}
if [ -f "$NEW/DONE" ]; then
  echo "skip $TRAIN (done)"
else
  if [ -e "$NEW" ] && [ ! -f "$CKPT" ]; then              # started, but no checkpoint yet: start over
    mv "$NEW" "$NEW.incomplete_$(date +%Y%m%d_%H%M%S)" || exit 1
    echo "moved $NEW (no checkpoint yet) aside; starting it again"
  fi
  CFG=$WORK/train_e$TOTAL.yaml MORE=1
  if [ -f "$CKPT" ]; then
    for F in optim_gen_latest.pt optim_dis_latest.pt; do      # SCCI resumes the optimizers too
      [ -f "$NEW/model/$F" ] || { echo "no $NEW/model/$F: cannot resume the optimizers; stopping"; exit 1; }
    done
    PR=$(progress "$CKPT") || exit 1
    DONE_S=${PR% *} DONE_P=${PR#* }
    MORE=$("$SCCI_PY" -c '
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
done, total = float(sys.argv[4]), int(sys.argv[5])
more = max(0, round(total - done))
cfg["log"]["resume"], cfg["log"]["overwrite"], cfg["train"]["epochs"] = sys.argv[3], True, more
open(sys.argv[2], "w").write(yaml.dump(cfg))
print(more)' "$CFG" "$WORK/train_e${TOTAL}_resume.yaml" "$CKPT" "$DONE_P" "$TOTAL") || exit 1
    MORE=${MORE##*$'\n'}
    echo "resuming $CKPT: $DONE_P of $TOTAL epochs done (step $DONE_S), $MORE more (same folder)"
    CFG=$WORK/train_e${TOTAL}_resume.yaml
    if [ "$MORE" -gt 0 ]; then
      SEG="### scci_e100 segment base_step=$DONE_S unix=$(date +%s)"
      echo "$SEG" >> "$NEW/segments.txt" && echo "$SEG" >> "$NEW/log.txt" || exit 1
    fi
  fi
  if [ "$MORE" -gt 0 ]; then
    echo "[$(date '+%F %T')] $TRAIN on GPU $G0 -> $OUT/logs/$TRAIN.log"
    ( cd "$WORK" && CUDA_VISIBLE_DEVICES=$G0 "$SCCI_PY" "$SCCI_CODE/main.py" -c "$CFG" ) >> "$OUT/logs/$TRAIN.log" 2>&1 \
      || { echo "$TRAIN failed (see $OUT/logs/$TRAIN.log); re-run to resume"; exit 1; }
  fi
  ! ls -d "${NEW}_"[0-9]* >/dev/null 2>&1 || { echo "$TRAIN: SCCI also wrote a numbered copy of $NEW"; exit 1; }
  PR=$(progress "$CKPT") || exit 1
  DONE_P=${PR#* }
  awk -v p="$DONE_P" -v t="$TOTAL" 'BEGIN {exit !(p > t - 1 && p < t + 1)}' \
    || { echo "$CKPT: $DONE_P epochs, not $TOTAL: training did not run to the end"; exit 1; }
  touch "$NEW/DONE"; echo "[$(date '+%F %T')] $TRAIN done ($DONE_P epochs)"
fi
# One log over all epochs: the 50-epoch log, then NEW's with its steps (restarted at 0 by SCCI in
# every run) moved after the 50-epoch run's / the segment's base, and epochs recounted from them.
"$SCCI_PY" -c '
import re, sys, torch, yaml
old_log, new_log, out, old_ck, cfg_p = sys.argv[1:6]
base = torch.load(old_ck, map_location="cpu")["global_step"]
spe = base / yaml.safe_load(open(cfg_p))["train"]["epochs"]
with open(out, "w") as f:
    f.write(open(old_log, errors="replace").read())
    for l in open(new_log, errors="replace"):
        m = re.match(r"### scci_e100 segment base_step=(\d+)", l)
        if m:
            base = int(m.group(1))
        m = re.match(r"Epoch \d+\[(\d+)\]: (.*)", l)
        if m:
            s = base + int(m.group(1))
            l = "Epoch %03d[%07d]: %s\n" % ((s - 1) // spe, s, m.group(2))
        f.write(l)' "$OLD/log.txt" "$NEW/log.txt" "$NEW/log_all_epochs.txt" "$OLD/model/latest.pt" "$WORK/train.yaml" \
  || echo "[warn] combined log failed"
"$PY" "$REPO/final_paper/scci_loss_plot.py" "$NEW/log_all_epochs.txt" || echo "[warn] loss plot failed"
scci_step "$LATS" main_extract_latents.py "$WORK/latents_e$TOTAL.yaml" latents/fnames.txt || exit 1
POOLS=(); for S in $STRATS; do POOLS+=("$OUT"/plans/$S/pools/*.csv); done
"$PY" - "$LAT/fnames.txt" "$SCCI_LATENTS/fnames.txt" "${POOLS[@]}" <<'EOF' || exit 1
import csv, sys
def names(p):                   # as plan.py: the image names after the last '#' header
    L = open(p).read().splitlines()
    h = max(i for i, l in enumerate(L) if l.startswith('#'))
    return {l.split('.')[0] for l in L[h + 1:] if l.strip()}
new, old = names(sys.argv[1]), names(sys.argv[2])
print(f'donor latents: new {len(new)}, old {len(old)}, same images: {new == old}')
miss = {r['name'].split('.')[0] for p in sys.argv[3:] for r in csv.DictReader(open(p))} - new
assert not miss, f'{len(miss)} plan donors have no new latent, e.g. {sorted(miss)[:3]}'
print('every donor in the plans has a new latent')
EOF

# ------------------------------------------------------------------ 4. old arms aside
BAK=$OUT/_old_scci_unlab_e50
for S in $STRATS; do
  A=scci_unlab_${S%_pig}
  [ -f "$OUT/$A/generator.txt" ] && grep -qF "gvhd_scci_unlab/model/latest.pt" "$OUT/$A/generator.txt" || continue
  [ ! -e "$BAK/$A" ] || { echo "$BAK/$A already exists: not moving $OUT/$A over it; stopping"; exit 1; }
  mkdir -p "$BAK/logs" && mv "$OUT/$A" "$BAK/$A" || exit 1
  [ ! -f "$OUT/logs/$A.log" ] || mv "$OUT/logs/$A.log" "$BAK/logs/$A.log"
  echo "moved the 50-epoch $A to $BAK/$A"
done

# ------------------------------------------------------------------ 5. arms
SUM=$(cksum < "$CKPT" | cut -d' ' -f1,2)
JOBS=()
for S in $STRATS; do
  [ -f "$OUT/plans/$S/plan.csv" ] || { echo "no $OUT/plans/$S/plan.csv"; exit 1; }
  JOBS+=("scci_unlab_${S%_pig}|generate $S --scci --scci_template $WORK/augment_template_e$TOTAL.yaml --scci_latents $LAT|scci_unlab_e$TOTAL $CKPT cksum $SUM")
done
JOBS_PER_GPU=${JOBS_PER_GPU:-$(( (${#JOBS[@]} + ${#GPUS[@]} - 1) / ${#GPUS[@]} ))}
schedule

# ------------------------------------------------------------------ 6. tables
"$PY" "$HERE/breakdown.py" --out "$OUT" --metadata "$METADATA" --root "$ROOT"
"$PY" "$HERE/stats.py" --out "$OUT" --metadata "$METADATA" --root "$ROOT"
ROWS=("none=No aug.")
for S in random balanced balanced_anylabel disease; do
  ROWS+=("scci_$S=SCCI, $S" "scci_unlab_$S=SCCI + unlabeled, $S")
done
"$PY" "$REPO/final_paper/arm_ci.py" "$OUT" --metadata "$METADATA" --md "$OUT/scci_unlab.md" --rows "${ROWS[@]}"
"$PY" "$REPO/final_paper/quick_ci.py" "$OUT" --metadata "$METADATA" --root "$ROOT" \
  --tex "$OUT/fst_table.tex" --txt "$OUT/key_improvements.txt" > "$OUT/fst_table_report.txt" \
  || echo "[warn] quick_ci.py failed (see $OUT/fst_table_report.txt)"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "FAILED arms: ${FAILED[*]} (see $OUT/logs/<arm>.log; re-run to resume)"; exit 1
fi
echo "[$(date '+%F %T')] ALL DONE: loss plot $NEW/scci_losses.png; tables $OUT/fst_table.tex, $OUT/key_improvements.txt"
