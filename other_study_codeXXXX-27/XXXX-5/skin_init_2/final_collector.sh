#!/usr/bin/env bash
# Final collector: fires when both seed queues finish; writes a full report.
set -u
A=/XXXX-31/XXXX-11/XXXX-5/comparison_midl/queueA.log
B=/XXXX-31/XXXX-11/XXXX-5/comparison_midl/queueB.log
while true; do
  a=$(grep -c "QUEUE_A_DONE" "$A" 2>/dev/null || echo 0)
  b=$(grep -c "QUEUE_B_DONE" "$B" 2>/dev/null || echo 0)
  [ "${a:-0}" -ge 1 ] && [ "${b:-0}" -ge 1 ] && break
  sleep 300
done
PY=XXXX-27/XXXX-1/skin_env/bin/python
"$PY" - <<'EOF' > /XXXX-31/XXXX-11/XXXX-5/comparison_midl/final_seed_report.txt 2>&1
import json, glob
CM = '/XXXX-31/XXXX-11/XXXX-5/comparison_midl/'
print('== nnUNet run-to-run replicates (test patch Dice) ==')
for ds in ('501', '503', '506'):
    vals = []
    for f in sorted(glob.glob(CM + f'dice_{ds}*.json')):
        d = json.load(open(f))
        vals.append((f.split('/')[-1].replace('.json', '').replace(f'dice_{ds}', '') or 'r1',
                     round(d['test_patch_dice_mean'], 4)))
    m = sum(v for _, v in vals) / len(vals)
    print(f'{ds}: {vals}  mean {m:.4f}')
print()
print('== model training seeds (test AUROC at best_dice) ==')
for tag, p in [('lpips_s42', '/XXXX-31/XXXX-11/XXXX-5/oct_NIH/try4_unsupervised/minimal_lpips/metrics.json'),
               ('lpips_s1', '/XXXX-31/XXXX-11/XXXX-5/oct_NIH/try4_unsupervised/minimal_lpips_s1/metrics.json'),
               ('try4_s42', '/XXXX-31/XXXX-11/XXXX-5/oct_NIH/try4_unsupervised/try4_seed42_newdata/metrics.json'),
               ('try4_s1', '/XXXX-31/XXXX-11/XXXX-5/oct_NIH/try4_unsupervised/try4_seed1/metrics.json')]:
    try:
        d = json.load(open(p))
        t = d['at_best_dice']['test']
        print(f'{tag}: test AUROC {t["disease_auroc"]:.4f} gate_dice {t["gate_dice"]:.4f} psnr {t["psnr"]:.2f}')
    except FileNotFoundError:
        print(f'{tag}: missing')
EOF
echo "FINAL_REPORT_READY $(date '+%F %T')"
