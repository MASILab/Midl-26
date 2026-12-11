#!/usr/bin/env python3
"""Live progress of a run: what each job is doing, which epoch, roughly how long is left.
Read-only, standard library only (any python3).

  python3 aug_pipeline/progress.py OUT [OUT ...]
  watch -n 60 python3 aug_pipeline/progress.py OUT        # refresh every minute

Works on run.sh / run_swaps.sh outputs (OUT/logs/<arm>.log, lib.sh step lines) and on
qc_aug/run.sh outputs (reference.log, candidates_round_<R>.log, <config>.log). Per log:
  nnU-Net training  current epoch / total (from the trainer name), mean of the last 10
                    "Epoch time" values, left = epochs still to run x that mean
  ResNet            epochs finished / 20, s/epoch = (last log write - start) / epochs
                    finished; start = lib.sh's "resnet" step line, or for qc_aug configs
                    the time build_data finished (dataset.json)
  generation        n / N patches, rate from the stage's start (reference: settings.txt
                    written; round R: the previous round's candidates.csv)
  other steps       elapsed since the step started
Estimates assume the current pace holds (other jobs starting or ending on the GPU change
it). "stalled?" = not finished and nothing written for 20 min; "ERROR?" = a traceback
after the last step line. Whether processes are alive: see ps / nvidia-smi.
"""
import re
import sys
import time
from datetime import datetime
from pathlib import Path

STEP = re.compile(r'^=+ \[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] (\S+) \(GPU ([^)]*)\): (.+?) =+$', re.M)
RESNET_EP = re.compile(r'^Epoch (\d+) train_BCE', re.M)
NN_EP = re.compile(r'(?:^|: )Epoch (\d+)\s*$', re.M)
NN_TIME = re.compile(r'Epoch time: ([0-9.]+) s')
PROG = re.compile(r'^(\d+)/(\d+)\s*$', re.M)
RESNET_EPOCHS = 20
STALL = 20 * 60


def hm(s):
    if s is None or s < 0:
        return '—'
    return f'{int(s // 3600)}:{int(s % 3600 // 60):02d}'


def mtime(p):
    return p.stat().st_mtime if p.exists() else None


def ts(s):
    return datetime.strptime(s, '%Y-%m-%d %H:%M:%S').timestamp()


def one(out, log, now):
    text = log.read_text(errors='replace')
    mt = log.stat().st_mtime
    name = log.stem
    steps = list(STEP.finditer(text))
    seg = text[steps[-1].end():] if steps else text
    state, prog, per, left, start = '', '', None, None, None
    if steps and steps[-1].group(4) == 'done':
        return name, 'done', '', None, None, None, mt
    step = steps[-1].group(4) if steps else ''
    if steps:
        start = ts(steps[-1].group(1))
    if step.startswith('nnunet train'):
        m = re.search(r'(\d+)epochs', step)
        total = int(m.group(1)) if m else None
        ep = [int(x) for x in NN_EP.findall(seg)]
        tm = [float(x) for x in NN_TIME.findall(seg)]
        cur = ep[-1] if ep else None
        per = sum(tm[-10:]) / len(tm[-10:]) if tm else None
        state = 'nnU-Net train'
        prog = f'epoch {cur + 1}/{total}' if cur is not None and total else 'starting'
        if per and total and cur is not None:
            left = (total - cur) * per
    elif step == 'resnet' or (not steps and RESNET_EP.search(text)):
        done = len(RESNET_EP.findall(seg))
        if not steps:                                    # qc_aug config: starts after build_data
            start = mtime(out / name / 'nnUNet' / 'raw' / 'Dataset600_GVHD' / 'dataset.json')
        state, prog = 'ResNet', f'epoch {done}/{RESNET_EPOCHS} done'
        if done and start:
            per = (mt - start) / done
            left = (RESNET_EPOCHS - done) * per
    elif PROG.search(text) and not steps:                # qc_aug reference / candidates
        n, N = map(int, PROG.findall(text)[-1])
        if name == 'reference':
            start = mtime(out / 'settings.txt')
        elif name.startswith('candidates_round_'):
            r = int(name.rsplit('_', 1)[1])
            start = mtime(out / 'reference.csv') if r == 1 else \
                mtime(out / 'candidates' / f'round_{r - 1}' / 'candidates.csv')
        state, prog = name.replace('_', ' '), f'{n}/{N}'
        if 'wrote ' in text:
            state += ' (finished)'
        elif n and start and mt > start:
            per = (mt - start) / n                       # seconds per patch
            left = (N - n) * per
    elif not steps and log.name in ('select.log', 'evaluate.log'):
        return None
    elif not steps and not text.strip():
        state = 'started, no output yet'
    else:
        state = step or 'build data'
    if 'Traceback' in seg:
        state += '  ERROR?'
    elif now - mt > STALL and 'finished' not in state:
        state += '  stalled?'
    return name, state, prog, per, left, (now - start) if start else None, mt


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    now = time.time()
    for o in sys.argv[1:]:
        out = Path(o)
        rows = [r for r in (one(out, p, now) for p in sorted((out / 'logs').glob('*.log'))) if r]
        rows.sort(key=lambda r: (r[1] == 'done', r[0]))
        print(f'\n{out}   ({datetime.fromtimestamp(now):%Y-%m-%d %H:%M})')
        print(f'{"job":44s} {"state":34s} {"progress":20s} {"per ep/item":>11s} {"running":>8s} '
              f'{"~left":>7s} {"last write":>10s}')
        for name, state, prog, per, left, el, mt in rows:
            p = '—' if per is None else (f'{per:.0f}s' if per >= 1 else f'{per:.2f}s')
            print(f'{name[:44]:44s} {state[:34]:34s} {prog[:20]:20s} {p:>11s} {hm(el):>8s} {hm(left):>7s} '
                  f'{hm(now - mt) + " ago":>10s}')
        live = [r for r in rows if r[4] is not None and 'stalled' not in r[1] and 'ERROR' not in r[1]]
        if live:
            print(f'longest remaining estimate: {hm(max(r[4] for r in live))} (h:mm)')


if __name__ == '__main__':
    main()
