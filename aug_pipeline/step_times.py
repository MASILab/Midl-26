#!/usr/bin/env python3
"""How long each arm's steps took, from OUT/logs/<arm>.log (read only).

lib.sh prints a line per step:  =========== [YYYY-mm-dd HH:MM:SS] ARM (GPU g): STEP ===========
A step's duration = time to the next step line (the last step, "done", ends the arm).
nnU-Net also prints "Epoch time: X s" per epoch: mean, and how many epochs the log holds.
A resumed arm's log only holds the steps after the restart (the scheduler overwrites it).
Arms are listed by start time with their GPU, so overlapping arms (sharing a GPU) show.

  python aug_pipeline/step_times.py OUT
"""
import re
import sys
from datetime import datetime
from pathlib import Path

STEP = re.compile(r'^=+ \[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] (\S+) \(GPU ([^)]*)\): (.+?) =+$')
EPOCH = re.compile(r'Epoch time: ([0-9.]+) s')
SHORT = {'generate': 'generate', 'build data': 'build', 'resnet': 'resnet',
         'nnunet plan_and_preprocess': 'nn prep', 'nnunet predict + dice': 'nn pred'}


def hm(sec):
    return '' if sec is None else f'{int(sec // 3600)}:{int(sec % 3600 // 60):02d}'


def main():
    out = Path(sys.argv[1])
    rows = []
    for log in sorted((out / 'logs').glob('*.log')):
        steps, ep = [], []
        for line in open(log, errors='replace'):
            m = STEP.match(line.strip())
            if m:
                steps.append((datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S'), m.group(3), m.group(4)))
            e = EPOCH.search(line)
            if e:
                ep.append(float(e.group(1)))
        if not steps:
            continue
        dur = {}
        for (t, _, s), (t2, _, _) in zip(steps, steps[1:]):
            key = 'nn train' if s.startswith('nnunet train') else SHORT.get(s, s)
            dur[key] = (t2 - t).total_seconds()
        done = steps[-1][2] == 'done'
        rows.append((steps[0][0], log.stem, steps[0][1], dur, done,
                     (steps[-1][0] - steps[0][0]).total_seconds(), ep))
    cols = ['generate', 'build', 'resnet', 'nn prep', 'nn train', 'nn pred']
    print('h:mm per step (blank = not in this log, e.g. done before a restart)')
    print(f'{"arm":44s} {"GPU":>3s} {"start":>16s} ' + ' '.join(f'{c:>8s}' for c in cols)
          + f' {"total":>7s} {"epochs":>6s} {"s/epoch":>7s}')
    for start, arm, gpu, dur, done, total, ep in sorted(rows):
        print(f'{arm:44s} {gpu:>3s} {start:%m-%d %H:%M}      '[:66] + ' '.join(f'{hm(dur.get(c)):>8s}' for c in cols)
              + f' {hm(total) + ("" if done else "*"):>7s} {len(ep):6d} {(sum(ep) / len(ep) if ep else 0):7.1f}')
    print('* = arm not finished in this log')


if __name__ == '__main__':
    main()
