#!/usr/bin/env python3
"""Training losses of the SCCI + unlabeled run (run_scci_unlab.sh), and whether each has levelled off.

  python final_paper/scci_loss_plot.py

Reads LOG below: SCCI's own log (utility.Logger writes ./experiment/<log.save>/log.txt, and
run_scci_unlab.sh runs SCCI inside WORK = /XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/scci_unlab,
launch.sh's WORK and the script's default, with log.save = gvhd_scci_unlab). Every
print_every steps it has one line:  Epoch 012[0034560]: PairedL_degrad: 0.012345, ...
Other lines (config dump) are skipped; a resumed run appends to the same file.

Writes scci_losses.png and scci_losses.csv (per-epoch means) next to the log:
one panel per loss, faint line = every logged value, dots = per-epoch mean.
Prints per loss: the mean of the last 20% of epochs vs the 20% before (relative change) and
the slope over the last 20% (relative change per epoch). Reconstruction-type losses
(degrad, color, latent, contra) that still drop by more than ~1-2% at the end are still
learning; GAN losses (gan_gen, discriminator) oscillate, so check they stay in a stable band.
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                                 # noqa: E402
import numpy as np                                                              # noqa: E402

LOG = Path('/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/scci_unlab/experiment/gvhd_scci_unlab/log.txt')
LINE = re.compile(r'^Epoch (\d+)\[(\d+)\]: (.+)$')


def parse(path):
    """{loss: [(epoch, step, value)]}; a step logged twice (resumed run) keeps the last value."""
    seen = {}
    for line in open(path, errors='replace'):
        m = LINE.match(line.strip())
        if not m:
            continue
        ep, step = int(m.group(1)), int(m.group(2))
        for item in m.group(3).split(', '):
            k, _, v = item.rpartition(': ')
            try:
                seen[(k, step)] = (ep, float(v))
            except ValueError:
                pass
    out = defaultdict(list)
    for (k, step), (ep, v) in sorted(seen.items(), key=lambda x: x[0][1]):
        out[k].append((ep, step, v))
    return out


def per_epoch(rows):
    by = defaultdict(list)
    for ep, step, v in rows:
        if np.isfinite(v):
            by[ep].append((step, v))
    eps = sorted(by)
    return (np.array(eps), np.array([np.mean([s for s, _ in by[e]]) for e in eps]),
            np.array([np.mean([v for _, v in by[e]]) for e in eps]))


def trend(means):
    """(relative change of the last 20% of epochs vs the 20% before, relative slope per epoch)."""
    k = max(2, len(means) // 5)
    if len(means) < 2 * k:
        return None, None
    last, prev = means[-k:], means[-2 * k:-k]
    scale = abs(np.mean(prev)) or 1.0
    return (np.mean(last) - np.mean(prev)) / scale, np.polyfit(np.arange(k), last, 1)[0] / scale


def main():
    log = Path(sys.argv[1]) if len(sys.argv) > 1 else LOG      # optional: another log.txt
    if not log.exists():
        sys.exit(f'{log} not found. Find it with:\n  find /XXXX-31/XXXX-11/XXXX-1/workspace-2 -path '
                 f'"*gvhd_scci_unlab*/log.txt"\nand pass it: python {sys.argv[0]} PATH')
    d = parse(log)
    if not d:
        sys.exit(f'{log}: no "Epoch NNN[step]: ..." lines')
    losses = sorted(d)
    out = log.parent / 'scci_losses.png'

    cols = 3
    fig, axes = plt.subplots(-(-len(losses) // cols), cols, figsize=(5 * cols, 3.2 * -(-len(losses) // cols)),
                             squeeze=False)
    table = []
    for ax, k in zip(axes.flat, losses):
        _, step, v = map(np.array, zip(*d[k]))
        e, s, m = per_epoch(d[k])
        ax.plot(step, v, color='C0', alpha=0.15, lw=0.6)
        ax.plot(s, m, 'o-', color='C0', ms=2.5, lw=1.4)
        for b in s[1:]:
            ax.axvline(b, color='0.85', lw=0.4, ls='--', zorder=0)
        lo, hi = np.nanpercentile(v, [1, 99])                  # keep spikes from flattening the curve
        if np.isfinite(lo) and hi > lo:
            ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
        ax.set_title(k, fontsize=10)
        ax.set_xlabel('step', fontsize=8)
        ax.tick_params(labelsize=7)
        table.append((k, len(e), m[-1] if len(m) else np.nan) + trend(m))
    for ax in list(axes.flat)[len(losses):]:
        ax.axis('off')
    fig.suptitle(f'SCCI + unlabeled: {log}', fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)

    with open(out.with_suffix('.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['loss', 'epoch', 'mean'])
        for k in losses:
            for e, _, m in zip(*per_epoch(d[k])):
                w.writerow([k, e, m])

    steps = np.array(sorted({s for rows in d.values() for _, s, _ in rows}))
    gap = int(np.median(np.diff(steps))) if len(steps) > 1 else 0
    print(f'log: {log}\n{len(steps)} logged steps (one every {gap} training steps, = print_every; '
          f'steps {steps[0]} to {steps[-1]}); every one is plotted')
    print(f'{"loss":24s} {"epochs":>6s} {"last epoch":>11s} {"last20% vs prev":>16s} {"slope/epoch":>12s}')
    for k, n, last, r, sl in table:
        print(f'{k:24s} {n:6d} {last:11.4f} {"—" if r is None else f"{100 * r:+.1f}%":>16s} '
              f'{"—" if sl is None else f"{100 * sl:+.2f}%":>12s}')
    print(f'\nwrote {out} and {out.with_suffix(".csv")}')


if __name__ == '__main__':
    main()
