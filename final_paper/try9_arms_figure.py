#!/usr/bin/env python3
"""try9 augmentation arms side by side: No aug. vs Ours balanced, random, disease-only,
balanced P/T swaps (healthy donors) and balanced P/T/mu swaps, v1 and v2 (run_swaps.sh), AUROC and mean patch Dice, overall / FST I-III / FST IV-VI.

Numbers come from arm_ci.arm_cis, so every estimate and +- SD equals the
tab:fst_stratified cells (patient-level bins, I-III = ITA > 28; percentile bootstrap over
test patches, 1000 resamples, default_rng(0); one CI per arm, not paired).
Error bars in the figure: 95% CI.

  python final_paper/try9_arms_figure.py OUT
Prints the numbers (estimate +- SD [95% CI]) and a LaTeX block in the table's format,
writes OUT/figures/try9_arms.{pdf,png}. An arm without results is listed and left out.
"""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from arm_ci import CUT, ROOT, arm_cis

M = 'try9_soft_dice_rmmd'
ARMS = [('none', 'No aug.', '#737373'),
        (f'{M}_balanced_anylabel', 'Ours, balanced', '#257de0'),
        (f'{M}_random', 'Ours, random', '#e0a000'),
        (f'{M}_disease', 'Ours, disease only', '#c2185b'),
        (f'{M}_balanced_healthy_pt', 'Ours, balanced P/T (healthy)', '#2e9e5b'),
        (f'{M}_balanced_anylabel_ptd', 'Ours, balanced P/T/μ', '#7b4fc9'),
        (f'{M}_random_healthy_pt', 'Ours, random P/T (healthy)', '#8fd19e'),
        (f'{M}_random_ptd', 'Ours, random P/T/μ', '#c3aef0'),
        (f'{M}_balanced_anylabel_pt', 'Ours, balanced P/T (any label)', '#1f8a8a'),
        (f'{M}_balanced_anylabel_pt_v2', 'Ours, balanced P/T v2', '#0b6e4f'),
        (f'{M}_balanced_anylabel_ptd_v2', 'Ours, balanced P/T/μ v2', '#4a2a8a')]
COLS = ['Overall', 'I–III', 'IV–VI']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--metadata', default=f'{ROOT}/XXXX-34')
    a = ap.parse_args()
    out = Path(a.out)

    test = [r for r in csv.DictReader(open(a.metadata, newline='')) if r['split'] == 'test']
    healthy, allp = defaultdict(list), defaultdict(list)
    for r in test:
        allp[r['patient_id']].append(float(r['ita']))
        if r['label'] == '0':
            healthy[r['patient_id']].append(float(r['ita']))
    pmed = {p: statistics.median(healthy[p] or allp[p]) for p in allp}
    light = {r['image']: pmed[r['patient_id']] > CUT for r in test}       # patient level, as the table

    res = {}
    for arm, label, _ in ARMS:
        if not (out / arm).is_dir():
            print(f'missing: {out / arm}')
            continue
        res[arm] = arm_cis(out / arm, light, light)
    print('estimate ± SD [95% CI]; patient-level bins, I–III = ITA > 28')
    for arm, label, _ in ARMS:
        if arm in res:
            print(f'{label:20s} ' + '  '.join(
                f'{c[0]:.3f} ± {c[3]:.3f} [{c[1]:.3f}, {c[2]:.3f}]' if c else '—' for c in res[arm]))
    print('\n% LaTeX rows (AUROC overall, I-III, IV-VI, Dice overall, I-III, IV-VI)')
    for arm, label, _ in ARMS:
        if arm in res:
            print(label + ''.join(f'\n& {c[0]:.3f} $\\pm$ {c[3]:.3f}' if c else '\n& ' for c in res[arm]) + ' \\\\')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    shown = [x for x in ARMS if x[0] in res]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    width = 0.8 / len(shown)
    for ax, (k0, title) in zip(axes, ((0, 'Classification AUROC'), (3, 'Segmentation Dice'))):
        for j, (arm, label, color) in enumerate(shown):
            for i in range(3):
                c = res[arm][k0 + i]
                if not c:
                    continue
                x = i - 0.4 + width * (j + 0.5)
                ax.errorbar(x, c[0], yerr=[[c[0] - c[1]], [c[2] - c[0]]], fmt='o', ms=4.5,
                            color=color, ecolor=color, elinewidth=1.2, capsize=0,
                            mec='white', mew=0.6, label=label if i == 0 else None)
        ax.set_xticks(range(3), COLS)
        ax.set_title(title, fontsize=9)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, axis='x')
    axes[0].set_ylabel('estimate (95% CI)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=min(len(shown), 3), frameon=False)
    fig.text(0.5, 0.17, 'Fitzpatrick groups from the patient\'s median healthy-patch ITA (I–III = ITA > 28°)',
             ha='center', fontsize=7, color='#737373')
    fig.tight_layout(rect=(0, 0.21, 1, 1))
    (out / 'figures').mkdir(exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(out / 'figures' / f'try9_arms.{ext}', dpi=300)
    print('wrote', out / 'figures' / 'try9_arms.{pdf,png}')


if __name__ == '__main__':
    main()
