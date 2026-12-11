#!/usr/bin/env python3
"""Paper figure: ROC curves for Fitzpatrick I-III (a) and IV-VI (b), each with its AUROC [95% CI]
written below, and segmentation Dice with 95% CIs (c), for No aug., SCCI and Ours. One legend.
Below each panel: p for Ours vs. the arm before it; Ours' AUROC is bold only when it is higher
at p < 0.05.

  python final_paper/roc_figure.py OUT

OUT = run.sh output dir. Arms (default, --arms ARM=LABEL ... to change; the last one is
"Ours" and is compared with the one before it):
  none=No aug.  scci_balanced_anylabel=SCCI  try9_soft_dice_rmmd_balanced_anylabel=Ours
Writes OUT/figures/roc_dice.{pdf,png} (--fig STEM to change) and prints every number shown.
If an arm has no dice.json yet (nnU-Net still training), panel c says so.

Tone groups: patient level, median ITA of the patient's healthy test patches; I-III = ITA > 28
(Chardon et al. 1991; Del Bino & Bernerd 2013), as in breakdown.py / stats.py.
Statistics: the paired patient-cluster bootstrap of aug_pipeline/stats.py (Field & Welsh 2007):
resample test patients with replacement within each tone group, keep all their patches,
same resamples for every arm, numpy default_rng(0), --n_boot 10000 (stats.py's default, so the
CIs and p-values equal the "cluster CI" / "cluster p" columns of stats.md). 95% CI = 2.5/97.5
percentiles; two-sided p = 2 min(#(D*<=0)+1, #(D*>=0)+1) / (B+1) (Davison & Hinkley 1997).
Nominal p: no multiple-comparison adjustment. Resamples where AUROC is undefined (no patient
with erythema drawn) are dropped and counted.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'aug_pipeline'))
from breakdown import group, test_patients                       # noqa: E402
from stats import Metric, boot, cluster_weights, summarise      # noqa: E402

ROOT = '/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease'
DEFAULT_ARMS = ['none=No aug.', 'scci_balanced_anylabel=SCCI', 'try9_soft_dice_rmmd_balanced_anylabel=Ours']
# No aug. = neutral gray, dashed; SCCI = categorical slot 2, dash-dot; Ours = slot 1, solid
STYLE = [('#737373', (0, (4, 2))), ('#f47230', (0, (6, 2, 1.5, 2))), ('#257de0', '-')]
INK, INK2 = '#1f1f1f', '#737373'
GROUPS = [('1-3', 'I–III'), ('4-6', 'IV–VI')]


def norm(p):
    return '/'.join(str(p).split('/')[-2:])


def load(out, arms, kind, pf):
    """Metric (as in stats.py) for 'auroc' or 'dice', or None if an arm has no results."""
    data = {}
    for arm in arms:
        d = Path(out) / arm
        if kind == 'auroc':
            f = d / 'resnet' / 'test_predictions.csv'
            if not f.exists():
                sys.exit(f'no {f}')
            data[arm] = {norm(r['image']): (r['patient_id'], int(r['true_label']), float(r['prob_erythema']))
                         for r in csv.DictReader(open(f, newline=''))}
        else:
            f, mp = d / 'dice.json', d / 'nnUNet' / 'raw' / 'Dataset600_GVHD' / 'case_mapping.csv'
            if not (f.exists() and mp.exists()):
                print(f'note: no {f}; panel c left empty')
                return None
            img = {r['case_id']: norm(r.get('image') or r.get('source_image'))
                   for r in csv.DictReader(open(mp, newline=''))}
            data[arm] = {img[e['case_id']]: (e['patient_id'], 1, float(e['dice']))
                         for e in json.load(open(f))['per_patch']}
    images = sorted(data[arms[0]])
    for arm in arms:
        if sorted(data[arm]) != images:
            sys.exit(f'{arm}: {kind} test items differ from {arms[0]}')
    first = data[arms[0]]
    pid = np.array([first[i][0] for i in images])
    y = np.array([first[i][1] for i in images])
    vals = {a: np.array([data[a][i][2] for i in images]) for a in arms}
    return Metric(kind, vals, y, pid, np.array([group(pf[q]) for q in pid]))


def roc_w(y, s, W):
    """Weighted ROC for each weight row of W: fpr, tpr arrays (rows, k+1), starting at 0."""
    o = np.argsort(-s, kind='stable')
    s, y, W = s[o], y[o], W[:, o]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]           # end of each tie block
    tp, fp = np.cumsum(W * y, 1)[:, last], np.cumsum(W * (1 - y), 1)[:, last]
    with np.errstate(invalid='ignore', divide='ignore'):
        tpr, fpr = tp / tp[:, -1:], fp / fp[:, -1:]
    z = np.zeros((len(W), 1))
    return np.hstack([z, fpr]), np.hstack([z, tpr])


def ci(v):
    v = v[np.isfinite(v)]
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def fp(p):
    return 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--arms', nargs='+', default=DEFAULT_ARMS, metavar='ARM=LABEL')
    ap.add_argument('--metadata', default=f'{ROOT}/XXXX-34')
    ap.add_argument('--n_boot', type=int, default=10000)
    ap.add_argument('--fig', help='output path without extension (default OUT/figures/roc_dice)')
    a = ap.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.ticker
    import matplotlib.pyplot as plt
    from matplotlib.transforms import blended_transform_factory

    _, patients = test_patients(a.metadata)
    pf = {q: v['fitzpatrick'] for q, v in patients.items()}
    arms = [s.partition('=') for s in a.arms]
    names, labels = [x[0] for x in arms], [x[2] or x[0] for x in arms]
    style = dict(zip(names, (STYLE * 3)[-len(names):]))          # Ours always gets slot 1
    A, B = names[-1], names[-2]                                   # Ours vs the arm before it

    res = {}
    for kind in ('auroc', 'dice'):
        M = load(a.out, names, kind, pf)
        if M is None:
            continue
        ones = np.ones((1, len(M.y)))
        full = {n: {s: float(v[0]) for s, v in M.stat(n, ones).items()} for n in names}
        cb = boot(M, names, lambda rng, b: cluster_weights(M.pid, M.grp, rng, b), a.n_boot)
        res[kind] = (M, full, cb)

    # ------------------------------------------------------------------ print
    print(f'Patient-level tone groups (I-III = ITA > 28). Patient-cluster bootstrap, {a.n_boot} resamples, '
          'default_rng(0) (= stats.md "cluster" columns when n_boot = 10000). Nominal p.')
    for kind, (M, full, cb) in res.items():
        print(f'\n{kind.upper()}' + ('' if kind == 'auroc' else ' (mean per erythema patch)'))
        for sub, gname in [('overall', 'Overall')] + GROUPS:
            m = M.grp == sub if sub != 'overall' else np.ones(len(M.y), bool)
            print(f'  {gname}: {m.sum()} patches, {len(set(M.pid[m]))} patients '
                  f'({len(set(M.pid[m & (M.y == 1)]))} with erythema)')
            for n, lab in zip(names, labels):
                lo, hi = ci(cb[n][sub])
                print(f'    {lab:10s} {full[n][sub]:.4f} [{lo:.4f}, {hi:.4f}]')
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    d = full[names[j]][sub] - full[names[i]][sub]
                    s = summarise(cb[names[j]][sub] - cb[names[i]][sub])
                    print(f'    {labels[j]} - {labels[i]:10s} delta {d:+.4f} [{s["ci"][0]:+.4f}, {s["ci"][1]:+.4f}]'
                          f'  p {s["p"]:.4f}  ({s["n_valid"]} valid resamples)')

    # ------------------------------------------------------------------ figure
    plt.rcParams.update({'font.size': 7.5, 'font.family': 'sans-serif', 'axes.linewidth': 0.6,
                         'axes.edgecolor': '#9c9c9c', 'xtick.color': '#5c5c5c', 'ytick.color': '#5c5c5c',
                         'xtick.labelcolor': INK, 'ytick.labelcolor': INK})
    # three equal square panels with equal gaps (inches)
    W, H, side, gap, left, bottom = 7.2, 3.5, 1.7, 0.7, 0.55, 1.3
    fig = plt.figure(figsize=(W, H))
    axes = [fig.add_axes([(left + k * (side + gap)) / W, bottom / H, side / W, side / H]) for k in range(3)]

    def below(ax, rows, note):
        """Small table under the x label: (label, value, bold) rows, then one centred note."""
        for i, (lab, val, bold) in enumerate(rows):
            kw = dict(xy=(0.5, 0), xycoords='axes fraction', textcoords='offset points', va='top',
                      fontsize=7, color=INK, fontweight='bold' if bold else 'normal')
            ax.annotate(lab, xytext=(-14, -30 - 9.5 * i), ha='right', **kw)
            ax.annotate(val, xytext=(-8, -30 - 9.5 * i), ha='left', **kw)
        ax.annotate(note, xy=(0.5, 0), xycoords='axes fraction', xytext=(0, -32 - 9.5 * len(rows)),
                    textcoords='offset points', ha='center', va='top', fontsize=7, color=INK2)

    def title(ax, t):
        ax.set_title(t, fontweight='bold', fontsize=8.5, color=INK, pad=8)

    # a, b: ROC curves; AUROC [95% CI] table below.
    # Ours' AUROC is bold only when it is higher than the comparator at p < 0.05.
    M, full, cb = res['auroc']
    for ax, (sub, gname) in zip(axes, GROUPS):
        m = M.grp == sub
        y = M.y[m]
        ax.plot([0, 1], [0, 1], color='#c8c8c8', lw=0.7, ls=':', zorder=1)
        for k, n in enumerate(names):
            col, ls = style[n]
            f, t = roc_w(y, M.vals[n][m], np.ones((1, m.sum())))
            ax.plot(f[0], t[0], color=col, ls=ls, lw=1.4, zorder=3 + k)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
        ax.set_xticklabels(['0.0', '0.5', '1.0']); ax.set_yticklabels(['0.0', '0.5', '1.0'])
        ax.set_xlabel('False positive rate', color=INK)
        ax.set_ylabel('True positive rate', color=INK)
        ax.tick_params(length=2, width=0.6)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        title(ax, f'FST {gname}')
        pv = summarise(cb[A][sub] - cb[B][sub])['p']
        win = full[A][sub] > full[B][sub] and pv < 0.05
        below(ax, [(f'{lab} AUROC', '{:.3f} [{:.3f}, {:.3f}]'.format(full[n][sub], *ci(cb[n][sub])), n == A and win)
                   for n, lab in zip(names, labels)],
              f'{labels[-1]} vs. {labels[-2]}: {fp(pv)}')

    # c: Dice, point + 95% CI per arm
    axc = axes[2]
    title(axc, 'Segmentation')
    if 'dice' in res:
        D, dfull, dcb = res['dice']
        tr = blended_transform_factory(axc.transAxes, axc.transData)
        yb = 0
        for sub, gname in [('overall', 'Overall')] + GROUPS:
            axc.text(0, yb, gname, transform=tr, fontweight='bold', va='center', ha='left', color=INK)
            for k, n in enumerate(names):
                yy = yb - 1 - 0.85 * k
                lo, hi = ci(dcb[n][sub])
                axc.plot([lo, hi], [yy, yy], color=style[n][0], lw=1.3, solid_capstyle='butt', zorder=2)
                axc.plot(dfull[n][sub], yy, 'o', ms=4.5, color=style[n][0], mec='white', mew=0.6, zorder=3)
            yb -= 1 + 0.85 * len(names) + 0.5
        axc.set_ylim(yb + 0.6, 0.7)
        axc.set_yticks([])
        for sp in ('top', 'right', 'left'):
            axc.spines[sp].set_visible(False)
        axc.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, steps=[1, 2, 2.5, 5], min_n_ticks=3))
        axc.tick_params(length=2, width=0.6)
        axc.set_xlabel('Dice (95% CI)', color=INK)
        pv = summarise(dcb[A]['overall'] - dcb[B]['overall'])['p']
        below(axc, [], f'Overall Dice, {labels[-1]} vs. {labels[-2]}: {fp(pv)}')
    else:
        axc.axis('off')
        axc.text(0.5, 0.5, 'Dice pending\n(no dice.json yet)', transform=axc.transAxes,
                 ha='center', va='center', color=INK2)

    for ax, letter in zip(axes, 'abc'):                          # panel letters, same offset
        fig.text(ax.get_position().x0 - 0.45 / W, (bottom + side + 0.27) / H, letter,
                 fontweight='bold', fontsize=10, color=INK, va='bottom')

    # one legend for the whole figure
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=style[n][0], ls=style[n][1], lw=1.4) for n in names]
    fig.legend(handles, labels, loc='lower center', ncol=len(names), frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=2.6, columnspacing=2.2, labelcolor=INK)

    stem = Path(a.fig) if a.fig else Path(a.out) / 'figures' / 'roc_dice'
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f'{stem}.pdf', bbox_inches='tight')
    fig.savefig(f'{stem}.png', dpi=300, bbox_inches='tight')
    print(f'\nwrote {stem}.pdf and {stem}.png')


if __name__ == '__main__':
    main()
