#!/usr/bin/env python3
"""Compare the QC configurations with the baselines, and pick one on VALIDATION only.

Arms: the five qc_* configurations (OUT), and from the main study (MAIN_OUT) no
augmentation (none), SCCI balanced any-label (scci_balanced_anylabel) and try9 balanced
any-label without QC (try9_soft_dice_rmmd_balanced_anylabel). One ResNet run each (seed 42,
lib.sh's recipe; checkpoint = best validation AUROC, as train_resnet.py does).

Per arm and split (val, test): AUROC and AUPRC (average precision), overall / I-III / IV-VI,
and the gap I-III minus IV-VI. Groups: patient level, median ITA of the patient's healthy
patches in that split, I-III = ITA > 28 (as quick_ci.py). Uncertainty: 1000 bootstrap
resamples, numpy default_rng(0), resampling patches within each group (so overall and the
gap come from the same resample); bootstrap SD and 95% percentile CI. Test Dice (mean per
patch, nnU-Net arms only) the same way.

Selection: among the qc_* configurations, the highest mean of validation AUROC I-III and
validation AUROC IV-VI (point estimates). Test results are never used. -> OUT/selected.json

Writes OUT/results.csv (long), OUT/results.md, OUT/histories.csv (ResNet per-epoch train/val
loss, val AUROC/AUPRC), OUT/selected.json, OUT/figures/results.png.

  python qc_aug/evaluate.py --out OUT --main_out MAIN_OUT --metadata M
"""
import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'final_paper'))
from quick_ci import CUT, auroc, norm                            # noqa: E402

QC = ['qc_balanced_p', 'qc_balanced_pt', 'qc_balanced_ptd', 'qc_adaptive_pt', 'qc_adaptive_ptd']
LABEL = {'none': 'No augmentation', 'scci_balanced_anylabel': 'SCCI, balanced any-label',
         'try9_soft_dice_rmmd_balanced_anylabel': 'try9, balanced any-label (no QC)',
         'qc_balanced_p': 'QC balanced P', 'qc_balanced_pt': 'QC balanced PT', 'qc_balanced_ptd': 'QC balanced PTD',
         'qc_adaptive_pt': 'QC adaptive PT', 'qc_adaptive_ptd': 'QC adaptive PTD'}
GROUPS = ('overall', 'I-III', 'IV-VI', 'gap')


def auprc(y, s):
    n1 = int(y.sum())
    if n1 == 0 or n1 == len(y):
        return np.nan
    o = np.argsort(-s, kind='stable')
    tp = np.cumsum(y[o])
    return float((tp / np.arange(1, len(y) + 1))[y[o] == 1].sum() / n1)


def light_map(metadata, split):
    rows = [r for r in csv.DictReader(open(metadata, newline='')) if r['split'] == split]
    h, every = defaultdict(list), defaultdict(list)
    for r in rows:
        every[r['patient_id']].append(float(r['ita']))
        if r['label'] == '0':
            h[r['patient_id']].append(float(r['ita']))
    med = {p: statistics.median(h[p] or every[p]) for p in every}
    return {r['image']: med[r['patient_id']] > CUT for r in rows}


def boot(light, cols, fns, B=1000):
    """light: bool array; cols: arrays; fns: {name: f(*cols)}. -> {name: {group: (est, sd, lo, hi)}}."""
    li, di = np.where(light)[0], np.where(~light)[0]

    def all_groups(idx_l, idx_d):
        res = {}
        for name, f in fns.items():
            v = {'overall': f(*[c[np.r_[idx_l, idx_d]] for c in cols]),
                 'I-III': f(*[c[idx_l] for c in cols]) if len(idx_l) else np.nan,
                 'IV-VI': f(*[c[idx_d] for c in cols]) if len(idx_d) else np.nan}
            v['gap'] = v['I-III'] - v['IV-VI']
            res[name] = v
        return res

    est = all_groups(li, di)
    rng = np.random.default_rng(0)
    draws = defaultdict(lambda: defaultdict(list))
    for _ in range(B):
        r = all_groups(rng.choice(li, len(li)) if len(li) else li, rng.choice(di, len(di)) if len(di) else di)
        for name, v in r.items():
            for g, x in v.items():
                if np.isfinite(x):
                    draws[name][g].append(x)
    out = {}
    for name, v in est.items():
        out[name] = {}
        for g, e in v.items():
            d = draws[name][g]
            out[name][g] = (e, float(np.std(d, ddof=1)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))) \
                if np.isfinite(e) and len(d) > 1 else (e, np.nan, np.nan, np.nan)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--main_out', required=True)
    ap.add_argument('--metadata', required=True)
    ap.add_argument('--baselines', nargs='*', default=['none', 'scci_balanced_anylabel',
                                                         'try9_soft_dice_rmmd_balanced_anylabel'])
    a = ap.parse_args()
    out, main_out = Path(a.out), Path(a.main_out)
    arms = [(b, main_out / b) for b in a.baselines] + [(c, out / c) for c in QC]
    lights = {s: light_map(a.metadata, s) for s in ('val', 'test')}
    res, hist = {}, []
    for name, d in arms:
        mj = d / 'resnet' / 'metrics.json'
        if not mj.exists():
            print(f'{name}: no ResNet results ({d})')
            continue
        h = json.load(open(mj)).get('history', {})
        for e in range(len(h.get('train_loss', []))):
            hist.append({'arm': name, 'epoch': e + 1, **{k: h[k][e] for k in h}})
        for split in ('val', 'test'):
            P = [(lights[split][norm(r['image'])], int(r['true_label']), float(r['prob_erythema']))
                 for r in csv.DictReader(open(d / 'resnet' / f'{split}_predictions.csv', newline=''))]
            L, y, s = (np.array(c) for c in zip(*P))
            res[(name, split)] = boot(L.astype(bool), [y.astype(float), s], {'AUROC': auroc, 'AUPRC': auprc})
        dj, mp = d / 'dice.json', d / 'nnUNet' / 'raw' / 'Dataset600_GVHD' / 'case_mapping.csv'
        if dj.exists() and mp.exists():
            img = {r['case_id']: norm(r['image']) for r in csv.DictReader(open(mp, newline=''))}
            D = [(lights['test'][img[e['case_id']]], e['dice']) for e in json.load(open(dj))['per_patch']]
            L, v = (np.array(c) for c in zip(*D))
            res[(name, 'test')].update(boot(L.astype(bool), [v.astype(float)], {'Dice': np.mean}))

    # ---- selection on validation
    score = {}
    for c in QC:
        if (c, 'val') in res:
            v = res[(c, 'val')]['AUROC']
            score[c] = (v['I-III'][0] + v['IV-VI'][0]) / 2
    best = max(score, key=lambda c: score[c]) if score else None
    (out / 'selected.json').write_text(json.dumps({
        'rule': 'max over qc_* configurations of (val AUROC I-III + val AUROC IV-VI) / 2; test not used',
        'scores': score, 'best': best, 'complete': len(score) == len(QC)}, indent=1))

    # ---- tables
    rows = []
    for (name, split), m in res.items():
        for metric, v in m.items():
            for g in GROUPS:
                e, sd, lo, hi = v[g]
                rows.append({'arm': name, 'split': split, 'metric': metric, 'group': g,
                             'estimate': e, 'boot_sd': sd, 'ci_lo': lo, 'ci_hi': hi})
    with open(out / 'results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['arm', 'split', 'metric', 'group', 'estimate', 'boot_sd', 'ci_lo', 'ci_hi'])
        w.writeheader()
        w.writerows(rows)
    if hist:
        with open(out / 'histories.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(hist[0]))
            w.writeheader()
            w.writerows(hist)
    cell = lambda v: '—' if not np.isfinite(v[0]) else (
        f'{v[0]:.3f} ± {v[1]:.3f} [{v[2]:.3f}, {v[3]:.3f}]' if np.isfinite(v[1]) else f'{v[0]:.3f}')
    L = ['# QC augmentation experiment: results', '',
         'Estimate ± bootstrap SD [95% CI]; patient-level groups (I–III = ITA > 28); one ResNet run '
         '(seed 42) per arm. Selection uses validation only.', '',
         '## Selection (validation, mean of AUROC I–III and IV–VI)', '', '| config | score |', '|---|---:|']
    L += [f'| {LABEL[c]}{" **(selected)**" if c == best else ""} | {s:.4f} |' for c, s in score.items()]
    for split in ('val', 'test'):
        for metric in ('AUROC', 'AUPRC', 'Dice'):
            have = [(n, res[(n, split)][metric]) for n, _ in arms if (n, split) in res and metric in res[(n, split)]]
            if not have:
                continue
            L += ['', f'## {metric}, {split}', '', '| arm | overall | I–III | IV–VI | gap (I–III − IV–VI) |',
                  '|---|---|---|---|---|']
            L += [f'| {LABEL.get(n, n)} | ' + ' | '.join(cell(v[g]) for g in GROUPS) + ' |' for n, v in have]
    (out / 'results.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    shown = [n for n, _ in arms if (n, 'val') in res]
    colors = ['#737373', '#e0a000', '#9e9e9e', '#257de0', '#2e9e5b', '#7b4fc9', '#c2185b', '#00897b']
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, split in zip(axes, ('val', 'test')):
        w = 0.8 / max(len(shown), 1)
        for j, n in enumerate(shown):
            for i, g in enumerate(('overall', 'I-III', 'IV-VI')):
                e, _, lo, hi = res[(n, split)]['AUROC'][g]
                if not np.isfinite(e):
                    continue
                x = i - 0.4 + w * (j + 0.5)
                ax.errorbar(x, e, yerr=[[e - lo], [hi - e]] if np.isfinite(lo) else None, fmt='o', ms=4,
                            color=colors[j % len(colors)], label=LABEL.get(n, n) if i == 0 else None)
        ax.set_xticks(range(3), ['Overall', 'I–III', 'IV–VI'])
        ax.set_title(f'ResNet AUROC, {split}', fontsize=9)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    (out / 'figures').mkdir(exist_ok=True)
    fig.savefig(out / 'figures' / 'results.png', dpi=200)
    print('wrote', out / 'results.md', out / 'figures' / 'results.png')


if __name__ == '__main__':
    main()
