#!/usr/bin/env python3
"""Quick 95% CIs per arm: AUROC and mean patch Dice, overall / F I-III / F IV-VI.
(The former quick_ci.py, kept for the pipeline's per-arm .md summaries (--rows / --md in
run_scci_unlab.sh, run_swaps.sh, run_disease.sh) and arm_cis (try9_arms_figure.py).
The paper tables are final_paper/quick_ci.py.)

  python final_paper/arm_ci.py OUT [OUT ...]             # plain table, every arm
  (prints every arm as estimate +- bootstrap SD [95% CI], then the LaTeX table)

OUT = a run.sh / run_blend.sh output dir. I-III = ITA > 28 (Chardon 1991; Del Bino & Bernerd 2013).
  --level patient (default): patient's group = median ITA of their healthy test patches
  --level patch            : each patch's own ITA (the old table's bins)
  --auroc_level / --dice_level override --level for one metric.
LaTeX table (always printed; tab:fst_stratified; cells = estimate +- bootstrap SD), in the
  tables of TABLES below (main + pigmentation-only; edit it to change rows / arms). An arm without results yet
  (e.g. nnU-Net still training) gives empty cells. Every method is compared with No
  Augmentation on the same test patches (paired bootstrap, 1000 resamples): bold = 95% CI
  of the difference above 0 (significant increase), underline = below 0 (significant
  decline). The differences are printed before the table.
  --rows ARM=LABEL ... replaces TABLES by one flat table (no bold / underline).
--md FILE: the same rows as a markdown table (estimate [95% CI]).
CI: percentile bootstrap over patches, 1000 resamples, numpy default_rng(0) per CI
(the method of breakdown.py and the old table). One CI per arm, not paired between arms.
"""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = '/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease'
CUT = 28.0
MAIN_CAPTION = r"""\caption{Disease classification and segmentation performance with 20\%
training-set augmentation using balanced any-label and random sampling
strategies, compared with no augmentation and a balanced image duplication
baseline. SCCI performs pigmentation swaps (P), while our framework
uses pigmentation, texture, and disease swaps (PTD).
Fitzpatrick skin types are estimated from patient-level median ITA
of healthy patches and grouped into I--III ($\mathrm{ITA}>28^\circ$)
and IV--VI ($\mathrm{ITA}\leq28^\circ$).
Values denote test-set estimates $\pm$ standard deviation over
1000 bootstrap resamples of the test patches.
A matched pigmentation-only comparison is provided in
Table~\ref{tab:pigmentation_augmentation}.}"""
PIG_CAPTION = r"""\caption{Matched comparison of pigmentation-only augmentation (P)
using SCCI and our framework, with 20\% training-set augmentation
under balanced any-label and random sampling strategies.
Both methods use the same sampling strategy and augmentation budget.
Fitzpatrick skin-type groupings and bootstrap statistics follow
Table~\ref{tab:fst_stratified}.}"""
NONE = ('none', 'No Augmentation', False)
DUP = ('dup_balanced', 'Duplication', False)
SCCI_BAL = ('scci_unlab_balanced_anylabel', r'\cite{scci_yang} (P)', False)
SCCI_RND = ('scci_unlab_random', r'\cite{scci_yang} (P)', False)
# (caption, label, [(section title or None, [(arm, LaTeX label, is ours)])])
TABLES = [
    (MAIN_CAPTION, 'tab:fst_stratified', [
        (None, [NONE]),
        ('Balanced augmentation', [DUP, SCCI_BAL,
                                   ('try9_soft_dice_rmmd_balanced_anylabel_ptd', 'Ours (PTD)', True)]),
        ('Random augmentation', [SCCI_RND, ('try9_soft_dice_rmmd_random_ptd', 'Ours (PTD)', True)])]),
    (PIG_CAPTION, 'tab:pigmentation_augmentation', [
        (None, [NONE]),
        ('Balanced augmentation', [DUP, SCCI_BAL,
                                   ('try9_soft_dice_rmmd_balanced_anylabel', 'Ours (P)', True)]),
        ('Random augmentation', [SCCI_RND, ('try9_soft_dice_rmmd_random', 'Ours (P)', True)])]),
]
COLS = ['AUROC overall', 'AUROC I-III', 'AUROC IV-VI', 'Dice overall', 'Dice I-III', 'Dice IV-VI']


def auroc(y, s):
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]            # average ranks (ties)
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ci(fn, cols, n_boot=1000):
    """(estimate, lo, hi, bootstrap SD) or None."""
    cols = [np.asarray(c, float) for c in cols]
    n = len(cols[0])
    if n == 0:
        return None
    est = fn(*cols)
    if not np.isfinite(est):
        return None
    rng, v = np.random.default_rng(0), []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        x = fn(*[c[i] for c in cols])
        if np.isfinite(x):
            v.append(x)
    return est, np.percentile(v, 2.5), np.percentile(v, 97.5), float(np.std(v, ddof=1))


def norm(p):
    return '/'.join(str(p).split('/')[-2:])


def arm_cis(d, light_auroc, light_dice):
    """[6 x (est, lo, hi) or None] for one arm dir."""
    row = [None] * 6
    pred = d / 'resnet' / 'test_predictions.csv'
    if pred.exists():
        P = [(norm(r['image']), int(r['true_label']), float(r['prob_erythema']))
             for r in csv.DictReader(open(pred, newline=''))]
        for k, keep in enumerate((lambda i: True, lambda i: light_auroc[i], lambda i: not light_auroc[i])):
            q = [(y, s) for i, y, s in P if keep(i)]
            row[k] = ci(auroc, [[y for y, _ in q], [s for _, s in q]])
    dj, mp = d / 'dice.json', d / 'nnUNet' / 'raw' / 'Dataset600_GVHD' / 'case_mapping.csv'
    if dj.exists() and mp.exists():
        img = {r['case_id']: norm(r.get('image') or r.get('source_image')) for r in csv.DictReader(open(mp, newline=''))}
        D = [(img[e['case_id']], e['dice']) for e in json.load(open(dj))['per_patch']]
        for k, keep in enumerate((lambda i: True, lambda i: light_dice[i], lambda i: not light_dice[i])):
            row[3 + k] = ci(np.mean, [[x for i, x in D if keep(i)]])
    return row


def preds(d):
    """{image: (label, score)} from an arm's ResNet test predictions, or None."""
    f = d / 'resnet' / 'test_predictions.csv'
    if not f.exists():
        return None
    return {norm(r['image']): (int(r['true_label']), float(r['prob_erythema']))
            for r in csv.DictReader(open(f, newline=''))}


def dices(d):
    """{image: Dice} from an arm's nnU-Net per-patch Dice, or None."""
    dj, mp = d / 'dice.json', d / 'nnUNet' / 'raw' / 'Dataset600_GVHD' / 'case_mapping.csv'
    if not (dj.exists() and mp.exists()):
        return None
    img = {r['case_id']: norm(r.get('image') or r.get('source_image')) for r in csv.DictReader(open(mp, newline=''))}
    return {img[e['case_id']]: e['dice'] for e in json.load(open(dj))['per_patch']}


def paired_diff(a, b, keep=lambda i: True, n_boot=1000):
    """metric(a) - metric(b) on the same test patches: (estimate, lo, hi). a, b: arm
    predictions {image: (label, score)} -> AUROC, or {image: Dice} -> mean Dice."""
    ims = sorted(i for i in a.keys() & b.keys() if keep(i))
    if isinstance(next(iter(a.values())), tuple):
        y = np.array([a[i][0] for i in ims])
        xa, xb = np.array([a[i][1] for i in ims]), np.array([b[i][1] for i in ims])
        m = lambda j: auroc(y[j], xa[j]) - auroc(y[j], xb[j])
    else:
        xa, xb = np.array([a[i] for i in ims]), np.array([b[i] for i in ims])
        m = lambda j: xa[j].mean() - xb[j].mean()
    est = m(np.arange(len(ims)))
    rng, v = np.random.default_rng(0), []
    for _ in range(n_boot):
        x = m(rng.integers(0, len(ims), len(ims)))
        if np.isfinite(x):
            v.append(x)
    return est, np.percentile(v, 2.5), np.percentile(v, 97.5)


def latex(caption, label, sections, levels, bold=frozenset(), under=frozenset()):
    """Compact table, one line per method: AUROC and Dice, each overall / I-III / IV-VI.
    sections: [(title, [(label, 6 cells, row id)])]; bold: {(row id, column)}."""
    f3 = lambda x: f'{x:.3f}'.replace('0.', '.', 1)
    def cell(c, rid, k):
        if not c:
            return '--'
        e = f3(c[0])
        e = f'\\textbf{{{e}}}' if (rid, k) in bold else f'\\underline{{{e}}}' if (rid, k) in under else e
        return e + f' $\\pm$ {f3(c[3])}'

    lv = {'patient': 'patient-level', 'patch': 'patch-level'}
    L = [r'\begin{table}[H]', caption, f'\\label{{{label}}}', r'\centering', r'\small',
         r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{lcccccc}', r'\toprule',
         r'& \multicolumn{3}{c}{\textbf{AUROC}} & \multicolumn{3}{c}{\textbf{Dice}} \\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
         r'\textbf{Augmentation} & Overall & I--III & IV--VI & Overall & I--III & IV--VI \\']
    for title, rows in sections:
        L.append(r'\midrule')
        if title:
            L.append(f'\\multicolumn{{7}}{{l}}{{\\textit{{{title}}}}} \\\\')
        for label, c, rid in rows:
            L.append(f'{label} & ' + ' & '.join(cell(c[k], rid, k) for k in range(6)) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', nargs='+')
    ap.add_argument('--level', choices=['patient', 'patch'], default='patient')
    ap.add_argument('--auroc_level', choices=['patient', 'patch'])
    ap.add_argument('--dice_level', choices=['patient', 'patch'])
    ap.add_argument('--latex', action='store_true', help='no effect: the LaTeX table is always printed')
    ap.add_argument('--rows', nargs='+', metavar='ARM=LABEL', help='one flat table of these rows instead of TABLES')
    ap.add_argument('--tex', help='also write the LaTeX table to this file')
    ap.add_argument('--md', help='also write the table rows as markdown here')
    ap.add_argument('--metadata', default=f'{ROOT}/XXXX-34')
    a = ap.parse_args()
    levels = (a.auroc_level or a.level, a.dice_level or a.level)

    test = [r for r in csv.DictReader(open(a.metadata, newline='')) if r['split'] == 'test']
    healthy, allp = defaultdict(list), defaultdict(list)
    for r in test:
        allp[r['patient_id']].append(float(r['ita']))
        if r['label'] == '0':
            healthy[r['patient_id']].append(float(r['ita']))
    pmed = {p: statistics.median(healthy[p] or allp[p]) for p in allp}
    light = {lvl: {r['image']: (pmed[r['patient_id']] if lvl == 'patient' else float(r['ita'])) > CUT for r in test}
             for lvl in ('patient', 'patch')}

    arms, seen = {}, set()          # name -> dir (linked arms once)
    for out in a.out:
        for d in sorted(Path(out).iterdir()):
            if d.is_dir() and d.resolve() not in seen and \
                    ((d / 'resnet' / 'test_predictions.csv').exists() or (d / 'dice.json').exists()):
                seen.add(d.resolve())
                arms.setdefault(d.name, d)

    print(f'estimate ± bootstrap SD [95% CI] per arm (AUROC: {levels[0]}-level bins, Dice: {levels[1]}-level bins; '
          f'I-III = ITA > {CUT:g}; 1000 patch bootstrap resamples)')
    print(f'{"arm":66s} ' + ' '.join(f'{c:>32s}' for c in COLS))
    res = {}
    for name, d in arms.items():
        res[name] = arm_cis(d, light[levels[0]], light[levels[1]])
        cells = [f'{c[0]:.3f} ± {c[3]:.3f} [{c[1]:.3f}, {c[2]:.3f}]' if c else '-' for c in res[name]]
        print(f'{name:66s} ' + ' '.join(f'{c:>32s}' for c in cells), flush=True)

    tables = ([(MAIN_CAPTION, 'tab:fst_stratified', [(None, [(arm, label or arm, False) for arm, _, label in
              (spec.partition('=') for spec in a.rows)])])] if a.rows else TABLES)
    layout = [sec for _, _, secs in tables for sec in secs]          # every section, all tables
    missing = sorted({arm for _, rows in layout for arm, _, _ in rows if arm not in res})
    if missing:
        print('% no results yet (empty rows): ' + ', '.join(missing))

    # each method vs No Augmentation (the first row of each table), same test patches, paired
    # bootstrap: bold = 95% CI of the difference above 0, underline = below 0.
    bold, under = set(), set()
    split = lambda lv: (lambda i: True, lambda i: light[lv].get(i, False), lambda i: not light[lv].get(i, True))
    base = None if a.rows else layout[0][1][0][0]
    if base in arms:
        bp, bd = preds(arms[base]), dices(arms[base])
        print(f'\npaired differences vs {base}: estimate [95% CI]  (AUROC overall, I-III, IV-VI; Dice overall, I-III, IV-VI)')
        for arm in dict.fromkeys(arm for _, rows in layout for arm, _, _ in rows):
            if arm == base or arm not in arms:
                continue
            d = [None] * 6
            p, dc = preds(arms[arm]), dices(arms[arm])
            if p and bp:
                d[:3] = [paired_diff(p, bp, keep) for keep in split(levels[0])]
            if dc and bd:
                d[3:] = [paired_diff(dc, bd, keep) for keep in split(levels[1])]
            for k, x in enumerate(d):
                if x and x[1] > 0:
                    bold.add((arm, k))
                elif x and x[2] < 0:
                    under.add((arm, k))
            print(f'  {arm:50s} ' + '   '.join(f'{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]' if x else '-' for x in d))

    tex = []
    for cap, lab, secs in tables:
        sections = [(t, [(label, res.get(arm, [None] * 6), arm) for arm, label, _ in rows]) for t, rows in secs]
        tex.append(latex(cap, lab, sections, levels, bold, under))
        print('\n' + tex[-1])
    if a.tex:
        Path(a.tex).write_text('\n\n'.join(tex) + '\n')
        print(f'\nwrote {a.tex} ({len(tex)} table(s))')
    if a.md:
        f = lambda c: f'{c[0]:.3f} ± {c[3]:.3f} [{c[1]:.3f}, {c[2]:.3f}]' if c else '—'
        L = [f'# Test-set results: {", ".join(a.out)}', '',
             f'Estimate ± SD [95% CI]: SD and percentile CI from the bootstrap over test patches, 1000 resamples. '
             f'I–III = ITA > {CUT:g}; AUROC tone groups at {levels[0]} level, Dice at {levels[1]} level '
             f'(patient = median ITA of the patient\'s healthy test patches). — = no result yet.', '',
             ]
        for _, lab, secs in tables:
            L += ['', f'## {lab}', '', '| | ' + ' | '.join(c.replace('-', '–') for c in COLS) + ' |', '|---' * 7 + '|']
            for t, rows in secs:
                L += [f'| *{t}* |' + ' |' * 6] if t else []
                L += [f'| {label} | ' + ' | '.join(f(res.get(arm)[k] if res.get(arm) else None) for k in range(6)) + ' |'
                      for arm, label, _ in rows]
        Path(a.md).write_text('\n'.join(L) + '\n')
        print(f'\nwrote {a.md}')


if __name__ == '__main__':
    main()

