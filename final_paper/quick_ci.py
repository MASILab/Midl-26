#!/usr/bin/env python3
"""The two paper tables, from the paired tests that aug_pipeline/stats.py logged in OUT/stats.json.

  python final_paper/quick_ci.py OUT [--tex FILE] [--csv FILE] [--decimals N]
  (OUT = run.sh output dir; bash final_paper/fst_table.sh writes OUT/fst_table.tex)

  tab:fst_stratified  rows = methods; AUROC overall / I-III / IV-VI and Dice overall
  tab:dice_stratified rows = Overall / I-III / IV-VI; columns = methods; Dice

Every number uses patient-level skin-tone bins (stats.py's primary binning: a patient's
group = median ITA of their healthy test patches, I-III = ITA > 28).
  value    metric on the full test set (= stats.json A_value / B_value; checked)
  +- SD    standard deviation of the metric over the SAME bootstrap resamples stats.py
           used for its tests (patches resampled within each tone group, n_boot from
           stats.json, numpy default_rng(0)); recomputed here with stats.boot, because
           stats.json stores the CI and p of each difference, not each arm's SD.
  bold / underline  the arm differs from No Aug. (`none`): stats.json 'vs none' row,
           two-sided paired patch-bootstrap p < 0.05, unadjusted; bold if higher,
           underline if lower.
Also printed: every difference vs No Aug. (delta, 95% CI, p, and stats.py's patient-cluster
bootstrap p as a sensitivity check), and one ready-to-paste sentence per significant cell.

Precision: one number of decimals for both tables, the finest the bootstrap SDs support
(each SD to 1 significant figure, 2 if its first digit is 1); --decimals overrides.
stats.json must be current: rerun stats.py after an arm finishes (the script checks).
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'aug_pipeline'))
import stats                                                                    # noqa: E402
from breakdown import test_patients                                             # noqa: E402

ROOT = '/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease'
CUT = 28.0
LEVEL = 'patient'
ALPHA = 0.05
SCCI = r'\cite{scci_yang} (P)'
NONE = ('none', 'No Aug.')
SECTIONS = [        # (section, [(arm, label)]): rows of tab:fst_stratified, columns of tab:dice_stratified
    ('Balanced augmentation', [('dup_balanced', 'Duplication'),
                               ('try9_soft_dice_rmmd_balanced_anylabel', 'Ours (P)'),
                               ('scci_unlab_balanced_anylabel', SCCI),
                               ('try9_soft_dice_rmmd_balanced_anylabel_ptd', 'Ours (PTD)')]),
    ('Random augmentation', [('scci_unlab_random', SCCI),
                             ('try9_soft_dice_rmmd_random', 'Ours (P)'),
                             ('try9_soft_dice_rmmd_random_ptd', 'Ours (PTD)')]),
]
KEY_ARMS = [('try9_soft_dice_rmmd_balanced_anylabel', 'Ours (P), balanced augmentation'),
            ('try9_soft_dice_rmmd_random_ptd', 'Ours (PTD), random augmentation'),
            ('scci_unlab_random', 'SCCI (P), random augmentation')]
SUBS = {'overall': 'Overall', '1-3': 'I--III', '4-6': 'IV--VI'}
MAIN_COLS = [('auroc', 'overall'), ('auroc', '1-3'), ('auroc', '4-6'), ('dice', 'overall')]
DICE_ROWS = [('dice', s) for s in SUBS]
SIG = r"""Bold and underlined values are statistically significantly higher and lower
than No Aug., respectively ($p<0.05$ for two-sided paired bootstrap test)."""
MAIN_CAPTION = r"""\caption{Classification and segmentation performance on cGVHD data.
P: pigmentation swaps; PTD: pigmentation, texture, and disease swaps.
Values denote test-set AUROC and mean per-patch Dice $\pm$ standard deviation
over NBOOT bootstrap resamples. """ + SIG + r"""
Dice by FST: Table~\ref{tab:dice_stratified}.}"""
DICE_CAPTION = r"""\caption{Segmentation Dice on cGVHD data by FST, for the methods of
Table~\ref{tab:fst_stratified}. Values denote test-set mean per-patch Dice $\pm$
standard deviation over NBOOT bootstrap resamples. """ + SIG + "}"


def auroc(y, s):                # used by seed_summary.py
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]            # average ranks (ties)
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def norm(p):                    # used by seed_summary.py
    return '/'.join(str(p).split('/')[-2:])


def gather(out, metadata, root):
    """{(metric, sub, arm): {value, sd, test}}; test = stats.json 'vs none' row or None."""
    S = json.loads((out / 'stats.json').read_text())
    nb = S['n_boot']
    tests = {(t['metric'], t['subgroup'], r['A']): r for t in S['tables'] if t['level'] == LEVEL
             for r in t['rows'] if r['question'] == 'vs none' and r['B'] == 'none'}
    ita, patients = test_patients(metadata)
    pf = {q: v['fitzpatrick'] for q, v in patients.items()}
    arms = [a for a in [NONE[0]] + [a for _, rows in SECTIONS for a, _ in rows] if (out / a).is_dir()]
    res = {}
    for (level, name), M in stats.load(out, arms, root, ita, pf).items():
        if level != LEVEL:
            continue
        marms = sorted(M.vals)
        # stats.boot draws its weights from default_rng(0) independently of the arms, so
        # these are the resamples behind stats.json's patch-bootstrap CIs and p-values
        pb = stats.boot(M, marms, lambda rng, b: stats.patch_weights(M.grp, rng, b), nb)
        ones = np.ones((1, len(M.y)))
        for a in marms:
            full = M.stat(a, ones)
            for s in SUBS:
                v = pb[a][s][np.isfinite(pb[a][s])]
                res[(name, s, a)] = {'value': float(full[s][0]), 'sd': float(np.std(v, ddof=1)),
                                     'test': tests.get((name, s, a))}
    skipped = {}
    for a in arms:              # results left over from a run that did not finish: cells stay "--"
        for name, why in unfinished(out / a).items():
            skipped[(a, name)] = why
            for s in SUBS:
                res.pop((name, s, a), None)
    return res, nb, skipped


def training_done(log):
    """nnU-Net v2 writes 'Training done.' to the log as the last step of a finished training."""
    try:
        return 'Training done.' in log.read_text(errors='replace')
    except OSError:
        return False


def unfinished(d):
    """{'auroc' / 'dice': reason} for result files that exist but don't come from a finished run.
    ResNet: metrics.json is written last (after test_predictions.csv). nnU-Net: the training must
    have finished (a checkpoint_final.pth, or 'Training done.' in its newest log, since the
    checkpoints may have been deleted afterwards to save space), and dice.json must come after
    every checkpoint_final.pth and training log in that fold (a training restarted or crashed
    after dice.json was written makes it stale)."""
    why = {}
    pred, met = d / 'resnet' / 'test_predictions.csv', d / 'resnet' / 'metrics.json'
    if pred.exists():
        if not met.exists():
            why['auroc'] = 'ResNet test_predictions.csv but no metrics.json (training did not finish)'
        elif met.stat().st_mtime < pred.stat().st_mtime:
            why['auroc'] = 'ResNet test_predictions.csv is newer than metrics.json (rerun did not finish)'
    dj = d / 'dice.json'
    if dj.exists():
        folds = list(d.glob('nnUNet/results/*/*__nnUNetPlans__2d/fold_0'))
        finals = [f / 'checkpoint_final.pth' for f in folds if (f / 'checkpoint_final.pth').exists()]
        logs = [x for f in folds for x in f.glob('training_log_*.txt')]
        t = dj.stat().st_mtime
        newest = [max(f.glob('training_log_*.txt'), key=lambda x: x.stat().st_mtime, default=None)
                  for f in folds]
        if not finals and not any(x and training_done(x) for x in newest):
            why['dice'] = ('dice.json but no nnU-Net checkpoint_final.pth and no "Training done." '
                           'in the newest training log (training did not finish)')
        elif any(x.stat().st_mtime > t for x in finals + logs):
            why['dice'] = 'nnU-Net trained again after dice.json was written (dice.json is stale)'
    return why


def check_current(out, res):
    """stats.json must cover every arm with results, with the same values; else drop its tests."""
    stale = []
    for (name, s, a), r in res.items():
        t = r['test']
        if a == NONE[0]:
            continue
        if t is None:
            stale.append(f'{a}: no "vs none" row')
        elif (name, s, NONE[0]) not in res:
            stale.append(f'{a} ({name}): No Aug. has no usable {name} result to compare with')
        elif abs(t['A_value'] - r['value']) > 1e-9 or abs(t['B_value'] - res[(name, s, NONE[0])]['value']) > 1e-9:
            stale.append(f'{a} ({name} {s}): stats.json {t["A_value"]:.4f} vs {r["value"]:.4f} now')
        else:
            continue
        r['test'] = None
    if stale:
        print('\n!! OUT/stats.json is out of date; these cells get no bold / underline until you rerun\n'
              f'   python aug_pipeline/stats.py --out {out} --metadata METADATA --root ROOT\n   '
              + '\n   '.join(sorted(set(stale))) + '\n')


def decimals(sds):
    """Finest decimal place any SD needs at 1 significant figure (2 if it starts with 1)."""
    d = 0
    for sd in sds:
        if sd > 0:
            e = math.floor(math.log10(sd))
            d = max(d, -e + (1 if sd / 10 ** e < 2 else 0))
    return d


def mark(r):
    """'bold' / 'under' / '' from the stats.json test vs none (unadjusted p < ALPHA)."""
    t = r['test'] if r else None
    if not t or t['patch_bootstrap']['p'] is None or t['patch_bootstrap']['p'] >= ALPHA:
        return ''
    return 'bold' if t['delta'] > 0 else 'under'


def fmt(x, dec, sign=False):
    """.810 style (no leading zero), as in the paper."""
    s = f'{x:+.{dec}f}' if sign else f'{x:.{dec}f}'
    return s.replace('0.', '.', 1) if abs(x) < 1 else s


def nboot(nb):
    return f'{nb:,}'.replace(',', '{,}')          # 10{,}000


def make_cell(res, dec):
    def cell(name, s, arm):
        r = res.get((name, s, arm))
        if not r:
            return '--'
        v = fmt(r['value'], dec)
        v = {'bold': f'\\textbf{{{v}}}', 'under': f'\\underline{{{v}}}', '': v}[mark(r)]
        return f'{v} $\\pm$ {fmt(r["sd"], dec)}'
    return cell


def method_table(res, dec, cols, caption, label):
    """Rows = methods (No Aug., then each section of SECTIONS); columns = (metric, subgroup)
    pairs, grouped under one header per metric."""
    cell = make_cell(res, dec)
    L = [r'\begin{table}[H]', caption, f'\\label{{{label}}}', r'\centering', r'\small',
         r'\setlength{\tabcolsep}{3pt}', r'\renewcommand{\arraystretch}{1.0}',
         r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l' + 'c' * len(cols) + '@{}}', r'\toprule']
    title = {'auroc': r'\textbf{AUROC}', 'dice': r'\textbf{Dice}'}
    groups = [(m, sum(x == m for x, _ in cols)) for m in dict.fromkeys(x for x, _ in cols)]
    L += [f'& \\multicolumn{{{k}}}{{c}}{{{title[m]}}}' if k > 1 else f'& {title[m]}' for m, k in groups]
    L[-1] += r' \\'
    c, rules = 2, ''
    for _, k in groups:
        rules += f'\\cmidrule(lr){{{c}-{c + k - 1}}}'
        c += k
    L += [rules, r'\textbf{Augmentation}', '& ' + ' & '.join(SUBS[s] for _, s in cols) + r' \\']
    for sec, rows in [(None, [NONE])] + SECTIONS:
        L.append(r'\midrule')
        if sec:
            L.append(f'\\multicolumn{{{1 + len(cols)}}}{{@{{}}l}}{{\\textit{{{sec}}}}} \\\\')
        for arm, lab in rows:
            L += [lab] + [f'& {cell(m, s, arm)}' for m, s in cols]
            L[-1] += r' \\'
    L += [r'\bottomrule', r'\end{tabular*}', r'\end{table}']
    return '\n'.join(L)


def main_table(res, dec, nb):
    return method_table(res, dec, MAIN_COLS, MAIN_CAPTION.replace('NBOOT', nboot(nb)), 'tab:fst_stratified')


def dice_table(res, dec, nb):
    return method_table(res, dec, DICE_ROWS, DICE_CAPTION.replace('NBOOT', nboot(nb)), 'tab:dice_stratified')


def fp(p):
    if p is None:
        return '—'
    if p < 0.001:
        return 'p < .001'
    k = 3
    while round(p, k) == ALPHA and k < 6:           # p = .04998 must not print as ".050"
        k += 1
    return 'p = ' + fmt(p, k)


def key_stats(res, dec, nb):
    """Size of the change vs No Aug. for KEY_ARMS, every metric and FST group, with p."""
    name = {('auroc', 'overall'): 'AUROC overall', ('auroc', '1-3'): 'AUROC FST I-III',
            ('auroc', '4-6'): 'AUROC FST IV-VI', ('dice', 'overall'): 'Dice overall',
            ('dice', '1-3'): 'Dice FST I-III', ('dice', '4-6'): 'Dice FST IV-VI'}
    L = [f'Change vs No Aug. on the test set (patient-level FST bins). Delta = method - No Aug.; '
         f'relative = Delta / No Aug.; 95% CI and two-sided p from the paired bootstrap '
         f'({nb:,} resamples of test patches within each FST group, aug_pipeline/stats.py); '
         f'cluster p = resampling whole patients instead (sensitivity check). '
         f'* = p < {ALPHA} (bold / underlined in the tables).']
    def line(r, key):
        t = r['test']
        pb = t['patch_bootstrap']
        rel = 100 * t['delta'] / t['B_value']
        ci = '—' if pb['ci'][0] is None else f'[{fmt(pb["ci"][0], dec, True)}, {fmt(pb["ci"][1], dec, True)}]'
        return (f'{name[key]:16s} {fmt(t["B_value"], dec)} -> {fmt(t["A_value"], dec)}   '
                f'Delta = {fmt(t["delta"], dec, True)} ({rel:+.1f}%)   95% CI {ci}   {fp(pb["p"])}'
                f'{" *" if mark(r) else "  "}   (cluster {fp(t["cluster_bootstrap"]["p"])})')

    for arm, title in KEY_ARMS:
        L += ['', f'{title}  [{arm}]']
        for key in name:
            r = res.get((key[0], key[1], arm))
            L.append('  ' + (line(r, key) if r and r['test'] else f'{name[key]:16s} no result yet'))
    L += ['', f'Every significant improvement over No Aug. in the tables (p < {ALPHA}, Delta > 0):']
    n = 0
    for sec, rows in SECTIONS:
        for arm, label in rows:
            for key in name:
                r = res.get((key[0], key[1], arm))
                if r and mark(r) == 'bold':
                    L.append(f'  {sec.split()[0]:8s} {label.replace(SCCI, "SCCI (P)"):11s} ' + line(r, key))
                    n += 1
    if not n:
        L.append('  (none)')
    return '\n'.join(L)


def report(res, dec):
    """Every difference vs No Aug., then one sentence per significant cell."""
    metric = {'auroc': 'AUROC', 'dice': 'Dice'}
    sub = {'overall': 'overall', '1-3': 'FST I–III', '4-6': 'FST IV–VI'}
    print(f'\nvs No Aug. ({LEVEL}-level bins). p = paired patch bootstrap from stats.json (decides '
          f'bold / underline); cluster = its patient-cluster bootstrap p (sensitivity only)')
    sent = []
    for sec, rows in SECTIONS:
        for arm, label in rows:
            for m, s in dict.fromkeys(MAIN_COLS + DICE_ROWS):
                r = res.get((m, s, arm))
                t = r['test'] if r else None
                if not t:
                    print(f'  {arm:44s} {metric[m]:5s} {s:7s}  —')
                    continue
                pb, cb = t['patch_bootstrap'], t['cluster_bootstrap']
                ci = '—' if pb['ci'][0] is None else f'[{fmt(pb["ci"][0], dec, True)}, {fmt(pb["ci"][1], dec, True)}]'
                print(f'  {arm:44s} {metric[m]:5s} {s:7s}  {fmt(t["B_value"], dec)} -> {fmt(t["A_value"], dec)}  '
                      f'Δ {fmt(t["delta"], dec, True)} {ci}  {fp(pb["p"])}  (cluster {fp(cb["p"])})  {mark(r)}')
                if mark(r):
                    sent.append(f'Augmenting with {label.replace(SCCI, "SCCI (P)")} under {sec.split()[0].lower()} '
                                f'sampling {"increased" if t["delta"] > 0 else "decreased"} {sub[s]} {metric[m]} '
                                f'from {fmt(t["B_value"], dec)} to {fmt(t["A_value"], dec)} '
                                f'(Δ = {fmt(t["delta"], dec, True)}, 95% CI {ci}; {fp(pb["p"])}, '
                                f'paired bootstrap vs. no augmentation).')
    print('\nsignificant cells as sentences:\n' + '\n'.join('  ' + x for x in sent or ['(none)']))


CSV_FIELDS = ['section', 'method', 'arm', 'metric', 'fst', 'value', 'sd', 'no_aug_value', 'delta',
              'ci_low', 'ci_high', 'p', 'mark', 'n_valid', 'cluster_ci_low', 'cluster_ci_high',
              'cluster_p']


def write_csv(res, path):
    """One row per table cell (No Aug. and every method x metric x FST group), full precision.
    p = the paired patch-bootstrap p that decides bold / underline (unadjusted); cluster_* =
    the patient-cluster bootstrap (sensitivity only). Test fields are empty for No Aug. and
    for cells without a current stats.json test."""
    fst = {'overall': 'Overall', '1-3': 'I-III', '4-6': 'IV-VI'}
    rows = []
    for sec, arms in [('', [NONE])] + SECTIONS:
        for arm, label in arms:
            for m, s in dict.fromkeys(MAIN_COLS + DICE_ROWS):
                r = res.get((m, s, arm))
                row = {'section': sec, 'method': label.replace(SCCI, 'SCCI (P)'), 'arm': arm,
                       'metric': {'auroc': 'AUROC', 'dice': 'Dice'}[m], 'fst': fst[s]}
                if r:
                    row.update(value=r['value'], sd=r['sd'])
                    t = r['test']
                    if t:
                        pb, cb = t['patch_bootstrap'], t['cluster_bootstrap']
                        row.update(no_aug_value=t['B_value'], delta=t['delta'],
                                   ci_low=pb['ci'][0], ci_high=pb['ci'][1], p=pb['p'],
                                   mark={'bold': 'higher', 'under': 'lower', '': ''}[mark(r)],
                                   n_valid=pb['n_valid'], cluster_ci_low=cb['ci'][0],
                                   cluster_ci_high=cb['ci'][1], cluster_p=cb['p'])
                rows.append({k: '' if row.get(k) is None else row.get(k) for k in CSV_FIELDS})
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--tex', help='also write both LaTeX tables to this file')
    ap.add_argument('--txt', help='also write the key statistics (KEY_ARMS vs No Aug.) to this file')
    ap.add_argument('--csv', help='also write every table cell (value, SD, delta vs No Aug., CI, p) '
                    'to this CSV')
    ap.add_argument('--decimals', type=int, help='override the automatic precision')
    ap.add_argument('--metadata', default=f'{ROOT}/XXXX-34')
    ap.add_argument('--root', default=ROOT)
    a = ap.parse_args()
    out = Path(a.out)
    if not (out / 'stats.json').exists():
        sys.exit(f'{out}/stats.json missing: run aug_pipeline/stats.py --out {out} first')

    print('tab:fst_stratified rows / tab:dice_stratified columns:\n   ' + '\n   '.join(
        [f'{NONE[1]:22s} {NONE[0]}'] + [f'{sec.split()[0]:9s} {label.replace(SCCI, "SCCI (P)"):12s} {arm}'
                                        for sec, rows in SECTIONS for arm, label in rows]))
    print('tab:fst_stratified columns: AUROC Overall / I-III / IV-VI, Dice Overall\n')
    res, nb, skipped = gather(out, a.metadata, a.root)
    if skipped:
        print('\n!! not used (cells "--"), results not from a finished run:\n   '
              + '\n   '.join(f'{arm} {m}: {why}' for (arm, m), why in sorted(skipped.items())) + '\n')
    check_current(out, res)
    shown = [r['sd'] for (m, s, _), r in res.items() if (m, s) in MAIN_COLS + DICE_ROWS]
    auto = decimals(shown)
    dec = auto if a.decimals is None else a.decimals
    if shown:
        print(f'precision: {dec} decimals in both tables (bootstrap SDs shown: {min(shown):.4f} to '
              f'{max(shown):.4f}; at 1 significant figure, 2 if it starts with 1, the smallest needs {auto})')
    missing = [f'{x} {m}' for x in [NONE[0]] + [x for _, rows in SECTIONS for x, _ in rows]
               for m in ('auroc', 'dice') if (m, 'overall', x) not in res]
    if missing:
        print('no result (cells "--"): ' + ', '.join(missing))

    report(res, dec)
    ks = key_stats(res, dec, nb)
    print('\n' + ks)
    if a.txt:
        Path(a.txt).write_text(ks + '\n')
        print(f'wrote {a.txt}')
    if a.csv:
        write_csv(res, a.csv)
        print(f'wrote {a.csv}')
    tex = [main_table(res, dec, nb), dice_table(res, dec, nb)]
    print('\n' + '\n\n'.join(tex))
    if a.tex:
        Path(a.tex).write_text('\n\n'.join(tex) + '\n')
        print(f'\nwrote {a.tex}')


if __name__ == '__main__':
    main()
