#!/usr/bin/env python3
"""LaTeX table of the disease-removal comparison, straight from comparison.csv.

Reads the CSV written by compare_runs.py and prints a booktabs table wrapped in
the \\floatconts float that the JMLR/MLResearch class uses. Rows are grouped
(inside the lesion / whole image / localisation and realism / latent
factorisation), each metric carries its direction arrow, the best value in a row
is bolded, and anything missing or not applicable prints as '--'.

    python make_latex_table.py                      # defaults below
    python make_latex_table.py --split test         # per-split columns
    python make_latex_table.py --groups inside image localization disentanglement
    python make_latex_table.py --out table.tex
    python make_latex_table.py --std --split test   # Region | Metric layout,
                                                    # mean +- SD, significance

--std needs the '<metric>_std' columns that compare_runs.py writes (re-run it
with --resume on an older comparison: only the pixel stage is recomputed), and
\\usepackage{multirow}.

Needs \\usepackage{booktabs} in the document (the mlresearch class already
loads it).
"""
from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

import numpy as np

DEFAULT_CSV = 'XXXX-27/XXXX-1/XXXX-18/inference/fml/new_nooverlap_test.txt'

# run name in the CSV -> column heading, in the order the columns appear.
DEFAULT_RUNS = [
    'try7=Ours',
    'lama_patch_zero=LaMa Single Patch',
    'lama_whole=LaMa Whole Image',
    'cgddi_whole=cgDDI Whole Image',
]

# DICE compares the input--output difference with the annotation; LaMa is GIVEN
# that annotation as its inpainting mask, so the row is not a fair comparison
# for it and prints '--'.
DEFAULT_BLANK = ['dice_input_base=lama_zero,lama_patch_zero,lama_whole']

# group -> (heading, [(csv column, row label, 'min' or 'max')])
GROUPS = {
    'inside': ('Inside the lesion', [
        ('lpips_inside_lesion', 'LPIPS', 'min'),
        ('l1_inside_lesion', r'$L_1$', 'min'),
        ('gram_inside_lesion', 'Gram', 'min'),
        ('gmsd_inside_lesion', 'GMSD', 'min'),
        ('mhd_inside_lesion', 'Mod.\\ Hausdorff', 'min'),
    ]),
    'image': ('Whole image', [
        ('lpips_image', 'LPIPS', 'min'),
        ('l1_image', r'$L_1$', 'min'),
        ('gram_image', 'Gram', 'min'),
        ('gmsd_image', 'GMSD', 'min'),
        ('mhd_outside_lesion', 'Mod.\\ Hausdorff (outside)', 'min'),
    ]),
    'localization': ('Localisation and realism', [
        ('dice_input_base', 'DICE (input$-$output)', 'max'),
        ('fid_base_vs_reference', 'FID', 'min'),
    ]),
    'disentanglement': ('Latent factorisation', [
        ('disease_probe_auc', 'Disease probe AUC', 'max'),
        ('pig_leakage_distance', r'Pig.\ leakage $|\mathrm{AUC}-0.5|$', 'min'),
        ('residual_selectivity_ratio', 'Residual selectivity', 'max'),
        ('pig_swap_lab_de2000', r'Pig.\ swap $\Delta E_{00}$', 'min'),
    ]),
}
ARROW = {'min': r'$\downarrow$', 'max': r'$\uparrow$'}
DEFAULT_CAPTION = 'Disease removal on the BioSkin dataset. Best per row in bold.'


def latex_escape(text):
    """Escape plain-text LaTeX special characters in run headings."""
    chars = {'_': r'\_', '&': r'\&', '%': r'\%', '#': r'\#',
             '$': r'\$', '{': r'\{', '}': r'\}'}
    return ''.join(chars.get(c, c) for c in text)


def wrap_header(text, width):
    """Break a long column heading over two lines.

    Un-wrapped headings are what pushes this table off the page: four columns of
    'Lesion Dropout + Recolour' is wider than \\textwidth on its own. \\shortstack
    is plain LaTeX, so this needs no extra package.
    """
    if width <= 0 or len(text) <= width:
        return text
    spaces = [i for i, c in enumerate(text) if c == ' ']
    if not spaces:
        return text
    cut = min(spaces, key=lambda i: abs(i - len(text) / 2))
    return r'\shortstack{%s\\ %s}' % (text[:cut], text[cut + 1:])


def value(row, column):
    """The float in a cell, or None when it is empty, nan or not a number."""
    raw = (row.get(column) or '').strip()
    if not raw:
        return None
    try:
        v = float(raw)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def fmt(v):
    """Enough decimals to separate the runs, without a wall of digits."""
    if v is None:
        return '--'
    a = abs(v)
    places = 2 if a >= 10 else (3 if a >= 1 else 4)
    return f'{v:.{places}f}'


def build(rows, runs, labels, groups, prefix, blank, bold, caption, tag, style):
    body, empty = [], []
    ncols = len(runs) + 1
    for key in groups:
        heading, metrics = GROUPS[key]
        # \addlinespace takes its optional argument only straight after a '\\'
        # row break. After \midrule it is not in that position and LaTeX sets
        # the '[2pt]' as literal text, so the first group gets no space command.
        if body:
            body.append(r'\addlinespace')
        body.append(rf'\multicolumn{{{ncols}}}{{@{{}}l}}{{\itshape {heading}}}\\')
        for column, label, direction in metrics:
            cells = []
            for name in runs:
                v = None if name in blank.get(column, ()) else value(rows[name],
                                                                    prefix + column)
                cells.append(v)
            present = [v for v in cells if v is not None]
            if not present:
                empty.append(prefix + column)
            # Bold on the DISPLAYED value, so two cells that print the same are
            # either both bold or neither -- a difference in the 6th decimal is
            # not a win anyone can read off the table.
            texts = [fmt(v) for v in cells]
            if bold and len(present) > 1:
                best = fmt(min(present) if direction == 'min' else max(present))
                texts = [rf'\textbf{{{t}}}' if t == best else t for t in texts]
            body.append(f'{label} {ARROW[direction]} & ' + ' & '.join(texts) + r' \\')
    header = ' & '.join(rf'\textbf{{{wrap_header(latex_escape(labels[n]), style["wrap"])}}}'
                        for n in runs)
    notes = []
    # Measured against a 469.8pt text block (the usual single-column width):
    # four columns at \small is 416.6pt, six is 496.3pt and runs off the page,
    # while six at \footnotesize is 463.8pt.
    if len(runs) >= 6 and style['font'] in ('\\small', ''):
        notes.append('%% [hint] %d columns is wide for one text block: try '
                     '--font footnotesize (optionally --colsep 3.5), or '
                     '--resizebox.' % len(runs))
    if empty:
        notes = [f'% [warn] no value for any run in: {", ".join(empty)}',
                 '%        (the pigmentation/texture swap metrics are pooled only '
                 '-- they have no per-split columns)']
    return notes + [
        r'\begin{table}[htbp]',
        r'\floatconts',
        f'  {{{tag}}}%',
        '  {\\caption{%s}}%%' % caption,
        '  {%',
        *(['  ' + style['font']] if style['font'] else []),
        '  \\setlength{\\tabcolsep}{%gpt}%%' % style['colsep'],
        *(['  \\resizebox{\\textwidth}{!}{%'] if style['resizebox'] else []),
        r'  \begin{tabular}{@{}l' + 'r' * len(runs) + '@{}}',
        r'  \toprule',
        f'  & {header} \\\\',
        r'  \midrule',
        *['  ' + line for line in body],
        r'  \bottomrule',
        r'  \end{tabular}%',
        *(['  }%'] if style['resizebox'] else []),
        '  }',
        r'\end{table}',
    ]


# --std layout: region -> (heading, [(csv column, row label, 'min' or 'max')])
PM_REGIONS = {
    'inside': ('Inside lesion', {'lpips': ('lpips_inside_lesion', 'LPIPS'),
                                 'l1': ('l1_inside_lesion', r'$L_1$'),
                                 'gram': ('gram_inside_lesion', 'Gram'),
                                 'gmsd': ('gmsd_inside_lesion', 'GMSD')}),
    'image': ('Whole image', {'lpips': ('lpips_image', 'LPIPS'),
                              'l1': ('l1_image', r'$L_1$'),
                              'gram': ('gram_image', 'Gram'),
                              'gmsd': ('gmsd_image', 'GMSD')}),
}


def sig(v, n=3):
    """v to n significant figures, fixed-point (0.817, 0.0420, 12.3)."""
    if v is None or not math.isfinite(v):
        return '--'
    if v == 0:
        return f'{0:.{n - 1}f}'
    d = max(0, n - 1 - math.floor(math.log10(abs(v))))
    t = f'{v:.{d}f}'
    if len(t.lstrip('-').replace('.', '').lstrip('0')) > n and d > 0:   # 9.996 -> 10.0
        t = f'{v:.{d - 1}f}'
    return t.lstrip('-') if float(t) == 0 else t


def pm_cell(mean, sd, style, n, bold=False, mark=''):
    """'mean<mark> +- sd' in one cell, the +- part smaller."""
    m = sig(mean, n)
    m = r'\textbf{%s}' % m if bold else m
    if mark:
        m += r'$^{%s}$' % mark
    if sd is None or m.startswith('--'):
        return m
    return m + r'{\%s$\,\pm\,$%s}' % (style['pm_font'], sig(sd, n))


def build_pm(rows, runs, labels, prefix, blank, caption, tag, style, metrics, regions,
             bold, n_sig):
    """Fallback without per-image files: Region | Metric table, mean +- SD,
    best mean in bold (no significance testing)."""
    body = []
    for r, region in enumerate(regions):
        heading, table = PM_REGIONS[region]
        if r:
            body.append(r'\midrule')
        body.append(r'\multirow{%d}{*}{%s}' % (len(metrics), heading))
        for key in metrics:
            column, label = table[key]
            means = {n: (None if n in blank.get(column, ()) else value(rows[n], prefix + column))
                     for n in runs}
            shown = [sig(v, n_sig) for v in means.values() if v is not None]
            best = min(shown, key=float) if shown else None
            cells = [pm_cell(means[n], value(rows[n], prefix + column + '_std'), style, n_sig,
                             bold and means[n] is not None and sig(means[n], n_sig) == best)
                     for n in runs]
            body.append(f'& {label} {ARROW["min"]}')
            body.append('& ' + ' & '.join(cells) + r' \\')
    return table_env(runs, labels, caption, tag, style, body)


def table_env(runs, labels, caption, tag, style, body):
    header = ' & '.join(rf'\textbf{{{latex_escape(labels[n])}}}' for n in runs)
    return [
        r'\begin{table}[htbp]', r'\floatconts', f'  {{{tag}}}%',
        '  {\\caption{%s}}%%' % caption, '  {%',
        *(['  ' + style['font']] if style['font'] else []),
        '  \\setlength{\\tabcolsep}{%gpt}%%' % style['colsep'],
        r'  \renewcommand{\arraystretch}{1.0}%',
        r'  \begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}ll' + 'r' * len(runs) + '@{}}',
        r'  \toprule', r'  \textbf{Region} & \textbf{Metric}', f'  & {header} \\\\',
        r'  \midrule', *['  ' + line for line in body],
        r'  \bottomrule', r'  \end{tabular*}%', '  }', r'\end{table}',
    ]


def methods_as_rows(runs, labels, regions, metrics, grid, caption, tag, style, n_sig):
    """Compact layout: one row per method; metric columns grouped under their
    region with a spanning header. grid[(region, key)][run] = (mean, sd, 'b'|'i'|'')."""
    ncol = len(metrics)
    spans = ' & '.join(r'\multicolumn{%d}{c}{\textbf{%s}}' % (ncol, PM_REGIONS[r][0])
                       for r in regions)
    rules = ''.join(r'\cmidrule(%s){%d-%d}' % ('lr' if i < len(regions) - 1 else 'l',
                                                  2 + i * ncol, 1 + (i + 1) * ncol)
                    for i in range(len(regions)))
    heads = ' & '.join(f'{PM_REGIONS[r][1][k][1]} {ARROW["min"]}'
                       for r in regions for k in metrics)
    rows = []
    for run in runs:
        cells = []
        for r in regions:
            for k in metrics:
                mean, sd, mark = grid[(r, k)][run]
                m = sig(mean, n_sig)
                m = r'\textbf{%s}' % m if mark == 'b' else r'\textit{%s}' % m if mark == 'i' else m
                cells.append(m + r'\sd{%s}' % sig(sd, n_sig))
        rows.append(f'{latex_escape(labels[run])}')
        rows.append('& ' + ' & '.join(cells) + r' \\')
    return [
        r'\begin{table}[htbp]', r'\floatconts', f'  {{{tag}}}%',
        '  {\\caption{%s}}%%' % caption, '  {%',
        *(['  ' + style['font']] if style['font'] else []),
        '  \\setlength{\\tabcolsep}{%gpt}%%' % style['colsep'],
        r'  \renewcommand{\arraystretch}{1.0}%',
        r'  \newcommand{\sd}[1]{{\%s$\pm$#1}}%%' % style['pm_font'],
        r'  \begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l' + 'r' * (ncol * len(regions)) + '@{}}',
        r'  \toprule',
        f'  & {spans} \\\\',
        f'  {rules}',
        r'  \textbf{Method}',
        f'  & {heads} \\\\',
        r'  \midrule', *['  ' + line for line in rows],
        r'  \bottomrule', r'  \end{tabular*}%', '  }', r'\end{table}',
    ]


def fmt_p(p):
    return r'$<\!0.001$' if p < 0.001 else f'{p:.3f}'


def stats_tables(per_image_dir, runs, labels, split, metrics, regions, alpha, unit,
                 n_sig, style, caption, tag, n_boot, seed, sig_tag, layout='methods'):
    """Main table (mean +- SD) and the pairwise table behind its formatting.
    layout 'methods': one row per method, metrics as columns grouped by region
    (compact); 'metrics': one row per region/metric, methods as columns.

    Per metric and region, every pair of methods is compared: per-image
    differences, averaged within each patient (--stat_unit patient), two-sided
    Wilcoxon signed-rank test (scipy), Holm-corrected jointly over all pairs.
    'A significantly outperforms B' = adjusted p < alpha AND the Hodges-Lehmann
    shift of A - B is negative (lower is better). Then, ranking by mean:
      bold    lowest mean, if it significantly outperforms every other method;
      italic  second-lowest mean, if it significantly outperforms every
              lower-ranked method and the lowest-mean method significantly
              outperforms it;
      plain   otherwise.
    Pairs where any method has a non-finite value are dropped for that metric
    (reported in the % comment lines)."""
    import removal_stats as rs
    columns = [PM_REGIONS[r][1][k][0] for r in regions for k in metrics]
    d = rs.load_aligned(per_image_dir, runs, columns, split,
                        require_patients=(unit == 'patient'))
    values, patients_all = d['values'], d['patients']
    notes = ['% ' + line for line in d['report']]
    f = lambda v: sig(v, n_sig)
    unit_name = 'patient' if unit == 'patient' else 'image'
    n_pairs = len(runs) * (len(runs) - 1) // 2

    body, pair_rows, n_units, grid = [], [], set(), {}
    for i, region in enumerate(regions):
        heading = PM_REGIONS[region][0]
        if i:
            body.append(r'\midrule')
            pair_rows.append(r'\midrule')
        body.append(r'\multirow{%d}{*}{%s}' % (len(metrics), heading))
        for k, key in enumerate(metrics):
            column, label = PM_REGIONS[region][1][key]
            keep = rs.finite_mask(values, runs, column)
            if not keep.all():
                bad = ', '.join(f'{r} {d["nonfinite"][r][column]}' for r in runs
                                if d['nonfinite'][r][column])
                notes.append(f'% [drop] {column}: {int((~keep).sum())} pair(s) with a '
                             f'non-finite value ({bad}); this metric uses {int(keep.sum())}')
            vals = {r: values[r][column][keep] for r in runs}
            pats = patients_all[keep]
            n_units.add(len(np.unique(pats)) if unit == 'patient' else int(keep.sum()))

            tests = rs.pairwise(vals, pats, runs, unit, n_boot, seed)
            ranked, bold, italic = rs.rank_format(vals, tests, runs, alpha)
            grid[(region, key)] = {r: (vals[r].mean(), vals[r].std(ddof=1),
                                       'b' if r == bold else 'i' if r == italic else '')
                                   for r in runs}
            for (a_, b_), t in tests.items():
                if t['p_adj'] < alpha and np.sign(t['hl']) != np.sign(t['delta']):
                    notes.append(f'% [note] {column} {a_} vs {b_}: per-{unit_name} shift '
                                 f'{t["hl"]:+.4g} and mean difference {t["delta"]:+.4g} '
                                 'disagree in sign; "outperforms" follows the tested shift')
            notes.append(f'% {column}: ranked {" < ".join(ranked)}; bold {bold or "-"}, '
                         f'italic {italic or "-"}')
            cells = []
            for r in runs:
                m = sig(vals[r].mean(), n_sig)
                m = (r'\textbf{%s}' % m if r == bold else
                     r'\textit{%s}' % m if r == italic else m)
                cells.append(m + r'{\%s$\,\pm\,$%s}' % (style['pm_font'],
                                                        sig(vals[r].std(ddof=1), n_sig)))
            body.append(f'& {label} {ARROW["min"]}')
            body.append('& ' + ' & '.join(cells) + r' \\')

            for j, ((a_, b_), t) in enumerate(tests.items()):
                lead = (r'\multirow{%d}{*}{%s}' % (len(metrics) * n_pairs, heading)
                        if k == 0 and j == 0 else '')
                met = (r'\multirow{%d}{*}{%s $\downarrow$}' % (n_pairs, label) if j == 0 else '')
                pair = f'{latex_escape(labels[a_])} -- {latex_escape(labels[b_])}'
                pair_rows.append(f'{lead} & {met} & {pair} & ${f(t["delta"])}$ '
                                 f'& $[{f(t["ci"][0])},\\ {f(t["ci"][1])}]$ & ${f(t["hl"])}$ '
                                 f'& {t["n"]} & {fmt_p(t["p_adj"])} \\\\')

    n_img = len(d['pair_ids'])
    n_pat = len(np.unique(patients_all))
    n_txt = (f'{n_units.pop()} {unit_name}s' if len(n_units) == 1
             else f'{min(n_units)}--{max(n_units)} {unit_name}s')
    test = (f'two-sided Wilcoxon signed-rank test on per-{unit_name} '
            + ('mean differences' if unit == 'patient' else 'differences')
            + f' ($n$ = {n_txt}), Holm-corrected over the {n_pairs} pairwise comparisons '
            f'of each row, $\\alpha = {alpha:g}$')
    unit_txt = ('per-patient means' if unit == 'patient' else 'per-image values')
    cap = caption.format(n=n_img) if caption else (
        f'Disease removal on the BioSkin synthetic disease test set ({n_img} paired '
        f'references, {n_pat} patients), showing mean $\\pm$ SD. \\textbf{{Bold}} and '
        '\\textit{italics} are best and second-best means, respectively, where '
        'statistically significant by pairwise Wilcoxon signed-rank tests on '
        f'{unit_txt}, with Holm--Bonferroni correction across the {n_pairs} method '
        f'pairs of each metric ($\\alpha={alpha:g}$).')
    if layout == 'methods':
        main = methods_as_rows(runs, labels, regions, metrics, grid, cap, tag, style, n_sig)
    else:
        main = table_env(runs, labels, cap, tag, style, body)

    sig_cap = (f'All pairwise comparisons behind Table~\\ref{{{tag}}} (A -- B; negative: '
               f'A better). $\\Delta$: mean per-image difference, 95\\% CI from a bootstrap '
               f'over patients. HL: Hodges--Lehmann shift of the per-{unit_name} '
               f'differences (the tested effect). $n$: {unit_name}s with a non-zero '
               f'difference. $p$: {test}.')
    table2 = [
        r'\begin{table}[htbp]', r'\floatconts', f'  {{{sig_tag}}}%',
        '  {\\caption{%s}}%%' % sig_cap, '  {%',
        *(['  ' + style['font']] if style['font'] else []),
        '  \\setlength{\\tabcolsep}{%gpt}%%' % style['colsep'],
        r'  \begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lllrrrrr@{}}',
        r'  \toprule',
        r'  \textbf{Region} & \textbf{Metric} & \textbf{A -- B} & $\boldsymbol{\Delta}$ '
        r'& \textbf{95\% CI} & \textbf{HL} & $\boldsymbol{n}$ & $\boldsymbol{p}$ \\',
        r'  \midrule', *['  ' + line for line in pair_rows],
        r'  \bottomrule', r'  \end{tabular*}%', '  }', r'\end{table}',
    ]
    return notes + main + [''] + table2


def load_comparison(path):
    """Read comparison.csv or the human-readable comparison .txt report."""
    text = Path(path).read_text(encoding='utf-8-sig')
    first = next((line.strip() for line in text.splitlines() if line.strip()), '')
    if first.startswith('RUN COMPARISON FROM SAVED INFERENCE OUTPUTS'):
        rows = {}
        in_metrics = False
        current = None
        for line in text.splitlines():
            if line.strip() == 'ALL METRICS PER RUN:':
                in_metrics = True
                continue
            if not in_metrics:
                continue
            if not line.strip():
                continue
            if not line.startswith((' ', '\t')):
                match = re.match(r'^([^\s]+)\s+\((.*)\)\s*$', line)
                current = match.group(1) if match else None
                if current is not None:
                    rows[current] = {'name': current}
            elif current is not None:
                item = line.strip()
                if ':' in item:
                    key, value = item.split(':', 1)
                    rows[current][key.strip()] = value.strip()
        if not rows:
            raise ValueError('No run sections found after ALL METRICS PER RUN:')
        return rows

    reader = csv.DictReader(text.splitlines())
    if not reader.fieldnames or 'name' not in reader.fieldnames:
        raise ValueError(
            f'{path} is not a supported comparison CSV (missing name column) '
            'or an ALL METRICS PER RUN text report. '
            f'Found columns: {reader.fieldnames}'
        )
    return {row['name']: row for row in reader if row.get('name')}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--csv', default=DEFAULT_CSV,
                    help='comparison.csv or plain-text comparison report')
    ap.add_argument('--runs', nargs='+', default=DEFAULT_RUNS, metavar='NAME=LABEL',
                    help='which runs become columns, in order, with their headings')
    ap.add_argument('--groups', nargs='+', default=['inside', 'image', 'localization'],
                    choices=list(GROUPS), help='row blocks, in order')
    ap.add_argument('--split', default='pooled', choices=['pooled', 'val', 'test'],
                    help="'pooled' uses the unprefixed columns")
    ap.add_argument('--blank', nargs='*', default=DEFAULT_BLANK, metavar='METRIC=RUN,RUN',
                    help="cells to print as '--' because the metric is not "
                         'applicable to that run (pass nothing to disable)')
    ap.add_argument('--caption', default=DEFAULT_CAPTION)
    ap.add_argument('--label', default='tab:removal')
    ap.add_argument('--font', default=None,
                    choices=['small', 'footnotesize', 'scriptsize', 'none'],
                    help='size the table is set at (default small; footnotesize for the '
                         '--std methods layout)')
    ap.add_argument('--layout', default='methods', choices=['methods', 'metrics'],
                    help="--std: 'methods' = one row per method, metrics as columns "
                         "grouped by region (compact, default); 'metrics' = one row per "
                         'region/metric, methods as columns')
    ap.add_argument('--colsep', type=float, default=None,
                    help='\\tabcolsep in pt (default 5; with --std 2 for the methods '
                         'layout, 3 for the metrics layout; LaTeX default is 6)')
    ap.add_argument('--std', action='store_true',
                    help='Region | Metric layout with mean +- SD cells; bold / italics '
                         'from all pairwise Wilcoxon tests (see stats_tables)')
    ap.add_argument('--std_metrics', nargs='+', default=['lpips', 'l1', 'gmsd'],
                    choices=['lpips', 'l1', 'gram', 'gmsd'], help='rows per region with --std')
    ap.add_argument('--std_regions', nargs='+', default=['inside', 'image'],
                    choices=list(PM_REGIONS), help='regions with --std, in order')
    ap.add_argument('--per_image_dir', default=None,
                    help='per-image CSVs from compare_runs.py (default: per_image/ next '
                         'to --csv); with them --std adds significance testing')
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--stat_unit', default='patient', choices=['patient', 'image'],
                    help='unit of the paired test: per-patient means (default; patches '
                         'of one patient are not independent) or single images')
    ap.add_argument('--sig_figs', type=int, default=3,
                    help='significant figures for every value in --std tables (default 3)')
    ap.add_argument('--n_boot', type=int, default=10000, help='bootstrap resamples for the CIs')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--sig_label', default='tab:removal_sig',
                    help='label of the pairwise-comparison table')
    ap.add_argument('--std_font', default='scriptsize',
                    choices=['scriptsize', 'footnotesize', 'tiny', 'normalsize'],
                    help='size of the +- std part of a cell (default scriptsize)')
    ap.add_argument('--header_wrap', type=int, default=13, metavar='CHARS',
                    help='break column headings longer than this over two '
                         'lines; 0 keeps them on one line')
    ap.add_argument('--resizebox', action='store_true',
                    help='last resort: scale the table to \\textwidth with '
                         '\\resizebox (needs graphicx, and shrinks the font)')
    ap.add_argument('--no_bold', action='store_true')
    ap.add_argument('--no_note', action='store_true',
                    help='do not append the row counts to the caption')
    ap.add_argument('--out', default=None, help='also write the LaTeX here')
    a = ap.parse_args()

    table = load_comparison(a.csv)

    runs, labels = [], {}
    for entry in a.runs:
        name, _, label = entry.partition('=')
        if name in ('lama_patch_guided', 'lama_guided'):
            continue
        if name not in table:
            raise SystemExit(f'run {name!r} is not in {a.csv} '
                             f'(have: {", ".join(table)})')
        runs.append(name)
        labels[name] = label or name

    blank = {}
    for entry in a.blank:
        metric, _, names = entry.partition('=')
        blank[metric] = tuple(n for n in names.split(',') if n)

    prefix = '' if a.split == 'pooled' else f'{a.split}__'
    if a.std:
        compact = a.layout == 'methods'
        font = a.font or ('footnotesize' if compact else 'small')
        style = {'font': '' if font == 'none' else f'\\{font}',
                 'colsep': (2.0 if compact else 3.0) if a.colsep is None else a.colsep,
                 'pm_font': a.std_font}
        per_image = Path(a.per_image_dir or Path(a.csv).parent / 'per_image')
        if per_image.is_dir():
            lines = stats_tables(per_image, runs, labels, a.split, a.std_metrics,
                                 a.std_regions, a.alpha, a.stat_unit, a.sig_figs, style,
                                 None if a.caption == DEFAULT_CAPTION else a.caption,
                                 a.label, a.n_boot, a.seed, a.sig_label, a.layout)
        else:
            counts = {table[n].get(prefix + 'n_paired_reference') or '?' for n in runs}
            n_ref = counts.pop() if len(counts) == 1 else ', '.join(
                table[n].get(prefix + 'n_paired_reference') or '?' for n in runs)
            caption = (a.caption if a.caption != DEFAULT_CAPTION else
                       'Disease removal on the BioSkin synthetic disease dataset: mean '
                       f'$\\pm$ SD over {n_ref} paired references. \\textbf{{Bold}}: best mean.')
            lines = [f'% [warn] no {per_image}: no significance tests, bold = best mean only',
                     *build_pm(table, runs, labels, prefix, blank, caption, a.label, style,
                               a.std_metrics, a.std_regions, not a.no_bold, a.sig_figs)]
        text = '\n'.join(lines) + '\n'
        print(text, end='')
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(text)
            print(f'% written to {a.out}')
        return
    a.colsep = 5.0 if a.colsep is None else a.colsep
    a.font = a.font or 'small'
    caption = a.caption
    if not a.no_note:
        counts = ', '.join(table[n].get(prefix + 'n_paired_reference') or '?' for n in runs)
        where = ('pooled ' + table[runs[0]].get('splits', '').replace('+', '\\,+\\,')
                 if a.split == 'pooled' else a.split)
        caption += f' Computed on {where}; $n = {counts}$ paired references, column order.'

    style = {'font': '' if a.font == 'none' else f'\\{a.font}',
             'colsep': a.colsep, 'wrap': a.header_wrap, 'resizebox': a.resizebox}
    lines = build(table, runs, labels, a.groups, prefix, blank, not a.no_bold,
                  caption, a.label, style)
    text = '\n'.join(lines) + '\n'
    print(text, end='')
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)
        print(f'% written to {a.out}')


if __name__ == '__main__':
    main()
