
#!/usr/bin/env python3
"""LaTeX table of one run's factor swaps with 95% confidence intervals."""

import argparse
import csv
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv', type=Path, required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', type=Path, default=None)
    a = ap.parse_args()

    with a.csv.open(newline='') as f:
        r = next(row for row in csv.DictReader(f) if row['run'] == a.run)

    def fmt(k):
        mean = float(r[k])
        lo = float(r[k + '__ci_lo'])
        hi = float(r[k + '__ci_hi'])
        return f'{mean:.3f} [{lo:.3f}, {hi:.3f}]'

    shade = lambda text: r'\cellcolor{gray!15} ' + text

    def row(label, sw):
        pig = fmt(f'{sw}__F_pig')
        tex = fmt(f'{sw}__F_tex')
        vis = fmt(f'{sw}__vis_dice')

        if sw == 'pig':
            pig = shade(pig)
        elif sw == 'texture':
            tex = shade(tex)

        vis = shade(vis)

        return f'{label} & {pig} & {tex} & {vis} ' + r'\\'

    caption = (
        "Reconstructions after swapping the relevant latent factor from a donor "
        "patch, with ratios indicating the extent to which each factor matches "
        "the donor (1) versus the recipient (0). Gray cells indicate where "
        "higher values are preferred, while white cells favor lower values. "
        "Values are reported as means with 95\\% confidence intervals in brackets."
    )

    lines = [
        r'\begin{table}[htbp]',
        r'\centering',
        rf'\caption{{{caption}}}',
        rf'\label{{tab:{a.run}_factor_swaps}}',
        r'\setlength{\tabcolsep}{5pt}',
        r'\renewcommand{\arraystretch}{1.15}',
        r'\resizebox{\linewidth}{!}{%',
        r'\begin{tabular}{lccc}',
        r'\toprule',
        r'\textbf{Swap} & \textbf{Pigmentation Ratio (ITA)} & '
        r'\textbf{Texture Ratio (SSIM)} & '
        r'\textbf{Visible Dice ($\Delta E > 2.3$)} \\',
        r'\midrule',
        row('Pigmentation', 'pig'),
        row('Texture', 'texture'),
        row('Disease', 'disease'),
        r'\bottomrule',
        r'\end{tabular}%',
        r'}',
        r'\end{table}',
    ]

    latex = '\n'.join(lines) + '\n'

    out = a.out or a.csv.parent / f'{a.run}_table.tex'
    out.write_text(latex)

    print(latex)
    print('Saved:', out)


if __name__ == '__main__':
    main()
