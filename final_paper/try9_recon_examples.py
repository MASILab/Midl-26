#!/usr/bin/env python3
"""Reconstruction and lesion-transplant examples from a try9 run (test patches).

Diseased patches (inputs and donors) are the most obviously red ones: ranked by
mean CIELAB a* inside the lesion minus a* of the patch's own non-lesion skin, at most
--per_patient per patient. Inputs are the top n; donors are drawn from the top
--donor_pool (they may include the inputs: a donor is only a lesion source).
Lesion outlines (cyan) on every panel that shows the lesion, standalone PNGs included.

1. recon/       X | healthy baseline D(T,P) | final recon X^       (outline on X, X^)
2. transplant/  x_h | donor (lesion outlined) | x' | D(T',P') of x' | D(T,P) of x_h | X^' of x'
   x' = clamp(x_h + s * resid(T_h, P_h, mu_donor)), exactly as reinjection_loss in
   try9/utils.py, with s fixed (--inject_scale, training draws it from 0.5-1.5) and no
   flip/rotation (one of the 8 options training draws). The donor's lesion therefore
   lands where it was in the donor; the outline on donor, x' and X^' is the donor's mask.
   Targets in the diagram: D(T',P') ~ x_h and X^' ~ x'.
   Picked for GOOD reconstructions: --candidates random (healthy, donor) pairs are run;
   pairs whose injected lesion is faint (mean |x' - x_h| inside the donor mask below the
   --min_visible percentile of candidates) are dropped, so an easy invisible lesion cannot
   win; the rest are ranked by rank(L1 D(T',P') vs x_h) + rank(L1 X^' vs x'), lower is
   better; each healthy patch used once, each donor at most --donor_max times.
   All candidates and their scores: transplant/all_candidates.csv.

Each folder: standalone PNGs per example (NN_<panel>.png), grid.png, examples.csv.

  python final_paper/try9_recon_examples.py            (defaults: try9_soft_dice_rmmd, 10 each)
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'aug_pipeline'))
sys.path.insert(0, str(REPO / 'inference' / 'analysis'))
from generate import load, load_model          # noqa: E402
import metric_kernels as mk                    # noqa: E402
OUTLINE = '#00E5FF'

W = '/XXXX-31/XXXX-11/XXXX-1/workspace-2'
ROOT = '/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease'


def load_mask(path):
    m = load(path)[0]
    return (m > 0.5).float()


def redness(path_img, mask):
    """mean a* inside the lesion minus mean a* of the non-lesion skin (CIELAB)."""
    lab = mk.srgb_to_lab(load(path_img).permute(1, 2, 0).numpy())
    m = mask.numpy() > 0
    if m.all() or not m.any():
        return -np.inf
    return float(lab[m, 1].mean() - lab[~m, 1].mean())


def save_png(path, img, mask):
    """Standalone 256x256 PNG, lesion outlined if mask is given."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(2.56, 2.56), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img.permute(1, 2, 0).numpy())
    if mask is not None and 0 < mask.mean() < 1:
        ax.contour(mask.numpy(), levels=[0.5], colors=[OUTLINE], linewidths=0.8)
    ax.axis('off')
    fig.savefig(path, dpi=100)
    plt.close(fig)


def grid(path, rows, titles, masks):
    """rows: list of lists of (3,H,W) tensors; masks: same shape, (H,W) or None."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n, k = len(rows), len(titles)
    fig, axes = plt.subplots(n, k, figsize=(1.6 * k, 1.6 * n), squeeze=False)
    for i, (row, mrow) in enumerate(zip(rows, masks)):
        for j, (img, m) in enumerate(zip(row, mrow)):
            ax = axes[i, j]
            ax.imshow(img.permute(1, 2, 0).numpy())
            if m is not None and 0 < m.mean() < 1:
                ax.contour(m.numpy(), levels=[0.5], colors=[OUTLINE], linewidths=0.6)
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(titles[j], fontsize=8)
    fig.tight_layout(pad=0.2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default=f'{W}/gvhd_experiments_ablation/try9_soft_dice_rmmd')
    ap.add_argument('--ckpt', default='best_auroc.pt')
    ap.add_argument('--model_py', default=str(REPO / 'try9' / 'model.py'))
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--metadata', default=f'{ROOT}/XXXX-34')
    ap.add_argument('--split', default='test')
    ap.add_argument('--out', default=f'{W}/final_paper/try9_recon_examples')
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--lesion_frac', type=float, nargs=2, default=[0.05, 0.6],
                    help='erythema_fraction range for diseased patches (inputs and donors)')
    ap.add_argument('--per_patient', type=int, default=2)
    ap.add_argument('--inject_scale', type=float, default=1.0)
    ap.add_argument('--donor_pool', type=int, default=20)
    ap.add_argument('--donor_max', type=int, default=2)
    ap.add_argument('--candidates', type=int, default=400)
    ap.add_argument('--min_visible', type=float, default=50, help='percentile')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    ck = torch.load(Path(a.run) / a.ckpt, map_location='cpu', weights_only=False)
    cfg = ck['args'] if isinstance(ck['args'], dict) else vars(ck['args'])
    print(f"run trained with inject_ratio={cfg.get('inject_ratio')} w_inj={cfg.get('w_inj')}")
    if not cfg.get('inject_ratio') or not cfg.get('w_inj'):
        print('WARNING: this run was not trained with lesion transplant; part 2 shows it untrained.')
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(a.model_py, Path(a.run) / a.ckpt, dev)

    meta = [r for r in csv.DictReader(open(a.metadata, newline='')) if r['split'] == a.split]
    lo, hi = a.lesion_frac
    dis = [r for r in meta if r['label'] == '1' and lo <= float(r['erythema_fraction']) <= hi]
    hea = [r for r in meta if r['label'] == '0']
    rng = np.random.default_rng(a.seed)
    for r in dis:
        r['redness'] = redness(Path(a.root) / r['image'], load_mask(Path(a.root) / r['mask']))
    ranked, count = [], {}
    for r in sorted(dis, key=lambda r: -r['redness']):
        if count.get(r['patient_id'], 0) < a.per_patient:
            ranked.append(r)
            count[r['patient_id']] = count.get(r['patient_id'], 0) + 1
    inputs, pool = ranked[:a.n], ranked[:a.donor_pool]
    print(f'{len(dis)} diseased ({len(count)} patients) / {len(hea)} healthy {a.split} patches; '
          f'{len(ranked)} diseased after the per-patient cap; red a* contrast of inputs '
          f'{inputs[-1]["redness"]:.1f}-{inputs[0]["redness"]:.1f}, donor pool {len(pool)} down to '
          f'{pool[-1]["redness"]:.1f}')
    if len(inputs) < a.n:
        print(f'NOTE: only {len(inputs)} recon examples (raise --per_patient or widen --lesion_frac for more)')

    img = lambda rs: torch.stack([load(Path(a.root) / r['image']) for r in rs]).to(dev)
    msk = lambda rs: [load_mask(Path(a.root) / r['mask']) for r in rs]
    cpu = lambda *ts: [t.clamp(0, 1).cpu() for t in ts]
    l1 = lambda u, v: (u - v).abs().mean((1, 2, 3)).tolist()

    # 1. reconstruction
    x = img(inputs)
    recon, base = model.decode(*model.encode(x), return_parts=True)[:2]
    x, base, recon = cpu(x, base, recon)
    m = msk(inputs)
    out = Path(a.out) / 'recon'
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, r in enumerate(inputs):
        for tag, t, mm in (('input', x[i], m[i]), ('baseline', base[i], None), ('recon', recon[i], m[i])):
            save_png(out / f'{i + 1:02d}_{tag}.png', t, mm)
        rows.append({'n': i + 1, 'image': r['image'], 'patient_id': r['patient_id'],
                     'erythema_fraction': r['erythema_fraction'], 'red_a_contrast': round(r['redness'], 2),
                     'l1_recon_vs_input': round(l1(recon[i:i + 1], x[i:i + 1])[0], 4)})
    write_csv(out / 'examples.csv', rows)
    grid(out / 'grid.png', [[x[i], base[i], recon[i]] for i in range(len(inputs))],
         ['input X', 'baseline D(T,P)', 'recon X^'], [[m[i], None, m[i]] for i in range(len(inputs))])

    # 2. lesion transplant
    def transplant(hrows, drows):
        xh, xd = img(hrows), img(drows)
        t_h, p_h, mu_h = model.encode(xh)
        mu_d = model.encode(xd)[2]
        base_h = model.decode(t_h, p_h, mu_h, return_parts=True)[1]
        resid = model.decode(t_h, p_h, mu_d, return_parts=True)[4]
        xp = (xh + a.inject_scale * resid).clamp(0, 1)
        recon_p, base_p = model.decode(*model.encode(xp), return_parts=True)[:2]
        return cpu(xh, xd, xp, base_p, base_h, recon_p)

    pairs = [(int(rng.integers(len(hea))), int(rng.integers(len(pool)))) for _ in range(a.candidates)]
    cand = []
    for s0 in range(0, len(pairs), a.batch):
        ch = pairs[s0:s0 + a.batch]
        xh, xd, xp, base_p, base_h, recon_p = transplant([hea[h] for h, _ in ch], [pool[d] for _, d in ch])
        md = torch.stack(msk([pool[d] for _, d in ch]))[:, None]
        vis = ((xp - xh).abs() * md).sum((1, 2, 3)) / (3 * md.sum((1, 2, 3))).clamp(min=1) * 255
        for j, (h, d) in enumerate(ch):
            cand.append({'h': h, 'd': d, 'healthy_image': hea[h]['image'], 'donor_image': pool[d]['image'],
                         'donor_red_a_contrast': round(pool[d]['redness'], 2),
                         'lesion_visibility_grey': round(float(vis[j]), 2),
                         'l1_transplant_baseline_vs_healthy': round(l1(base_p[j:j + 1], xh[j:j + 1])[0], 4),
                         'l1_healthy_baseline_vs_healthy': round(l1(base_h[j:j + 1], xh[j:j + 1])[0], 4),
                         'l1_transplant_recon_vs_transplant': round(l1(recon_p[j:j + 1], xp[j:j + 1])[0], 4)})
    thr = np.percentile([c['lesion_visibility_grey'] for c in cand], a.min_visible)
    ok = [c for c in cand if c['lesion_visibility_grey'] >= thr]
    for k in ('l1_transplant_baseline_vs_healthy', 'l1_transplant_recon_vs_transplant'):
        for r_, c in enumerate(sorted(ok, key=lambda c: c[k])):
            c['score'] = c.get('score', 0) + r_
    chosen, used_h, used_d = [], set(), {}
    for c in sorted(ok, key=lambda c: c['score']):
        if c['h'] not in used_h and used_d.get(c['d'], 0) < a.donor_max and len(chosen) < a.n:
            chosen.append(c)
            used_h.add(c['h'])
            used_d[c['d']] = used_d.get(c['d'], 0) + 1
    out = Path(a.out) / 'transplant'
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'all_candidates.csv', [{k: v for k, v in c.items() if k not in ('h', 'd')} for c in cand])
    print(f'transplant: {len(cand)} candidates, {len(ok)} with lesion visibility >= {thr:.1f} grey levels, '
          f'{len(chosen)} picked')
    healthy, donors = [hea[c['h']] for c in chosen], [pool[c['d']] for c in chosen]
    xh, xd, xp, base_p, base_h, recon_p = transplant(healthy, donors)
    md = msk(donors)
    b_vs_h, r_vs_p, bh_vs_h = l1(base_p, xh), l1(recon_p, xp), l1(base_h, xh)
    rows = []
    for i, c in enumerate(chosen):
        panels = (('healthy', xh[i], None), ('donor', xd[i], md[i]), ('transplant', xp[i], md[i]),
                  ('transplant_baseline', base_p[i], None), ('healthy_baseline', base_h[i], None),
                  ('transplant_recon', recon_p[i], md[i]))
        for tag, t, mm in panels:
            save_png(out / f'{i + 1:02d}_{tag}.png', t, mm)
        rows.append({'n': i + 1, 'donor_erythema_fraction': donors[i]['erythema_fraction'],
                     **{k: v for k, v in c.items() if k not in ('h', 'd')}})
    write_csv(out / 'examples.csv', rows)
    grid(out / 'grid.png', [[xh[i], xd[i], xp[i], base_p[i], base_h[i], recon_p[i]] for i in range(len(chosen))],
         ['healthy x_h', 'donor', "transplant x'", "D(T',P') of x'", 'D(T,P) of x_h', "X^' of x'"],
         [[None, md[i], md[i], None, None, md[i]] for i in range(len(chosen))])
    print('mean L1  D(T\',P\') vs x_h %.4f | D(T,P) of x_h vs x_h %.4f | X^\' vs x\' %.4f'
          % (np.mean(b_vs_h), np.mean(bh_vs_h), np.mean(r_vs_p)))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
