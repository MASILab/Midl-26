#!/usr/bin/env python3
"""Why does balanced SCCI augmentation hurt light-skin classification while random does not?
Read-only diagnostics on existing arms of the main study (no training, no generation).

  1 stats      stats.json contrasts among the listed arms that involve SCCI (paired patch
               and patient-cluster bootstraps, already computed by stats.py), e.g. SCCI
               balanced vs random, donor label (scci_balanced vs scci_balanced_anylabel)
  2 tone       from each arm's aug/aug_list.csv (whole-patch mean ITA, as generate.py logs):
               per cell, mean source / output ITA, mean |shift|; balanced arms: share of
               outputs on the wrong side of 28 deg for the target cell's tone group; random
               arms: share that crossed 28 deg (their target tone is the donor's, which SCCI
               draws itself, so it is unknown)
  3 scores     test (and val) ResNet predictions per tone group x label: n, mean
               P(erythema), share predicted erythema (threshold 0.5 on the calibrated
               output), AUROC; and the difference from `none` (more false positives on
               healthy skin vs more missed lesions)
  4 images     (needs torch; skip with --no_images) up to --per_cell synthetic patches per
               cell per arm, and the same number of REAL training patches of that cell:
               try9 as an analyser (qc_aug/qc.py measures): healthy-skin ITA, disease
               residual |r| and lesion-gate area on healthy-labelled patches, visible Dice
               and lesion contrast on erythema-labelled ones; share beyond the real cell's
               p90 (residual, gate area) or below its p10 (visible Dice)
  5 probe      realism: ImageNet ResNet18 features (fixed, the train_resnet.py
               initialisation), L2 logistic regression real vs synthetic per arm and cell,
               5-fold out-of-fold AUROC. ~0.5 = indistinguishable; dup_balanced is the control
Patient-level tone groups as everywhere (median ITA of the patient's healthy patches in the
split, light = ITA > 28). Writes OUT/scci_diagnostics/*.csv and report.md.

  GEN_PY=XXXX-27/XXXX-1/XXXX-30/bin/python
  $GEN_PY final_paper/scci_diagnostics.py OUT --model_dir RUN      (RUN = try9_soft_dice_rmmd)
"""
import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from quick_ci import CUT, ROOT, auroc, norm                     # noqa: E402

from quick_ci import NONE, SECTIONS                              # noqa: E402

ARMS = [NONE[0]] + [a for _, rows in SECTIONS for a, _ in rows]  # the arms of the paper tables


def groups_of(rows):
    h, every = defaultdict(list), defaultdict(list)
    for r in rows:
        every[r['patient_id']].append(float(r['ita']))
        if r['label'] == '0':
            h[r['patient_id']].append(float(r['ita']))
    return {p: 'light' if statistics.median(h[p] or every[p]) > CUT else 'dark' for p in every}


def write(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, restval='')
        w.writeheader()
        w.writerows(rows)


def table(rows, cols, fmt=None):
    fmt = fmt or {}
    f = lambda k, v: (fmt[k].format(v) if k in fmt and isinstance(v, (int, float)) and np.isfinite(v) else
                      ('—' if v is None or (isinstance(v, float) and not np.isfinite(v)) else str(v)))
    return ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)] + \
        ['| ' + ' | '.join(f(c, r.get(c, '')) for c in cols) + ' |' for r in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--arms', nargs='+', default=ARMS)
    ap.add_argument('--metadata')
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--model_dir', help='try9 run dir (best_auroc.pt); needed for part 4')
    ap.add_argument('--model_py', default=str(HERE.parent / 'try9' / 'model.py'))
    ap.add_argument('--per_cell', type=int, default=300)
    ap.add_argument('--no_images', action='store_true', help='parts 1-3 only (no torch)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    out, root = Path(a.out), Path(a.root)
    meta = list(csv.DictReader(open(a.metadata or root / 'XXXX-34', newline='')))
    dst = out / 'scci_diagnostics'
    dst.mkdir(exist_ok=True)
    arms = [x for x in a.arms if (out / x).is_dir()]
    for x in a.arms:
        if x not in arms:
            print('missing arm, skipped:', out / x)
    R = ['# SCCI balanced vs random: diagnostics', '', f'Output: `{out}`. Arms: ' + ', '.join(arms), '']

    # ------------------------------------------------------------ 1. stats.json contrasts
    rows = []
    sj = out / 'stats.json'
    if sj.exists():
        for t in json.load(open(sj))['tables']:
            for r in t['rows']:
                if r['A'] in arms and r['B'] in arms and 'scci' in r['A'] + r['B']:
                    pb, cb = r['patch_bootstrap'], r['cluster_bootstrap']
                    rows.append({'metric': t['metric'], 'level': t['level'], 'subgroup': t['subgroup'],
                                 'question': r['question'], 'A': r['A'], 'B': r['B'], 'A_value': r['A_value'],
                                 'B_value': r['B_value'], 'delta': r['delta'],
                                 'patch_ci': f'[{pb["ci"][0]:.3f}, {pb["ci"][1]:.3f}]' if pb['ci'][0] is not None else '—',
                                 'patch_p': pb['p'], 'cluster_ci': f'[{cb["ci"][0]:.3f}, {cb["ci"][1]:.3f}]'
                                 if cb['ci'][0] is not None else '—', 'cluster_p': cb['p']})
    write(dst / 'stats_scci.csv', rows)
    R += ['## 1. Paired comparisons already in stats.json (A − B)', '']
    R += table(rows, ['metric', 'level', 'subgroup', 'question', 'A', 'B', 'A_value', 'B_value', 'delta',
                      'patch_ci', 'patch_p', 'cluster_ci', 'cluster_p'],
               {'A_value': '{:.3f}', 'B_value': '{:.3f}', 'delta': '{:+.3f}', 'patch_p': '{:.3f}', 'cluster_p': '{:.3f}'}) \
        if rows else ['(no stats.json, or no SCCI contrasts among these arms)']

    # ------------------------------------------------------------ 2. tone landing
    train = [r for r in meta if r['split'] == 'train']
    tg = groups_of(train)
    rows, aug = [], {}
    for arm in arms:
        p = out / arm / 'aug' / 'aug_list.csv'
        if not p.exists():
            continue
        aug[arm] = list(csv.DictReader(open(p, newline='')))
        balanced = 'random' not in arm
        by = defaultdict(list)
        for r in aug[arm]:
            by[r['cell']].append(r)
        for cell, cs in sorted(by.items()):
            g = cell.split('/')[0]
            s = np.array([float(r['ita_source']) for r in cs])
            o = np.array([float(r['ita_aug']) for r in cs])
            row = {'arm': arm, 'cell': cell, 'n': len(cs), 'ita_source': s.mean(), 'ita_output': o.mean(),
                   'mean_abs_shift': np.abs(o - s).mean()}
            if balanced:
                row['wrong_side_%'] = 100 * np.mean((o > CUT) != (g == 'light'))
            else:
                row['crossed_28_%'] = 100 * np.mean((o > CUT) != (s > CUT))
            rows.append(row)
    write(dst / 'tone_landing.csv', rows)
    R += ['', '## 2. Tone landing (whole-patch mean ITA; cell = target cell for balanced arms, source cell for random)', '']
    R += table(rows, ['arm', 'cell', 'n', 'ita_source', 'ita_output', 'mean_abs_shift', 'wrong_side_%', 'crossed_28_%'],
               {k: '{:.1f}' for k in ('ita_source', 'ita_output', 'mean_abs_shift', 'wrong_side_%', 'crossed_28_%')})

    # ------------------------------------------------------------ 3. score shifts
    rows = []
    for split in ('val', 'test'):
        sm = [r for r in meta if r['split'] == split]
        pg = groups_of(sm)
        grp = {r['image']: pg[r['patient_id']] for r in sm}
        base = {}
        for arm in arms:
            p = out / arm / 'resnet' / f'{split}_predictions.csv'
            if not p.exists():
                continue
            P = [(grp[norm(r['image'])], r['true_label'], float(r['prob_erythema']))
                 for r in csv.DictReader(open(p, newline=''))]
            for g in ('light', 'dark'):
                q = [(y, s) for gg, y, s in P if gg == g]
                au = auroc(np.array([int(y) for y, _ in q]), np.array([s for _, s in q]))
                for y in ('0', '1'):
                    s = np.array([v for yy, v in q if yy == y])
                    if not len(s):
                        continue
                    row = {'split': split, 'arm': arm, 'group': g, 'label': 'erythema' if y == '1' else 'healthy',
                           'n': len(s), 'mean_p': s.mean(), 'pred_erythema_%': 100 * np.mean(s > 0.5), 'auroc_group': au}
                    key = (g, y)
                    if arm == 'none':
                        base[key] = row
                    if key in base and arm != 'none':
                        row['d_mean_p_vs_none'] = row['mean_p'] - base[key]['mean_p']
                        row['d_pred_%_vs_none'] = row['pred_erythema_%'] - base[key]['pred_erythema_%']
                    rows.append(row)
    write(dst / 'score_shifts.csv', rows)
    R += ['', '## 3. Where the errors land (ResNet, threshold 0.5 on the calibrated output)', '',
          'Healthy rows: pred_erythema_% = false-positive rate. Erythema rows: = sensitivity.', '']
    R += table(rows, ['split', 'arm', 'group', 'label', 'n', 'mean_p', 'pred_erythema_%', 'auroc_group',
                      'd_mean_p_vs_none', 'd_pred_%_vs_none'],
               {'mean_p': '{:.3f}', 'pred_erythema_%': '{:.1f}', 'auroc_group': '{:.3f}',
                'd_mean_p_vs_none': '{:+.3f}', 'd_pred_%_vs_none': '{:+.1f}'})

    if a.no_images:
        (dst / 'report.md').write_text('\n'.join(R) + '\n')
        print('\n'.join(R))
        return

    # ------------------------------------------------------------ 4 + 5. images (torch)
    import torch
    sys.path.insert(0, str(HERE.parent / 'qc_aug'))
    import qc
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    rng = np.random.default_rng(a.seed)
    model = qc.load_model(a.model_py, Path(a.model_dir) / 'best_auroc.pt', device) if a.model_dir else None
    if model is None:
        print('no --model_dir: part 4 (try9 measures) skipped')
    from torchvision.models import ResNet18_Weights, resnet18
    feat_net = resnet18(weights=ResNet18_Weights.DEFAULT)
    feat_net.fc = torch.nn.Identity()
    feat_net = feat_net.to(device).eval()
    mean_ = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std_ = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    cells = defaultdict(list)
    for r in train:
        cells[f'{tg[r["patient_id"]]}/{r["label"]}'].append(r)
        cells[f'any/{r["label"]}'].append(r)          # reference for random arms (target tone unknown)

    def sample(rows_):
        return [rows_[i] for i in rng.choice(len(rows_), min(a.per_cell, len(rows_)), replace=False)]

    def run(items):
        """items: (image path, mask path or '') -> (measure dicts, features)."""
        M, Fs = [], []
        for s in range(0, len(items), 32):
            chunk = items[s:s + 32]
            x = torch.stack([qc.load(p) for p, _ in chunk])
            masks = [qc.load_mask(m) if m else None for _, m in chunk]
            with torch.no_grad():
                Fs.append(feat_net(((x - mean_) / std_).to(device)).cpu())
            if model is not None:
                base, gate, resid = qc.analyse(model, x, device)
                for j in range(len(chunk)):
                    m = qc.measures(x[j], masks[j], base=base[j], gate=gate[j], resid=resid[j])
                    m['gate_area'] = float((gate[j] > 0.5).float().mean())
                    M.append(m)
            else:
                M += [{} for _ in chunk]
        return M, torch.cat(Fs).numpy()

    def probe(fr, fs):
        """5-fold out-of-fold AUROC of L2 logistic regression, synthetic (1) vs real (0)."""
        n = min(len(fr), len(fs))
        if n < 20:
            return np.nan
        X = np.vstack([fr[:n], fs[:n]]).astype(np.float32)
        y = np.r_[np.zeros(n), np.ones(n)]
        idx = rng.permutation(2 * n)
        score = np.zeros(2 * n)
        for k in range(5):
            te = idx[k::5]
            tr = np.setdiff1d(idx, te)
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            Xt = torch.tensor((X[tr] - mu) / sd)
            yt = torch.tensor(y[tr], dtype=torch.float32)
            w = torch.zeros(X.shape[1], requires_grad=True)
            b = torch.zeros(1, requires_grad=True)
            opt = torch.optim.LBFGS([w, b], max_iter=200)

            def closure():
                opt.zero_grad()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt) + 1e-2 * (w * w).sum()
                loss.backward()
                return loss
            opt.step(closure)
            with torch.no_grad():
                score[te] = (torch.tensor((X[te] - mu) / sd) @ w + b).numpy()
        return float(auroc(y, score))

    real = {}
    for cell in sorted(cells):
        rs = sample(cells[cell])
        real[cell] = (*run([(root / r['image'], root / r['mask'] if r['mask'] else '') for r in rs]),
                      np.array([r['image'] for r in rs]))
        print('real', cell, len(rs), flush=True)
    per_image, summ, prob = [], [], []

    def summarise(arm, cell, M, label):
        row = {'arm': arm, 'cell': cell, 'n': len(M)}
        if not M or not M[0]:
            return row
        g = cell.split('/')[0]
        h = np.array([m['hita'] for m in M])
        row['healthy_skin_ita'] = h.mean()
        if g != 'any':
            row['wrong_side_%'] = 100 * np.mean((h > CUT) != (g == 'light'))
        rm = real[cell][0]
        if label == '0':
            for k in ('resid', 'gate_area'):
                v, ref = np.array([m[k] for m in M]), np.array([m[k] for m in rm])
                row[k] = v.mean()
                row[f'{k}_>real_p90_%'] = 100 * np.mean(v > np.percentile(ref, 90))
        else:
            v = np.array([m.get('vis_dice', np.nan) for m in M], float)
            ref = np.array([m.get('vis_dice', np.nan) for m in rm], float)
            row['vis_dice'] = np.nanmean(v)
            row['vis_dice_<real_p10_%'] = 100 * np.nanmean(v < np.nanpercentile(ref, 10))
            row['lesion_contrast'] = np.nanmean([m.get('contrast', np.nan) for m in M])
        return row

    for cell in sorted(cells):
        summ.append(summarise('real (train)', cell, real[cell][0], cell.split('/')[1]))
    for arm in arms:
        if arm not in aug or arm == 'none':
            continue
        by = defaultdict(list)                          # balanced: target cell; random: source cell
        for r in aug[arm]:
            by[r['cell'] if 'random' not in arm else f'{r["cell"]} (source)'].append(r)
        for cell, cs in sorted(by.items()):
            cs = sample(cs)
            M, Fs = run([(Path(r['path']), root / r['mask'] if r['mask'] else '') for r in cs])
            label = cell.split(' ')[0].split('/')[1]
            key = cell if 'random' not in arm else f'any/{label}'     # real reference
            summ.append({**summarise(arm, key, M, label), 'cell': cell})
            keep = ~np.isin(real[key][2], [r['source_image'] for r in cs])   # a real patch is never on both sides
            prob.append({'arm': arm, 'cell': cell, 'n_each': min(len(Fs), int(keep.sum())),
                         'real_vs_synthetic_auroc': probe(real[key][1][keep], Fs)})
            for r, m in zip(cs, M):
                per_image.append({'arm': arm, 'cell': cell, 'path': r['path'], 'source_image': r['source_image'], **m})
            print(arm, cell, len(cs), flush=True)
    write(dst / 'image_measures.csv', per_image)
    write(dst / 'image_summary.csv', summ)
    write(dst / 'probe.csv', prob)
    fm = {k: '{:.3f}' for k in ('resid', 'gate_area', 'vis_dice', 'real_vs_synthetic_auroc')}
    fm.update({k: '{:.1f}' for k in ('healthy_skin_ita', 'wrong_side_%', 'resid_>real_p90_%',
                                     'gate_area_>real_p90_%', 'vis_dice_<real_p10_%', 'lesion_contrast')})
    R += ['', f'## 4. try9 as analyser (up to {a.per_cell} patches per arm and cell; real = training patches of '
          'that cell)', '', 'Healthy-labelled: disease residual and lesion-gate area (share above the real cell\'s '
          'p90 = disease-like). Erythema-labelled: visible Dice of the lesion (share below the real cell\'s p10). '
          'Random arms are grouped by SOURCE cell and compared with real patches of the same label from both tone groups '
          '(their target tone is the donor\'s, unknown for SCCI). wrong_side_% uses healthy-skin ITA.', '']
    R += table(summ, ['arm', 'cell', 'n', 'healthy_skin_ita', 'wrong_side_%', 'resid', 'resid_>real_p90_%', 'gate_area',
                      'gate_area_>real_p90_%', 'vis_dice', 'vis_dice_<real_p10_%', 'lesion_contrast'], fm)
    R += ['', '## 5. Realism probe (ImageNet ResNet18 features, L2 logistic regression, 5-fold out-of-fold AUROC)', '',
          'Real vs synthetic within a cell (random arms: vs real patches of the same label, both tone groups); '
          'real patches that are sources of the sampled synthetic ones are left out. '
          '0.5 = indistinguishable; dup_balanced (real duplicates) is the control.', '']
    R += table(prob, ['arm', 'cell', 'n_each', 'real_vs_synthetic_auroc'], fm)
    (dst / 'report.md').write_text('\n'.join(R) + '\n')
    print('\n'.join(R))
    print('wrote', dst)


if __name__ == '__main__':
    main()
