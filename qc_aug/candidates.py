#!/usr/bin/env python3
"""Candidate pool, one generation round: random one-factor swaps with try9, measured for QC.

Cells and their additions are balanced_anylabel's (plan.allocate, budget frac x n_train).
Swap types (column mode), for a candidate of cell (g, y):
  pig  D(T_src, P_donor, mu_src)  source: label-y patch of the OTHER tone group (erythema:
       with a mask); P donor: group g, any label      label / mask = the source's
  tex  D(T_donor, P_src, mu_src)  source: label-y patch of group g (erythema: with a mask);
       T donor: group g, any label, not the source     label / mask = the source's
  dis  D(T_src, P_src, mu_donor)  (erythema cells only) source: healthy patch of group g;
       mu donor: annotated erythema patch, any tone group   label 1, mask = the donor's
Every donor has an SCCI latent (--latent_names; plan.py's restriction for balanced_anylabel).
Sources are cycled (each once before any twice, so sources repeat only when the pool is
larger than the source set); donors uniform; no (mode, source, donor) twice in the pool.

Round 1 makes --mult x (cell's additions) candidates per eligible (cell, mode). Later rounds
make the counts in --need (written by qc_select.py when a configuration lacks accepted
candidates). Each round: OUT/candidates/round_<R>/images/*.png and candidates.csv (written
last, so a round with a csv is complete; an interrupted round is redone).

Measures per candidate (qc.measures; intended mask = the row's mask; preserved image = the
source): hita, vis_dice, ssim_s, ita_diff, resid, and the descriptors texture, coverage,
contrast. qc_select.py decides which apply to which swap type.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import qc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--metadata', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--model_dir', required=True)
    ap.add_argument('--model_py', required=True)
    ap.add_argument('--ckpt', default='best_auroc.pt')
    ap.add_argument('--latent_names')
    ap.add_argument('--frac', type=float, default=0.2)
    ap.add_argument('--round', type=int, default=1)
    ap.add_argument('--mult', type=int, default=5)
    ap.add_argument('--need', help='JSON {"<g>/<y>|<mode>": n} (rounds > 1)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--batch', type=int, default=32)
    a = ap.parse_args()
    out = Path(a.out)
    rd = out / 'candidates' / f'round_{a.round}'
    if (rd / 'candidates.csv').exists():
        print('exists:', rd / 'candidates.csv')
        return
    (rd / 'images').mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed + 1000 * a.round)
    root = Path(a.root)
    train, cells, extra = qc.train_cells(a.metadata, a.frac)
    ok = qc.latent_filter(a.latent_names)

    if a.need:
        need = {tuple(k.split('|')): int(v) for k, v in json.load(open(a.need)).items()}
    else:
        need = {(f'{g}/{y}', m): a.mult * k for (g, y), k in extra.items() if k > 0 for m in qc.MODES[y]}
    seen = set()                                  # (mode, source, donor) of earlier rounds
    for prev in sorted((out / 'candidates').glob('round_*/candidates.csv')):
        seen |= {(r['mode'], r['source_image'], r['donor_image']) for r in csv.DictReader(open(prev))}

    plan = []
    for (cell, mode), n in sorted(need.items()):
        g, y = cell.split('/')
        lesion = lambda r: y == '0' or bool(r['mask'])
        if mode == 'pig':
            src = [r for r in train if r['label'] == y and r['group'] != g and lesion(r)]
            don = [r for r in train if r['group'] == g and ok(r)]
        elif mode == 'tex':
            src = [r for r in cells[(g, y)] if lesion(r)]
            don = [r for r in train if r['group'] == g and ok(r)]
        else:
            assert y == '1', (cell, mode)
            src = cells[(g, '0')]
            don = [r for r in train if r['label'] == '1' and r['mask'] and ok(r)]
        assert src and don, (cell, mode, len(src), len(don))
        order = []
        while len(order) < n:                     # each source once before any twice
            order += [src[i] for i in rng.permutation(len(src))]
        made = 0
        for s in order[:n]:
            for _ in range(50):
                d = don[rng.integers(len(don))]
                key = (mode, s['image'], d['image'])
                if d['image'] != s['image'] and key not in seen:
                    break
            else:
                continue                          # no fresh donor for this source
            seen.add(key)
            label, mask = ('1', d['mask']) if mode == 'dis' else (s['label'], s['mask'])
            plan.append({'cand_id': f'r{a.round}_{len(plan):06d}', 'round': a.round, 'cell': cell,
                         'group': g, 'label': label, 'mode': mode, 'source_image': s['image'],
                         'donor_image': d['image'], 'patient_id': s['patient_id'], 'mask': mask,
                         'source_group': s['group'], 'donor_group': d['group']})
            made += 1
        print(f'{cell} {mode}: {made} candidates (asked {n}; {len(src)} sources, {len(don)} donors)')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = qc.load_model(a.model_py, Path(a.model_dir) / a.ckpt, device)
    rows = []
    for s in range(0, len(plan), a.batch):
        chunk = plan[s:s + a.batch]
        src = torch.stack([qc.load(root / r['source_image']) for r in chunk])
        don = torch.stack([qc.load(root / r['donor_image']) for r in chunk])
        mode = [r['mode'] for r in chunk]
        with torch.no_grad():
            ts, ps, ms = model.encode(src.to(device))
            td, pd, md = model.encode(don.to(device))
            pick = lambda u, v, m: torch.where(
                torch.tensor([x == m for x in mode], device=device).view(-1, *[1] * (u.dim() - 1)), v, u)
            aug = model.decode(pick(ts, td, 'tex'), pick(ps, pd, 'pig'), pick(ms, md, 'dis')).clamp(0, 1).cpu()
        paths = []
        for j, r in enumerate(chunk):
            p = rd / 'images' / f'{r["cand_id"]}.png'
            Image.fromarray((aug[j].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(p)
            paths.append(p)
        x = torch.stack([qc.load(p) for p in paths])           # measure what was saved
        base, gate, resid = qc.analyse(model, x, device)
        for j, r in enumerate(chunk):
            m = qc.measures(x[j], qc.load_mask(root / r['mask'] if r['mask'] else None),
                            base=base[j], gate=gate[j], resid=resid[j], ref=src[j])
            rows.append({**r, 'path': str(paths[j].resolve()),
                         **{k: m.get(k, '') for k in ('hita', 'vis_dice', 'ssim_s', 'ita_diff', 'resid',
                                                      'texture', 'coverage', 'contrast')}})
        print(f'{len(rows)}/{len(plan)}', flush=True)
    tmp = rd / 'candidates.tmp'
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.rename(rd / 'candidates.csv')
    print('wrote', rd / 'candidates.csv')


if __name__ == '__main__':
    main()
