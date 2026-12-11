#!/usr/bin/env python3
"""No-swap reference: every TRAINING patch x through try9 without any swap.

Per patch, two sets of measures (qc.py):
  *_real  descriptors of the real patch x (healthy-skin ITA, texture, coverage, lesion
          contrast vs x's own pseudo-healthy base) -> quintile bins and the real
          distribution that adaptive selection fills in
  QC measures of the no-swap output x_hat = D(E(x)), computed exactly as for a candidate
          whose source is x: hita, vis_dice (erythema with a mask), ssim_s and ita_diff
          (x_hat vs x), resid (every patch; QC thresholds use the healthy ones)
-> OUT/reference.csv. Thresholds are derived from it by qc_select.py.

  python qc_aug/reference.py --out OUT --metadata M --root R --model_dir RUN --model_py try9/model.py
"""
import argparse
import csv
from pathlib import Path

import torch

import qc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--metadata', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--model_dir', required=True)
    ap.add_argument('--model_py', required=True)
    ap.add_argument('--ckpt', default='best_auroc.pt')
    ap.add_argument('--frac', type=float, default=0.2)
    ap.add_argument('--batch', type=int, default=32)
    a = ap.parse_args()
    out = Path(a.out)
    dest = out / 'reference.csv'
    if dest.exists():
        print('exists:', dest)
        return
    out.mkdir(parents=True, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = qc.load_model(a.model_py, Path(a.model_dir) / a.ckpt, device)
    root = Path(a.root)
    train, _, _ = qc.train_cells(a.metadata, a.frac)
    rows = []
    for s in range(0, len(train), a.batch):
        chunk = train[s:s + a.batch]
        x = torch.stack([qc.load(root / r['image']) for r in chunk])
        masks = [qc.load_mask(root / r['mask'] if r['mask'] else None) for r in chunk]
        bx, _, _ = qc.analyse(model, x, device)                 # pseudo-healthy base of x
        xh = qc.reconstruct(model, x, device)                   # no-swap output
        bh, gh, rh = qc.analyse(model, xh, device)
        for j, r in enumerate(chunk):
            real = qc.measures(x[j], masks[j], base=bx[j])
            m = qc.measures(xh[j], masks[j], base=bh[j], gate=gh[j], resid=rh[j], ref=x[j])
            rows.append({'image': r['image'], 'patient_id': r['patient_id'], 'group': r['group'],
                         'label': r['label'], 'has_mask': int(bool(r['mask'])),
                         'hita_real': real['hita'], 'texture_real': real['texture'],
                         'coverage_real': real['coverage'], 'contrast_real': real.get('contrast', ''),
                         'hita': m['hita'], 'vis_dice': m.get('vis_dice', ''), 'ssim_s': m['ssim_s'],
                         'ita_diff': m['ita_diff'], 'resid': m['resid']})
        print(f'{len(rows)}/{len(train)}', flush=True)
    tmp = dest.with_suffix('.tmp')
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.rename(dest)
    print('wrote', dest)


if __name__ == '__main__':
    main()
