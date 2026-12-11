#!/usr/bin/env python3
"""Delta-E-band SCCI augmentation. The precomputed SCCI translation outputs
(comparison_midl/scci_gvhd/augmented_20pct) are blended back toward the source
so each patch's CIELAB dE from its source falls in a target band -- the same
recipe as the try4+LPIPS / try7 lambda arms:
  aug = src + lam*(scci_out - src), lam = clip(target_dE/dE_full, 0.3, 1.0),
  target_dE ~ U(dlo, dhi) (seed 42). CPU-only: no model, outputs already exist.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.utils import save_image

ROOT = Path('/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease')
SCCI_AUG = Path('/XXXX-31/XXXX-11/XXXX-5/comparison_midl/scci_gvhd/augmented_20pct')
SUBSET = Path('/XXXX-31/XXXX-11/XXXX-5/scci/gvhd_aug20_rel.csv')
SOURCE = Path('/XXXX-31/XXXX-11/XXXX-5/scci/gvhd_aug20_source.csv')
OUTBASE = Path('/XXXX-31/XXXX-11/XXXX-5/comparison_midl')
SIZE = 256
_M65 = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                     [0.2126729, 0.7151522, 0.0721750],
                     [0.0193339, 0.1191920, 0.9503041]])
_WREF = torch.tensor([0.95047, 1.0, 1.08883])


def _to_lab(x):
    lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    M = _M65.to(x.device); wref = _WREF.to(x.device)
    xyz = torch.einsum('bchw,dc->bdhw', lin, M) / wref.view(1, 3, 1, 1)
    eps, kap = 216 / 24389, 24389 / 27
    f = torch.where(xyz > eps, xyz.clamp(min=1e-8) ** (1 / 3),
                    (kap * xyz + 16) / 116)
    return torch.stack([116 * f[:, 1] - 16,
                        500 * (f[:, 0] - f[:, 1]),
                        200 * (f[:, 1] - f[:, 2])], 1)


def lab_de(a, b):
    return ((_to_lab(a) - _to_lab(b)) ** 2).sum(1).sqrt().mean((1, 2))


def load256(p):
    with Image.open(p) as im:
        return TF.to_tensor(TF.resize(im.convert('RGB'), [SIZE, SIZE]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--dlo', type=float, required=True)
    ap.add_argument('--dhi', type=float, required=True)
    a = ap.parse_args()
    OUT = OUTBASE / f'scci_{a.tag}_augmented_20pct'
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    labels = {r['name']: r for r in csv.DictReader(open(SUBSET, newline=''))}
    sources = {r['image']: r for r in csv.DictReader(
        open(SOURCE, newline=''))}
    written = []
    examples = None
    for i, r in enumerate(csv.DictReader(
            open(SCCI_AUG / 'augmented_list.csv', newline=''))):
        name = r['name']
        src_rel = name.replace('_aug_000.png', '.png')
        meta = labels.get(src_rel)
        if meta is None:
            print('skip unknown source', src_rel, flush=True)
            continue
        x = load256(ROOT / src_rel)[None]
        s = load256(SCCI_AUG / name)[None]
        with torch.no_grad():
            dE_full = lab_de(x, s)
            target = float(rng.uniform(a.dlo, a.dhi))
            lam = float(np.clip(target / max(float(dE_full), 1.0), 0.3, 1.0))
            blended = (x + lam * (s - x)).clamp(0, 1)
        out_rel = Path(name)
        (OUT / out_rel.parent).mkdir(parents=True, exist_ok=True)
        save_image(blended[0], OUT / out_rel, normalize=False, value_range=(0, 1))
        if examples is None:
            examples = torch.cat([x[0], blended[0]], 2)
        written.append({
            'name': name,
            'source_image': src_rel,
            'patient_id': meta['patient_id'],
            'label': meta['label'],
            'mask': sources.get(src_rel, {}).get('mask', ''),
            'lambda': lam,
            'dE_target': target,
            'dE_full_scci': float(dE_full),
        })
        if (i + 1) % 100 == 0:
            print(f'{i + 1} done', flush=True)
    save_image(examples, OUT / f'scci_{a.tag}_aug_examples.png')
    with open(OUT / f'scci_{a.tag}_augmented_list.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['name', 'source_image', 'patient_id',
                                          'label', 'mask', 'lambda',
                                          'dE_target', 'dE_full_scci'])
        w.writeheader()
        w.writerows(written)
    print(f'done: {len(written)} images -> {OUT}')


if __name__ == '__main__':
    main()
