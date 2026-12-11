#!/usr/bin/env python3
"""Lambda-band sweep generator: parameterized variant of
make_try4lpips_lam_augmented.py. Usage:
  python make_lamsweep_augmented.py --dlo 6 --dhi 10 --tag b68
"""
import argparse
import csv
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF
from torchvision.utils import save_image
CODE = Path('XXXX-27/XXXX-5/skin_init_2/semisupervised_try4_lpips')
sys.path.insert(0, str(CODE))
from model import Model
from utils import load_checkpoint_compatible
ROOT = Path('/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease')
SUBSET = Path('/XXXX-31/XXXX-11/XXXX-5/scci/gvhd_aug20_rel.csv')
SOURCE = Path('/XXXX-31/XXXX-11/XXXX-5/scci/gvhd_aug20_source.csv')
CKPT = Path('/XXXX-31/XXXX-11/XXXX-5/oct_NIH/try4_unsupervised/minimal_lpips/best_dice.pt')
SEED = 42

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

class PatchDataset(Dataset):
    def __init__(self, rows, root, size=256):
        self.rows = rows
        self.root = Path(root)
        self.size = size
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        with Image.open(self.root / r['image']) as im:
            x = TF.to_tensor(TF.resize(im.convert('RGB'), [self.size, self.size]))
        if r.get('mask'):
            with Image.open(self.root / r['mask']) as mk:
                mk = TF.resize(mk.convert('L'), [self.size, self.size],
                               interpolation=TF.InterpolationMode.NEAREST)
                mask = (TF.to_tensor(mk) > 0.5).float()
        else:
            mask = torch.full((1, self.size, self.size), float('nan'))
        return x, mask, i

def build_model(a):
    return Model(
        a['size'], a['skin_dim'], a['skin_hw'], a['disease_mode'],
        a['disease_dim'], a['disease_hw'], a['cond'], a['ortho_dim'],
        a.get('skin_upsample_hw'), a['decoder_width'],
        pig_dim=a['pig_dim'], decolour=a['decolour'],
        lesion_dropout_p=a['lesion_dropout_p'],
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dlo', type=float, required=True)
    ap.add_argument('--dhi', type=float, required=True)
    ap.add_argument('--tag', type=str, required=True)
    a = ap.parse_args()
    OUT = Path(f'/XXXX-31/XXXX-11/XXXX-5/comparison_midl/try4lpips_lam{a.tag}_augmented_20pct')
    ckpt = torch.load(CKPT, map_location='cpu', weights_only=False)
    ma = ckpt['args']
    model = build_model(ma)
    load_checkpoint_compatible(model, CKPT, torch.device('cuda'))
    model.eval().cuda()
    rng = np.random.default_rng(SEED)
    rows = list(csv.DictReader(open(SUBSET, newline='')))
    source_rows = {r['image']: r for r in csv.DictReader(open(SOURCE, newline=''))}
    OUT.mkdir(parents=True, exist_ok=True)
    for r in rows:
        src = source_rows.get(r['name'], {})
        r['image'] = r['name']
        r['mask'] = src.get('mask', '')
        (OUT / Path(r['name']).parent).mkdir(parents=True, exist_ok=True)
    ds = PatchDataset(rows, ROOT)
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=4)
    written = []
    for x, masks, idxs in loader:
        x = x.cuda()
        masks = masks.cuda()
        with torch.no_grad():
            o = model(x, masks=masks, stochastic=False)
            swapped = model.decode(o['skin'], torch.roll(o['pig'], 1, 0), o['mu'])
            dE_full = lab_de(x, swapped)
            target = torch.from_numpy(
                rng.uniform(a.dlo, a.dhi, size=len(idxs)).astype(np.float32)
            ).to(x.device)
            lam = (target / dE_full.clamp(min=1.0)).clamp(0.3, 1.0).view(-1, 1, 1, 1)
            blended = (x + lam * (swapped - x)).clamp(0, 1)
        for j, i in enumerate(idxs.tolist()):
            r = rows[i]
            rel = Path(r['name'])
            out_rel = rel.parent / f'{rel.stem}_aug_000.png'
            save_image(blended[j], OUT / out_rel, normalize=False, value_range=(0, 1))
            written.append({
                'name': out_rel.as_posix(),
                'source_image': r['name'],
                'patient_id': r['patient_id'],
                'label': r['label'],
                'mask': source_rows.get(r['name'], {}).get('mask', ''),
                'lambda': float(lam[j]),
                'dE_target': float(target[j]),
                'dE_full_swap': float(dE_full[j]),
            })
        print(f'generated {len(written)}/{len(rows)}', flush=True)
    with open(OUT / f'try4lpips_lam{a.tag}_augmented_list.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['name', 'source_image', 'patient_id',
                                          'label', 'mask', 'lambda',
                                          'dE_target', 'dE_full_swap'])
        w.writeheader()
        w.writerows(written)
    d_ach = np.array([w['lambda'] * w['dE_full_swap'] for w in written])
    print(f'done: {len(written)} -> {OUT}; achieved dE mean {d_ach.mean():.2f}')
if __name__ == '__main__':
    main()
