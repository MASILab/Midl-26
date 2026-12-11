#!/usr/bin/env python3
"""Generate 20% GVHD augmentation with the try7+LPIPS model, band-CONTROLLED:
aug = src + lambda*(swapped - src), per-image lambda = clip(target_dE/dE_full,
0.3, 1.0), target_dE ~ U(dlo, dhi) (seeded). Clone of make_try7_lam_augmented
with --tag/--dlo/--dhi; only the target band differs (lam = U(10,14) exists).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF
from torchvision.utils import save_image

CODE = Path('XXXX-27/XXXX-5/code/XXXX-18/try7')
sys.path.insert(0, str(CODE))
from model import Model
from utils import load_checkpoint_compatible

ROOT = Path('/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease')
SUBSET = Path('/XXXX-31/XXXX-11/XXXX-5/scci/gvhd_aug20_rel.csv')
OUTBASE = Path('/XXXX-31/XXXX-11/XXXX-5/comparison_midl')
CKPT = Path('/XXXX-31/XXXX-11/XXXX-5/comparison_midl/gvhd_try7_labeled/best_auroc.pt')
CONFIG = Path('/XXXX-31/XXXX-11/XXXX-5/comparison_midl/gvhd_try7_labeled/config.json')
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
        a['skin_upsample_hw'], a['decoder_width'],
        pig_dim=a['pig_dim'], decolour=a['decolour'],
        lesion_dropout_p=a['lesion_dropout_p'], residual=a['residual'],
        tcons_view=a['tcons_view'],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--dlo', type=float, required=True)
    ap.add_argument('--dhi', type=float, required=True)
    args = ap.parse_args()
    OUT = OUTBASE / f'try7_{args.tag}_augmented_20pct'
    cfg = json.loads(CONFIG.read_text())
    model = build_model(cfg)
    load_checkpoint_compatible(model, CKPT, torch.device('cuda'))
    model.eval().cuda()
    rng = np.random.default_rng(SEED)
    rows = list(csv.DictReader(open(SUBSET, newline='')))
    source_rows = {r['image']: r for r in csv.DictReader(
        open('/XXXX-31/XXXX-11/XXXX-5/scci/gvhd_aug20_source.csv', newline=''))}
    OUT.mkdir(parents=True, exist_ok=True)
    for r in rows:
        src = source_rows.get(r['name'], {})
        r['image'] = r['name']
        r['mask'] = src.get('mask', '')
        (OUT / Path(r['name']).parent).mkdir(parents=True, exist_ok=True)
    ds = PatchDataset(rows, ROOT)
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=4)
    written = []
    examples = None
    for x, masks, idxs in loader:
        x = x.cuda()
        masks = masks.cuda()
        with torch.no_grad():
            o = model(x, masks=masks)
            swapped = model.decode(o['skin'], torch.roll(o['pig'], 1, 0), o['mu'])
            dE_full = lab_de(x, swapped)
            target = torch.from_numpy(
                rng.uniform(args.dlo, args.dhi, size=len(idxs)).astype(np.float32)
            ).to(x.device)
            lam = (target / dE_full.clamp(min=1.0)).clamp(0.3, 1.0).view(-1, 1, 1, 1)
            blended = (x + lam * (swapped - x)).clamp(0, 1)
        if examples is None:
            examples = torch.cat([x[:4], blended[:4]], 0)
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
    save_image(examples, OUT / f'try7_{args.tag}_aug_examples.png', nrow=4)
    with open(OUT / f'try7_{args.tag}_augmented_list.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['name', 'source_image', 'patient_id',
                                          'label', 'mask', 'lambda',
                                          'dE_target', 'dE_full_swap'])
        w.writeheader()
        w.writerows(written)
    print(f'done: {len(written)} images -> {OUT}')


if __name__ == '__main__':
    main()
