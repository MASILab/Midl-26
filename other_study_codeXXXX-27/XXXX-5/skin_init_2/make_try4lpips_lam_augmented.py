#!/usr/bin/env python3
"""Generate 20% GVHD augmentation with the try4+LPIPS model, STRENGTH-CONTROLLED:
aug = src + lambda*(swapped - src), lambda ~ U(0.4, 0.8) per image (seeded).
Motivation: the aug diagnostic showed downstream Dice ranks inversely with
colour-shift magnitude (dE_whole); the raw swap reaches dE ~16.4, the winning
SCCI/try7 range is ~12.5-14.5. Lambda interpolation tunes dE into that band.
Everything else identical to make_try4lpips_augmented.py.
"""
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
OUT = Path('/XXXX-31/XXXX-11/XXXX-5/comparison_midl/try4lpips_lam_augmented_20pct')
CKPT = Path('/XXXX-31/XXXX-11/XXXX-5/oct_NIH/try4_unsupervised/minimal_lpips/best_dice.pt')
# Per-image strength targeting: each augmented patch gets dE(CIELAB) vs its
# source drawn from [DLO, DHI] -- the try7(12.7)/SCCI(13.8) winning band --
# via individual lambda = clip(target_dE / dE_full_swap, 0.3, 1.0).
DLO, DHI, SEED = 10.0, 14.0, 42

_M65 = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                     [0.2126729, 0.7151522, 0.0721750],
                     [0.0193339, 0.1191920, 0.9503041]])
_WREF = torch.tensor([0.95047, 1.0, 1.08883])

def _to_lab(x):
    """(B,3,H,W) RGB in [0,1] -> (B,3,H,W) CIELAB (D65)."""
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
    """Per-image mean dE76 between two (B,3,H,W) RGB tensors in [0,1] -> (B,)."""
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
    ckpt = torch.load(CKPT, map_location='cpu', weights_only=False)
    a = ckpt['args']
    model = build_model(a)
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
    examples = None
    for x, masks, idxs in loader:
        x = x.cuda()
        masks = masks.cuda()
        with torch.no_grad():
            o = model(x, masks=masks, stochastic=False)
            swapped = model.decode(o['skin'], torch.roll(o['pig'], 1, 0), o['mu'])
            dE_full = lab_de(x, swapped)                      # (B,)
            target = torch.from_numpy(
                rng.uniform(DLO, DHI, size=len(idxs)).astype(np.float32)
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
    save_image(examples, OUT / 'try4lpips_lam_aug_examples.png', nrow=4)
    with open(OUT / 'try4lpips_lam_augmented_list.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['name', 'source_image', 'patient_id',
                                          'label', 'mask', 'lambda',
                                          'dE_target', 'dE_full_swap'])
        w.writeheader()
        w.writerows(written)
    print(f'done: {len(written)} images -> {OUT}')
if __name__ == '__main__':
    main()
