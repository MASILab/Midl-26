#!/usr/bin/env python3
"""Generate 20% GVHD augmentation with the try4+LPIPS semisupervised model.
Same protocol as make_try4_augmented.py but sourced from the new
minimal_lpips run (try7-style 0.5*(L1+LPIPS) reconstruction).
Disease map (mu) is kept, pigmentation code is rolled within each batch, so
the source label and lesion mask are preserved.
"""
import csv
import sys
from pathlib import Path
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
OUT = Path('/XXXX-31/XXXX-11/XXXX-5/comparison_midl/try4lpips_augmented_20pct')
CKPT = Path('/XXXX-31/XXXX-11/XXXX-5/oct_NIH/try4_unsupervised/minimal_lpips/best_dice.pt')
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
        if examples is None:
            examples = torch.cat([x[:4], swapped[:4]], 0)
        for j, i in enumerate(idxs.tolist()):
            r = rows[i]
            rel = Path(r['name'])
            out_rel = rel.parent / f'{rel.stem}_aug_000.png'
            save_image(swapped[j], OUT / out_rel, normalize=False, value_range=(0, 1))
            written.append({
                'name': out_rel.as_posix(),
                'source_image': r['name'],
                'patient_id': r['patient_id'],
                'label': r['label'],
                'mask': source_rows.get(r['name'], {}).get('mask', ''),
            })
        print(f'generated {len(written)}/{len(rows)}', flush=True)
    save_image(examples, OUT / 'try4lpips_aug_examples.png', nrow=4)
    with open(OUT / 'try4lpips_augmented_list.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['name', 'source_image', 'patient_id', 'label', 'mask'])
        w.writeheader()
        w.writerows(written)
    print(f'done: {len(written)} images -> {OUT}')
if __name__ == '__main__':
    main()
