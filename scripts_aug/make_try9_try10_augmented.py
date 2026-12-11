#!/usr/bin/env python3
"""Generate 20% GVHD raw pig-swap augmentations for try9_soft_dice_rmmd and
try10/soft_dice_rmmd_dis_grad using the exact same protocol as try4/try7:
disease map (mu) and texture (skin) are kept, pigmentation (pig) is rolled
within each batch of 8, preserving the source lesion mask.
"""
import csv
import importlib.util
import json
import sys
from pathlib import Path
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF
from torchvision.utils import save_image

ROOT = Path('/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease')
SUBSET = Path('/XXXX-31/XXXX-11/XXXX-5/scci/gvhd_aug20_rel.csv')
SOURCE = Path('/XXXX-31/XXXX-11/XXXX-5/scci/gvhd_aug20_source.csv')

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

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def build_model(kind, code_dir, cfg):
    sys.path.insert(0, str(code_dir))
    mod = load_module(f'{kind}_model', Path(code_dir) / 'model.py')
    Model = mod.Model
    if kind == 'try9':
        return Model(
            cfg['size'], cfg['skin_dim'], cfg['skin_hw'], cfg['disease_mode'],
            cfg['disease_dim'], cfg['disease_hw'], cfg['cond'], cfg['ortho_dim'],
            cfg.get('skin_upsample_hw'), cfg['decoder_width'],
            pig_dim=cfg['pig_dim'], decolour=cfg['decolour'],
            lesion_dropout_p=cfg['lesion_dropout_p'], residual=cfg['residual'],
            tcons_view=cfg['tcons_view'],
        )
    elif kind == 'try10':
        return Model(
            cfg['size'], cfg['skin_dim'], cfg['skin_hw'], cfg['disease_mode'],
            cfg['disease_dim'], cfg['disease_hw'], cfg['cond'],
            cfg.get('skin_upsample_hw'), cfg['decoder_width'],
            pig_dim=cfg['pig_dim'], decolour=cfg['decolour'],
            lesion_dropout_p=cfg['lesion_dropout_p'], residual=cfg['residual'],
            tcons_view=cfg['tcons_view'],
            detach_mu=not cfg.get('no_detach_mu', False),
            upsample=cfg.get('upsample', 'deconv'),
            gate_recon_grad=cfg.get('gate_recon_grad', 1.0),
        )
    else:
        raise ValueError(kind)

def run_one(kind, code_dir, exp_dir, out_dir, tag):
    exp_dir = Path(exp_dir)
    out_dir = Path(out_dir)
    cfg = json.loads((exp_dir / 'config.json').read_text())
    ckpt_path = exp_dir / 'best_auroc.pt'
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model = build_model(kind, code_dir, cfg)
    sd = ckpt['model']
    missing, unexpected = model.load_state_dict(sd, strict=True)
    print(f'[{tag}] loaded {ckpt_path} (epoch {ckpt.get("epoch")}), {len(sd)} tensors, missing={missing}, unexpected={unexpected}', flush=True)
    model.eval().cuda()

    rows = list(csv.DictReader(open(SUBSET, newline='')))
    source_rows = {r['image']: r for r in csv.DictReader(open(SOURCE, newline=''))}
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in rows:
        src = source_rows.get(r['name'], {})
        r['image'] = r['name']
        r['mask'] = src.get('mask', '')
        (out_dir / Path(r['name']).parent).mkdir(parents=True, exist_ok=True)

    ds = PatchDataset(rows, ROOT, size=cfg['size'])
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=4)
    written = []
    examples = None
    for x, masks, idxs in loader:
        x = x.cuda()
        masks = masks.cuda()
        with torch.no_grad():
            o = model(x, masks=masks)
            swapped = model.decode(o['skin'], torch.roll(o['pig'], 1, 0), o['mu'])
        if examples is None:
            examples = torch.cat([x[:4], swapped[:4]], 0)
        for j, i in enumerate(idxs.tolist()):
            r = rows[i]
            rel = Path(r['name'])
            out_rel = rel.parent / f'{rel.stem}_aug_000.png'
            save_image(swapped[j], out_dir / out_rel, normalize=False, value_range=(0, 1))
            written.append({
                'name': out_rel.as_posix(),
                'source_image': r['name'],
                'patient_id': r['patient_id'],
                'label': r['label'],
                'mask': source_rows.get(r['name'], {}).get('mask', ''),
            })
        if len(written) % 200 == 0 or len(written) == len(rows):
            print(f'[{tag}] generated {len(written)}/{len(rows)}', flush=True)

    save_image(examples, out_dir / f'{tag}_aug_examples.png', nrow=4)
    list_csv = out_dir / f'{tag}_augmented_list.csv'
    with open(list_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['name', 'source_image', 'patient_id', 'label', 'mask'])
        w.writeheader()
        w.writerows(written)
    print(f'[{tag}] done: {len(written)} images -> {out_dir}', flush=True)

if __name__ == '__main__':
    run_one(
        'try9',
        'XXXX-27/XXXX-1/XXXX-18/try9',
        '/XXXX-31/XXXX-11/XXXX-1/workspace-2/gvhd_experiments_ablation/try9_soft_dice_rmmd',
        '/XXXX-31/XXXX-11/XXXX-5/comparison_midl/try9_rmmd_augmented_20pct',
        'try9_rmmd',
    )
    run_one(
        'try10',
        'XXXX-27/XXXX-1/XXXX-18/try10',
        '/XXXX-31/XXXX-11/XXXX-1/workspace-2/try10/soft_dice_rmmd_dis_grad',
        '/XXXX-31/XXXX-11/XXXX-5/comparison_midl/try10_dis_grad_augmented_20pct',
        'try10_dis_grad',
    )
