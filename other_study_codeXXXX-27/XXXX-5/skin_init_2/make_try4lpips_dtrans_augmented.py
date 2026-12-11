#!/usr/bin/env python3
"""Disease-transfer augmentation with the try4+LPIPS model.

For each HEALTHY train patch (698, unused by the recolour arms):
  encode target -> (t_h, p_h); pick a same-region diseased donor from the
  labeled train split; encode donor -> mu_d; decode(t_h, p_h, mu_d) paints the
  donor's lesion onto the healthy skin. The transferred mask is the gate that
  renders the delta -- sigmoid(gate_logit) > 0.5 -- so image and mask are
  aligned BY CONSTRUCTION. Output: new label-1 train cases (image + mask png).
"""
import csv
import sys
from collections import defaultdict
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
REL = Path('/XXXX-31/XXXX-11/XXXX-5/scci/gvhd_aug20_rel.csv')
OUT = Path('/XXXX-31/XXXX-11/XXXX-5/comparison_midl/try4lpips_dtrans_augmented_20pct')
CKPT = Path('/XXXX-31/XXXX-11/XXXX-5/oct_NIH/try4_unsupervised/minimal_lpips/best_dice.pt')
SEED = 42

def region_of(rel_name):
    d = Path(rel_name).parent.name          # NIH-000132_lower_leg
    return '_'.join(d.split('_')[1:]).replace('_', ' ').lower()

def load_rgb_tensor(path):
    with Image.open(path) as im:
        return TF.to_tensor(TF.resize(im.convert('RGB'), [256, 256]))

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

    # donor pool: labeled train, diseased, with mask
    donors = defaultdict(list)
    for r in csv.DictReader(open(ROOT / 'XXXX-34', newline='')):
        if r['split'] == 'train' and r['label'] == '1' and r.get('mask'):
            donors[r['body_region'].strip().lower()].append(r)
    print('donor regions:', {k: len(v) for k, v in sorted(donors.items())}, flush=True)

    targets = [r for r in csv.DictReader(open(REL, newline='')) if r['label'] == '0']
    print(f'healthy targets: {len(targets)}', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for r in targets:
        (OUT / Path(r['name']).parent).mkdir(parents=True, exist_ok=True)
    written, examples = [], None
    B = 8
    for s in range(0, len(targets), B):
        chunk = targets[s:s + B]
        xs, donor_rows = [], []
        for r in chunk:
            reg = region_of(r['name'])
            pool = donors.get(reg) or [x for v in donors.values() for x in v]
            donor_rows.append(pool[int(rng.integers(len(pool)))])
            xs.append(load_rgb_tensor(ROOT / r['name']))
        x = torch.stack(xs).cuda()
        ds = torch.stack([load_rgb_tensor(ROOT / d['image']) for d in donor_rows]).cuda()
        with torch.no_grad():
            t_h, p_h, _, _ = model.encode(x)
            _, _, mu_d, _ = model.encode(ds)
            recon, base, gate_logit, delta = model.decode(t_h, p_h, mu_d,
                                                          return_parts=True)
            gate = (torch.sigmoid(gate_logit) > 0.5).float()
        if examples is None:
            examples = torch.cat([x[:4], recon[:4],
                                  gate[:4].repeat(1, 3, 1, 1)], 0)
        for j, r in enumerate(chunk):
            rel = Path(r['name'])
            img_rel = rel.parent / f'{rel.stem}_dtrans.png'
            mask_rel = rel.parent / f'{rel.stem}_dtrans_mask.png'
            save_image(recon[j], OUT / img_rel, value_range=(0, 1))
            save_image(gate[j], OUT / mask_rel, value_range=(0, 1))
            written.append({
                'name': img_rel.as_posix(),
                'source_image': r['name'],
                'donor_image': donor_rows[j]['image'],
                'donor_mask': donor_rows[j]['mask'],
                'patient_id': r['patient_id'],
                'region': region_of(r['name']),
                'label': '1',
                'mask': mask_rel.as_posix(),
                'gate_frac': float(gate[j].mean()),
            })
        print(f'transferred {len(written)}/{len(targets)}', flush=True)
    save_image(examples, OUT / 'dtrans_examples.png', nrow=4)
    with open(OUT / 'try4lpips_dtrans_list.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(written[0].keys()))
        w.writeheader()
        w.writerows(written)
    gf = np.array([w['gate_frac'] for w in written])
    print(f'done: {len(written)} -> {OUT}; gate_frac mean {gf.mean():.3f} '
          f'min {gf.min():.3f} max {gf.max():.3f}; empty {int((gf == 0).sum())}')
if __name__ == '__main__':
    main()
