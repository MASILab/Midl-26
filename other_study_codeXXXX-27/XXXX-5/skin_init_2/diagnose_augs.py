#!/usr/bin/env python3
"""Diagnose the four augmentation arms on the GVHD 20% sets.

Per arm, over every masked augmented patch:
  - dE76 (CIELAB) source->aug, mean inside mask / outside mask / 2-px boundary
    band / whole image  (colour-shift strength and where it lands)
  - gate IoU of the fixed yardstick model (minimal_lpips best_dice) on the
    SOURCE image (reference) vs on the AUG image (lesion detectability drop)
Prints a per-arm table and saves JSON next to the script.
"""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scipy import ndimage

sys.path.insert(0, 'XXXX-27/XXXX-5/skin_init_2/semisupervised_try4_lpips')
from model import Model
from utils import load_checkpoint_compatible

ROOT = Path('/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease')
SOURCE_CSV = Path('/XXXX-31/XXXX-11/XXXX-5/scci/gvhd_aug20_source.csv')
CKPT = Path('/XXXX-31/XXXX-11/XXXX-5/oct_NIH/try4_unsupervised/minimal_lpips/best_dice.pt')
ARMS = {
    'scci': ('/XXXX-31/XXXX-11/XXXX-5/comparison_midl/scci_gvhd/augmented_20pct/augmented_list.csv',
             '/XXXX-31/XXXX-11/XXXX-5/comparison_midl/scci_gvhd/augmented_20pct'),
    'try7': ('/XXXX-31/XXXX-11/XXXX-5/comparison_midl/try7_augmented_20pct/try7_augmented_list.csv',
             '/XXXX-31/XXXX-11/XXXX-5/comparison_midl/try7_augmented_20pct'),
    'try4': ('/XXXX-31/XXXX-11/XXXX-5/comparison_midl/try4_augmented_20pct/try4_augmented_list.csv',
             '/XXXX-31/XXXX-11/XXXX-5/comparison_midl/try4_augmented_20pct'),
    'try4lpips': ('/XXXX-31/XXXX-11/XXXX-5/comparison_midl/try4lpips_augmented_20pct/try4lpips_augmented_list.csv',
                  '/XXXX-31/XXXX-11/XXXX-5/comparison_midl/try4lpips_augmented_20pct'),
}
SIZE = 256

def load_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB').resize((SIZE, SIZE), Image.BILINEAR),
                          dtype=np.float32) / 255.0

def load_mask(path):
    with Image.open(path) as im:
        m = np.asarray(im.convert('L').resize((SIZE, SIZE), Image.Resampling.NEAREST))
    m = m.astype(np.float32)
    return (m > 0.5) if m.max() <= 1.0 else (m > 127)

def to_lab(x):
    """x: (...,3) float RGB in [0,1] -> CIELAB (D65)."""
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ M.T / np.array([0.95047, 1.0, 1.08883])
    eps, kap = 216 / 24389, 24389 / 27
    f = np.where(xyz > eps, np.cbrt(xyz), (kap * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], -1)

def main():
    device = torch.device('cuda')
    ckpt = torch.load(CKPT, map_location='cpu', weights_only=False)
    a = ckpt['args']
    model = Model(a['size'], a['skin_dim'], a['skin_hw'], a['disease_mode'],
                  a['disease_dim'], a['disease_hw'], a['cond'], a['ortho_dim'],
                  a.get('skin_upsample_hw'), a['decoder_width'],
                  pig_dim=a['pig_dim'], decolour=a['decolour'],
                  lesion_dropout_p=a['lesion_dropout_p']).to(device)
    load_checkpoint_compatible(model, CKPT, device)
    model.eval()

    sources = {r['image']: r for r in csv.DictReader(open(SOURCE_CSV, newline=''))}
    out = {}
    for arm, (list_csv, aug_dir) in ARMS.items():
        rows = list(csv.DictReader(open(list_csv, newline='')))
        sums = {'in': [0.0, 0], 'out': [0.0, 0], 'bnd': [0.0, 0]}
        de_all, ious_src, ious_aug = [], [], []
        n_masked = 0
        for i, r in enumerate(rows):
            name = r['name']
            if 'source_image' in r and r.get('source_image'):
                src_rel = r['source_image']
                mask_rel = r.get('mask', '')
            else:  # SCCI: derive source from name, mask from source csv
                src_rel = name.replace('_aug_000.png', '.png')
                mask_rel = sources.get(src_rel, {}).get('mask', '')
            aug = load_rgb(Path(aug_dir) / name)
            src = load_rgb(ROOT / src_rel)
            lab_s, lab_a = to_lab(src), to_lab(aug)
            de = np.sqrt(((lab_s - lab_a) ** 2).sum(-1))
            de_all.append(de.mean())
            if mask_rel:
                m = load_mask(ROOT / mask_rel)
                n_masked += 1
                band = ndimage.binary_dilation(m, iterations=2) & ~ndimage.binary_erosion(m, iterations=2)
                if (~m).any():
                    sums['out'][0] += de[~m].sum(); sums['out'][1] += (~m).sum()
                if m.any():
                    sums['in'][0] += de[m].sum(); sums['in'][1] += m.sum()
                if band.any():
                    sums['bnd'][0] += de[band].sum(); sums['bnd'][1] += band.sum()
                with torch.no_grad():
                    x = torch.from_numpy(aug.transpose(2, 0, 1)).unsqueeze(0).to(device)
                    g = model(x, stochastic=False)['gate'][0, 0].cpu().numpy()
                    xs = torch.from_numpy(src.transpose(2, 0, 1)).unsqueeze(0).to(device)
                    gs = model(xs, stochastic=False)['gate'][0, 0].cpu().numpy()
                def iou(gm):
                    p = gm > 0.5
                    return ((p & m).sum() / max((p | m).sum(), 1))
                ious_aug.append(iou(g))
                ious_src.append(iou(gs))
            if (i + 1) % 200 == 0:
                print(f'{arm} {i+1}/{len(rows)}', flush=True)
        res = {
            'n': len(rows), 'n_masked': n_masked,
            'dE_inside': sums['in'][0] / max(sums['in'][1], 1),
            'dE_outside': sums['out'][0] / max(sums['out'][1], 1),
            'dE_boundary2px': sums['bnd'][0] / max(sums['bnd'][1], 1),
            'dE_whole': float(np.mean(de_all)),
            'gateIoU_source': float(np.mean(ious_src)),
            'gateIoU_aug': float(np.mean(ious_aug)),
            'gateIoU_drop': float(np.mean(ious_src) - np.mean(ious_aug)),
        }
        out[arm] = res
        print(arm, json.dumps({k: round(v, 4) for k, v in res.items()}), flush=True)
    Path('XXXX-27/XXXX-5/skin_init_2/aug_diagnosis.json').write_text(json.dumps(out, indent=1))
    print('saved aug_diagnosis.json')

if __name__ == '__main__':
    main()
