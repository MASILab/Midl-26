#!/usr/bin/env python3
"""Illustration: the no-augmentation ResNet misses erythema on the darkest skin.

Searches train, val AND test. Val/test predictions come from <arm>/resnet/*_predictions.csv;
train has none saved, so the arm's best.pt is run on the train patches with the same Platt
scaling (metrics.json) and threshold 0.5. Train predictions are in-sample (the model was fit
on them), so a train miss is a failure to even fit that patch; the CSV says which split.

  misses   erythema patches predicted healthy, darkest first (patch ITA from metadata,
           lower = darker). Top --n_pool saved; the first --n_fail are the picks.
  correct  confidently correct patches (P >= 0.8 for erythema, <= 0.2 for healthy),
           --correct picks of the form tone:label, default light:1 light:0 dark:0
           (light = patch ITA > 28, dark = patch ITA <= --dark_ita); random among the
           qualifying ones (--seed), --n_pool candidates saved per pick.
Outputs (OUTDIR), x2, no lesion outline; the file name says the truth and the prediction:
  miss_NN_diseased_pred-healthy_<split>_ita<ITA>.png
  correct_<light|dark>_<diseased|healthy>_NN_pred-<same>_<split>_ita<ITA>.png
  picks.png (the 6 picks with captions), candidates.csv.

  python final_paper/dark_fail_examples.py --arm_dir OUT/none --out OUTDIR
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = '/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease'


def norm(p):
    return '/'.join(str(p).split('/')[-2:])


def train_predictions(arm_dir, rows, root):
    """Calibrated P(erythema) of the arm's best.pt on rows (train_resnet.py's model + Platt)."""
    import torch
    from torchvision.models import resnet18
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(torch.load(Path(arm_dir) / 'resnet' / 'best.pt', map_location='cpu',
                                     weights_only=False)['model'])
    model = model.to(dev).eval()
    m = json.load(open(Path(arm_dir) / 'resnet' / 'metrics.json'))
    coef, icpt = float(m['platt_coef'][0][0]), float(m['platt_intercept'][0])
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = {}
    with torch.inference_mode():
        for s in range(0, len(rows), 64):
            chunk = rows[s:s + 64]
            x = torch.stack([torch.from_numpy(np.asarray(Image.open(root / r['image']).convert('RGB')
                                                         .resize((256, 256)), np.float32) / 255).permute(2, 0, 1)
                             for r in chunk])
            p = torch.sigmoid(model(((x - mean) / std).to(dev)).flatten()).cpu().numpy()
            p = np.clip(p, 1e-6, 1 - 1e-6)
            cal = 1 / (1 + np.exp(-(coef * np.log(p / (1 - p)) + icpt)))       # Platt, as train_resnet.py
            out.update({r['image']: float(c) for r, c in zip(chunk, cal)})
    return out


def save(path, root, r, scale=2):
    im = Image.open(root / r['image']).convert('RGB').resize((256, 256))
    im.resize((256 * scale, 256 * scale), Image.NEAREST).save(path)


def truth(r):
    return 'diseased' if r['label'] == '1' else 'healthy'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm_dir', default='/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper/gvhd_augmentation/none')
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--metadata')
    ap.add_argument('--out', required=True)
    ap.add_argument('--n_fail', type=int, default=3)
    ap.add_argument('--n_pool', type=int, default=24)
    ap.add_argument('--correct', nargs='+', default=['light:1', 'light:0', 'dark:0'])
    ap.add_argument('--dark_ita', type=float, default=10.0, help='"dark" for the correct picks: patch ITA <= this')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = list(csv.DictReader(open(a.metadata or root / 'XXXX-34', newline='')))

    prob = {}
    for split in ('val', 'test'):
        for r in csv.DictReader(open(Path(a.arm_dir) / 'resnet' / f'{split}_predictions.csv', newline='')):
            prob[norm(r['image'])] = float(r['prob_erythema'])
    prob.update(train_predictions(a.arm_dir, [r for r in meta if r['split'] == 'train'], root))
    rows = [{**r, 'p': prob[r['image']], 'ita': float(r['ita'])} for r in meta
            if r['image'] in prob and r.get('ita_valid', '1') != '0']          # metadata flags unusable ITA
    print(f'{len(rows)} patches with a prediction (train {sum(r["split"] == "train" for r in rows)})')

    misses = sorted([r for r in rows if r['label'] == '1' and r['p'] < 0.5], key=lambda r: r['ita'])
    print(f'erythema predicted healthy: {len(misses)}; darkest patch ITA: '
          + ', '.join(f'{r["ita"]:.0f} ({r["split"]})' for r in misses[:10]))
    rng = np.random.default_rng(a.seed)
    cands, picks = [], []
    for i, r in enumerate(misses[:a.n_pool]):
        f = out / f'miss_{i:02d}_{truth(r)}_pred-healthy_{r["split"]}_ita{r["ita"]:.0f}.png'
        save(f, root, r)
        cands.append({'kind': 'miss', 'rank': i, 'file': f.name, **{k: r[k] for k in ('image', 'split', 'patient_id', 'label', 'p', 'ita')}})
        if i < a.n_fail:
            picks.append(cands[-1])
    for spec in a.correct:
        tone, y = spec.split(':')
        ok = [r for r in rows if r['label'] == y and (r['p'] >= 0.8 if y == '1' else r['p'] <= 0.2)
              and (r['ita'] > 28 if tone == 'light' else r['ita'] <= a.dark_ita)
              and (y == '0' or r['mask'])]
        print(f'correct {spec}: {len(ok)} qualifying')
        for i, j in enumerate(rng.choice(len(ok), min(a.n_pool, len(ok)), replace=False) if ok else []):
            r = ok[j]
            f = out / f'correct_{tone}_{truth(r)}_{i:02d}_pred-{truth(r)}_{r["split"]}_ita{r["ita"]:.0f}.png'
            save(f, root, r)
            cands.append({'kind': f'correct {spec}', 'rank': i, 'file': f.name,
                          **{k: r[k] for k in ('image', 'split', 'patient_id', 'label', 'p', 'ita')}})
            if i == 0:
                picks.append(cands[-1])
    with open(out / 'candidates.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(cands[0]))
        w.writeheader()
        w.writerows(cands)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(picks), figsize=(2.2 * len(picks), 2.7))
    for ax, c in zip(np.atleast_1d(axes), picks):
        ax.imshow(Image.open(out / c['file']))
        t = 'diseased' if c['label'] == '1' else 'healthy'
        said = 'diseased' if c['p'] >= 0.5 else 'healthy'
        ax.set_title(f'{t} → predicted {said}\nP={c["p"]:.2f}, ITA {c["ita"]:.0f}°', fontsize=8,
                     color='#c62828' if t != said else '#2e7d32')
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(out / 'picks.png', dpi=200)
    print('wrote', out / 'picks.png', 'and', len(cands), 'candidates in', out / 'candidates.csv')


if __name__ == '__main__':
    main()
