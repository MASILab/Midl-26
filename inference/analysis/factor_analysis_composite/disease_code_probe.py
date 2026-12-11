#!/usr/bin/env python3
"""Can the disease code tell healthy from diseased, and does the trained
classifier read it the right way?

For each split of a vae_inference.py output dir, AUROC (label 1 = diseased) of
  logit       the model's own linear classifier on the pooled disease code
              (classifier.weight / bias from the checkpoint; skipped for
              models without a classifier, e.g. the simplified try8)
  mean-diff   projection of the pooled code on (mean diseased - mean healthy)
  mean |z|    mean per-token norm of the disease map
  top-k |z|   mean of the k largest token norms (lesions cover part of a patch)
plus the mean token norm on healthy vs diseased patches.

Reading it: a linear classifier on the pooled code can only see a direction.
A centre loss (dcon_target center) asks for a radius (healthy at the origin,
lesions anywhere past a margin). If |z| separates the classes and the logit
does not (or is below 0.5), the classifier and the disease loss disagree.

Usage:
  python disease_code_probe.py --inference_dir DIR [--ckpt CKPT] [--topk 50]
(--ckpt defaults to config.json's ckpt.)
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch


def auc(y, s):
    """ROC AUC via the Mann-Whitney U statistic (ties count half)."""
    y, s = np.asarray(y).astype(bool), np.asarray(s, dtype=np.float64)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float('nan')
    order = np.argsort(s, kind='mergesort')
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):                       # average ranks over ties
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--inference_dir', type=Path, required=True)
    ap.add_argument('--ckpt', type=Path, default=None)
    ap.add_argument('--topk', type=int, default=50)
    a = ap.parse_args()

    d = a.inference_dir
    ckpt = a.ckpt or Path(json.loads((d / 'config.json').read_text())['ckpt'])
    sd = torch.load(ckpt, map_location='cpu', weights_only=False)
    sd = sd.get('model', sd)
    has_cls = 'classifier.weight' in sd
    if has_cls:
        W = sd['classifier.weight'].float().numpy()        # (1, C)
        b = sd['classifier.bias'].float().numpy()           # (1,)
    with (d / 'manifest.csv').open(newline='', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f)
                if r.get('status') in ('generated', 'reused') and r['label'] in ('0', '1')]
    print(f'{d}\n  checkpoint {ckpt}')
    for split in sorted({r['split'] for r in rows}):
        R = [r for r in rows if r['split'] == split]
        y = np.array([int(r['label']) for r in R])
        mu = np.stack([np.load(d / r['latent_output'])['mu'].astype(np.float32) for r in R])
        vec = mu if mu.ndim == 2 else mu.mean((2, 3))
        logit = (vec @ W.T + b)[:, 0] if has_cls else None
        md = vec @ (vec[y == 1].mean(0) - vec[y == 0].mean(0)) if 0 < y.sum() < len(y) else vec[:, 0]
        norms = (np.sqrt((mu ** 2).sum(1)).reshape(len(R), -1) if mu.ndim == 4
                 else np.sqrt((mu ** 2).sum(1))[:, None])
        k = min(a.topk, norms.shape[1])
        top = np.sort(norms, 1)[:, -k:].mean(1)
        mean = norms.mean(1)
        print(f'  [{split}] n={len(R)} (diseased {int(y.sum())})  '
              f'AUROC logit {auc(y, logit) if has_cls else float("nan"):.3f} | '
              f'mean-diff {auc(y, md):.3f} | mean|z| {auc(y, mean):.3f} | '
              f'top-{k}|z| {auc(y, top):.3f}  || mean|z| healthy {mean[y == 0].mean():.3f} '
              f'diseased {mean[y == 1].mean():.3f}')


if __name__ == '__main__':
    main()
