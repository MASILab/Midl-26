#!/usr/bin/env python3
"""End-to-end pseudo-healthy generation:  MFSNet -> mask -> FFC inpainter.

Runs the two trained models over the chosen splits and stores results in the
same layout as inference/vae_inference.py / inpaint/lama_inpaint_inference.py,
so the pseudo-healthy images are directly comparable to your model's `base`:

  pred_mask/<split>/<pair_id>.png       MFSNet predicted lesion mask
  pseudo_healthy/<split>/<pair_id>.png  inpainted pseudo-healthy image
plus manifest.csv, config.json, gallery.png, summary.json.

Pipeline (paper Eq. 7-8):  m = MFSNet(x);  x_normal = G(x*(1-m), m).
healthy_reference is EVALUATION-ONLY (metrics vs the pseudo-healthy output); it
is never given to either model.
"""
import argparse
import csv
import json
import os
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision.transforms import functional as TF

from mfsnet_model import MFSNet
from ffc_inpainter import FFCResNetGenerator

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

FIELDS = ['split', 'pair_id', 'patient_id', 'set_id', 'label', 'ita',
          'erythema_fraction', 'coverage_bucket', 'image', 'mask',
          'healthy_reference', 'pred_mask_output', 'pseudo_healthy_output',
          'pred_lesion_fraction', 'pseudo_mae', 'pseudo_psnr', 'status', 'error']


def to_pil(t):
    return Image.fromarray((t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
                            * 255 + 0.5).astype(np.uint8), 'RGB')


def image_at(path, size):
    with Image.open(path) as im:
        return im.convert('RGB').resize(size, Image.Resampling.BICUBIC)


def valid_png(path, size):
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        with Image.open(path) as im:
            if im.size != size:
                return False
            im.load()
        return True
    except (OSError, ValueError):
        return False


def atomic_png(im, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.partial.png')
    im.save(tmp, format='PNG')
    os.replace(tmp, path)


def write_csv(path, records):
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
        w.writeheader()
        w.writerows(records.values())
    os.replace(tmp, path)


def gallery(rows, out, size):
    if not rows:
        return
    names = ['Input', 'Pred mask', 'Healthy target', 'Pseudo-healthy']
    w, h = size[0], size[1] + 32
    canvas = Image.new('RGB', (len(names) * w, len(rows) * h), 'white')
    d = ImageDraw.Draw(canvas)
    for i, pics in enumerate(rows):
        for j, (name, pic) in enumerate(zip(names, pics)):
            d.text((j * w + 5, i * h + 8), name, fill='black')
            canvas.paste(pic.convert('RGB').resize(size), (j * w, i * h + 32))
    canvas.save(out)


@torch.inference_mode()
def predict_mask(mfsnet, x, thresh, dilate):
    """x in [0,1] (B,3,H,W) -> binary lesion mask (B,1,H,W)."""
    xn = (x - IMAGENET_MEAN.to(x)) / IMAGENET_STD.to(x)
    logit = mfsnet(xn)[-1]                       # finest lateral map
    m = (torch.sigmoid(logit) > thresh).float()
    if dilate > 0:
        k = 2 * dilate + 1
        m = (F.max_pool2d(m, k, stride=1, padding=dilate) > 0.5).float()
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mfsnet_ckpt', type=Path, required=True)
    p.add_argument('--inpainter_ckpt', type=Path, required=True)
    p.add_argument('--data-root', type=Path,
                   default=Path('/workspace/dataset/hands_fake_disease'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--splits', nargs='+',
                   choices=('train', 'val', 'test'), default=['test'])
    p.add_argument('--labels', nargs='+', default=['1'],
                   help="patch labels to run (default: 1 = diseased)")
    p.add_argument('--size', type=int, default=256)
    p.add_argument('--mask-thresh', type=float, default=0.5)
    p.add_argument('--mask-dilate', type=int, default=0, help='dilation px')
    p.add_argument('--limit', type=int, default=0, help='per split; 0=all')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    p.add_argument('--gallery-count', type=int, default=12)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    if a.device == 'auto':
        a.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(a.device)
    root, out = a.data_root.resolve(), a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    SIZE = (a.size, a.size)

    # ---- models ----
    mfsnet = MFSNet(pretrained=False).to(device).eval()
    mfsnet.load_state_dict(torch.load(a.mfsnet_ckpt, map_location='cpu'))
    ick = torch.load(a.inpainter_ckpt, map_location='cpu')
    iargs = ick.get('args', {})
    gen = FFCResNetGenerator(
        in_nc=4, out_nc=3, ngf=iargs.get('ngf', 64),
        n_downsampling=iargs.get('n_downsampling', 3),
        n_blocks=iargs.get('n_blocks', 6)).to(device).eval()
    gen.load_state_dict(ick['gen'])

    # ---- rows ----
    with (root / 'XXXX-34').open(newline='', encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f)
                if r['split'] in a.splits and r['label'] in set(a.labels)]
    rows.sort(key=lambda r: (r['split'], r.get('pair_id', ''), r['image']))
    if a.limit:
        rows = [r for s in a.splits
                for r in [x for x in rows if x['split'] == s][:a.limit]]

    config = dict(mfsnet_ckpt=str(a.mfsnet_ckpt.resolve()),
                  inpainter_ckpt=str(a.inpainter_ckpt.resolve()),
                  data_root=str(root), size=SIZE, splits=a.splits,
                  labels=a.labels, mask_thresh=a.mask_thresh,
                  mask_dilate=a.mask_dilate,
                  pipeline='m = MFSNet(x); x_normal = G(x*(1-m), m)',
                  note='healthy_reference is evaluation-only; never a model input.')
    (out / 'config.json').write_text(json.dumps(config, indent=2))

    manifest = out / 'manifest.csv'
    records = {}
    if a.resume and manifest.exists():
        with manifest.open(newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                records[(r['split'], r['image'])] = r

    def paths(r):
        return (out / 'pred_mask' / r['split'] / f"{r['pair_id']}.png",
                out / 'pseudo_healthy' / r['split'] / f"{r['pair_id']}.png")

    def done(r):
        rec = records.get((r['split'], r['image']))
        mp, pp = paths(r)
        return (rec and rec['status'] in ('generated', 'reused')
                and valid_png(mp, SIZE) and valid_png(pp, SIZE))

    todo = [r for r in rows if not (a.resume and done(r))]
    for r in rows:
        if a.resume and done(r):
            records[(r['split'], r['image'])]['status'] = 'reused'
    print(f'{len(rows)} patches selected, {len(todo)} to run', flush=True)

    errors = 0
    for s in range(0, len(todo), a.batch_size):
        batch = todo[s:s + a.batch_size]
        try:
            x = torch.stack([
                TF.to_tensor(image_at(root / r['image'], SIZE)) for r in batch
            ]).to(device)
            mask = predict_mask(mfsnet, x, a.mask_thresh, a.mask_dilate)
            with torch.inference_mode():
                pred = gen(torch.cat([x * (1 - mask), mask], dim=1))
            pseudo = x * (1 - mask) + pred * mask
        except Exception:
            traceback.print_exc()
            pseudo = None
        for b, r in enumerate(batch):
            mp, pp = paths(r)
            cov = float(r.get('erythema_fraction') or 0)
            bucket = ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%'][
                sum(cov >= e for e in (0.2, 0.4, 0.6, 0.8))]
            rec = dict(split=r['split'], pair_id=r['pair_id'],
                       patient_id=r['patient_id'], set_id=r['set_id'],
                       label=r['label'], ita=r.get('ita', ''),
                       erythema_fraction=cov, coverage_bucket=bucket,
                       image=r['image'], mask=r.get('mask', ''),
                       healthy_reference=r.get('healthy_reference', ''),
                       pred_mask_output=mp.relative_to(out).as_posix(),
                       pseudo_healthy_output=pp.relative_to(out).as_posix(),
                       pred_lesion_fraction='', pseudo_mae='', pseudo_psnr='',
                       status='', error='')
            try:
                if pseudo is None:
                    raise RuntimeError('batch forward failed')
                atomic_png(to_pil(mask[b].repeat(3, 1, 1)), mp)
                atomic_png(to_pil(pseudo[b]), pp)
                rec['pred_lesion_fraction'] = float(mask[b].mean())
                ref = root / r.get('healthy_reference', '')
                if r.get('healthy_reference') and ref.is_file():
                    tgt = TF.to_tensor(image_at(ref, SIZE)).to(device)
                    err = (pseudo[b] - tgt).abs().mean()
                    mse = (pseudo[b] - tgt).square().mean().clamp_min(1e-10)
                    rec['pseudo_mae'] = float(err)
                    rec['pseudo_psnr'] = float(-10 * torch.log10(mse))
                rec['status'] = 'generated'
            except Exception as exc:
                rec['status'], rec['error'] = 'error', repr(exc)
                errors += 1
            records[(r['split'], r['image'])] = rec
        write_csv(manifest, records)
        print(f'{min(s + a.batch_size, len(todo))}/{len(todo)}', flush=True)
    write_csv(manifest, records)

    # ---- gallery (diseased first, like the LaMa/VAE scripts) ----
    ok = [r for r in rows if records.get((r['split'], r['image']), {})
          .get('status') in ('generated', 'reused')]
    ok.sort(key=lambda r: r['label'] != '1')
    previews = []
    for r in ok[:a.gallery_count]:
        mp, pp = paths(r)
        ref = root / r.get('healthy_reference', '')
        tgt = (image_at(ref, SIZE) if r.get('healthy_reference') and ref.is_file()
               else Image.new('RGB', SIZE, 'white'))
        previews.append((image_at(root / r['image'], SIZE),
                         image_at(mp, SIZE), tgt, image_at(pp, SIZE)))
    gallery(previews, out / 'gallery.png', SIZE)

    psnrs = [float(r['pseudo_psnr']) for r in records.values()
             if r.get('pseudo_psnr') not in ('', None)]
    summary = dict(total=len(rows),
                   status_counts=dict(Counter(r['status'] for r in records.values())),
                   mean_pseudo_psnr=float(np.mean(psnrs)) if psnrs else None,
                   note='pseudo_psnr/mae are vs healthy_reference (eval-only).')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    if errors:
        raise SystemExit(f'{errors} patch(es) failed; see manifest.csv')


if __name__ == '__main__':
    main()
