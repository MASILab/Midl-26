#!/usr/bin/env python3
"""Gate-composited pseudo-healthy output for a try7 / try9 checkpoint.

    base_comp = gate * B + (1 - gate) * x

The model's OWN gate (never the lesion mask) decides where B is used; every
other pixel is the input, the same way an inpainter keeps unmasked pixels. No
retraining. Runs on every diseased patch of --splits and writes an "external"
run that compare_runs.py scores like the LaMa runs:

    compare_runs.py ... --run try7_comp=<out>:pseudo_healthy_output

Usage:
    python composite_inference.py \
        --ckpt /path/best_pig.pt --model_script /path/try7/model.py \
        --data-root /path/hands_fake_disease_nooverlap \
        --out /path/experiments/try7_comp_nooverlap --splits test
"""
import argparse
import csv
import importlib.util
import inspect
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as TF

FIELDS = ['split', 'pair_id', 'patient_id', 'set_id', 'ita', 'erythema_fraction',
          'image', 'mask', 'healthy_reference', 'label', 'pseudo_healthy_output']


def load_vae_inference():
    """Reuse inference/vae_inference.py's checkpoint loader (same repo layout)."""
    path = Path(__file__).resolve().parent.parent / 'inference' / 'vae_inference.py'
    spec = importlib.util.spec_from_file_location('vae_inference', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', type=Path, required=True)
    p.add_argument('--model_script', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--splits', nargs='+', default=['test'])
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()

    vi = load_vae_inference()
    device = torch.device(a.device)
    model, _, _, epoch = vi.load_model(a.model_script, a.ckpt, device)
    size = model.size
    fwd = ({'stochastic': False}
           if 'stochastic' in inspect.signature(model.forward).parameters else {})

    root, out = a.data_root.resolve(), a.out.resolve()
    with (root / 'XXXX-34').open(newline='', encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f)
                if r['split'] in a.splits and r['label'] == '1' and r.get('mask')]
    rows.sort(key=lambda r: (r['split'], r.get('pair_id', ''), r['image']))
    print(f'{len(rows)} diseased patches', flush=True)

    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(dict(
        model='gate-composited base: gate*B + (1-gate)*x (model gate, no mask)',
        size=[size, size], data_root=str(root), source_ckpt=str(a.ckpt.resolve()),
        source_model_script=str(a.model_script.resolve()), epoch=epoch), indent=2))

    records = []
    for i in range(0, len(rows), a.batch_size):
        batch = rows[i:i + a.batch_size]
        xs = []
        for r in batch:
            with Image.open(root / r['image']) as im:
                xs.append(TF.to_tensor(TF.resize(im.convert('RGB'), [size, size])))
        x = torch.stack(xs).to(device)
        with torch.inference_mode():
            o = model(x, **fwd)
            comp = (o['gate'] * o['base'] + (1 - o['gate']) * x).clamp(0, 1)
        for r, img in zip(batch, comp):
            pid = vi.patch_id(r)
            rel = f'pseudo_healthy/{r["split"]}/{pid}.png'
            vi.atomic_png(vi.to_pil(img), out / rel)
            records.append({**{k: r.get(k, '') for k in FIELDS},
                            'pair_id': pid, 'pseudo_healthy_output': rel})
        print(f'{min(i + a.batch_size, len(rows))}/{len(rows)}', flush=True)

    with (out / 'manifest.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
        w.writeheader()
        w.writerows(records)
    print(f'Done: {len(records)} composited outputs in {out}')


if __name__ == '__main__':
    main()
