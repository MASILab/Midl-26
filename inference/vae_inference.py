#!/usr/bin/env python3
"""Run a trained try-model checkpoint (model.pt / best_*.pt) on every labeled
patch of the chosen splits and store the results in the same layout as
inpaint/lama_inpaint_inference.py.

Unlike LaMa there is no reference-guided arm: the model is a plain
encoder/decoder. For every patch (healthy AND diseased, since the swap and
latent scripts need both) we save:
  recon/<split>/<patch_id>.png    full reconstruction X_hat = B + r
  base/<split>/<patch_id>.png     pseudo-healthy baseline B(T, P)   (LaMa "zero_output" analogue)
  latents/<split>/<patch_id>.npz  skin (T map), pig (P), mu (Z_d map)
plus manifest.csv, config.json, gallery.png, summary.json.

<patch_id> is the dataset's pair_id when it has one (paired fake-disease data);
otherwise (e.g. GVHD XXXX-34) it is derived from the image path, see
patch_id(). The manifest's pair_id column always holds that id, so downstream
scripts work on both kinds of dataset.

The model runs in eval mode exactly like train.py's evaluate(): deterministic
decolourization, no lesion dropout, masks are not given to the model, and
stochastic=False (z = mu) for models whose forward() takes that flag.
"""
import argparse
import csv
import importlib.util
import inspect
import json
import os
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

FIELDS = ['split', 'pair_id', 'patient_id', 'set_id', 'label', 'ita', 'erythema_fraction',
          'coverage_bucket', 'image', 'mask', 'healthy_reference',
          'recon_output', 'base_output', 'latent_output',
          'recon_mae', 'recon_psnr', 'status', 'error']

def checkpoint_args(ckpt):
    """The training args a checkpoint recorded (train.py saves vars(args))."""
    cfg = ckpt.get('args', {}) if isinstance(ckpt, dict) else {}
    return dict(cfg) if isinstance(cfg, dict) else dict(vars(cfg))


def model_kwargs(model_cls, cfg):
    """Every recorded training arg that model_cls's constructor takes, by name.

    train.py passes its argparse values to Model under the same names, so this
    follows whatever the model.py in use accepts (try8's tex_context, ...)
    instead of a fixed key list that silently drops new architecture args and
    builds the default architecture."""
    params = inspect.signature(model_cls.__init__).parameters
    return {n: cfg[n] for n, prm in params.items()
            if n != 'self' and n in cfg
            and prm.kind in (prm.POSITIONAL_OR_KEYWORD, prm.KEYWORD_ONLY)}


def model_defaults(model_cls):
    params = inspect.signature(model_cls.__init__).parameters
    return {n: prm.default for n, prm in params.items()
            if n != 'self' and prm.default is not prm.empty}


def state_dict_of(ckpt):
    """Weights from {'model': ...}, {'state_dict': ...} or a bare state dict,
    with DataParallel / torch.compile prefixes stripped."""
    sd = ckpt
    if isinstance(ckpt, dict):
        sd = ckpt.get('model', ckpt.get('state_dict', ckpt))
    for prefix in ('module.', '_orig_mod.'):
        if sd and all(k.startswith(prefix) for k in sd):
            sd = {k[len(prefix):]: v for k, v in sd.items()}
    return sd


def _fit(script, ckpt, cfg):
    """Model from `script` with the checkpoint's weights, or None if they don't fit."""
    spec = importlib.util.spec_from_file_location('try_model', str(Path(script).resolve()))
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        kwargs = model_kwargs(module.Model, cfg)
        model = module.Model(**kwargs)
        model.load_state_dict(state_dict_of(ckpt), strict=True)
    except Exception:
        return None, None
    return model, kwargs


def load_model(script, ckpt_path, device):
    """Build Model with the args stored in the checkpoint.

    Tries `script` first. If the weights don't fit it, tries every <repo>/*/model.py
    (try7, try9, minimal_from_original, ...) and uses the first one whose Model
    takes the weights exactly (strict=True), so the caller doesn't have to know
    which architecture a checkpoint came from. The script actually used is
    stored on the model as `model.source_script` (vae_inference writes it to
    config.json, which every downstream script reads).
    Returns (model, all checkpoint args, constructor kwargs used, epoch)."""
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = checkpoint_args(ckpt)
    script = Path(script).resolve()
    repo = Path(__file__).resolve().parent.parent
    candidates = [script] + [p for p in sorted(repo.glob('*/model.py')) if p.resolve() != script]
    for cand in candidates:
        if not cand.is_file():
            continue
        model, kwargs = _fit(cand, ckpt, cfg)
        if model is not None:
            if cand != script:
                print(f'[load_model] {ckpt_path} does not fit {script}; using {cand}', flush=True)
            model.source_script = str(cand.resolve())
            model.to(device).eval()
            return model, cfg, kwargs, (ckpt.get('epoch') if isinstance(ckpt, dict) else None)
    raise RuntimeError(
        f'{ckpt_path}: the weights fit none of {[str(c) for c in candidates]}. The model.py '
        'it was trained with is not in this repo; recover it (e.g. git show '
        '<commit>:tryN/model.py) and pass it as --model_script.')


def same_model_args(old, new, model_cls):
    """Would the two recorded arg sets build the same model? Unpassed args take
    the constructor default, so an older config.json that left out an arg still
    matches when the arg sits at its default."""
    defaults = model_defaults(model_cls)
    names = set(defaults) | set(model_kwargs(model_cls, {**old, **new}))
    eff = lambda d: json.dumps({k: d.get(k, defaults.get(k)) for k in sorted(names)},
                               default=str)
    return eff(old) == eff(new)


class Patches(Dataset):
    def __init__(self, rows, root, size):
        self.rows, self.root, self.size = rows, root, size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        with Image.open(self.root / self.rows[i]['image']) as im:
            x = TF.to_tensor(TF.resize(im.convert('RGB'), [self.size, self.size]))
        return x, i


def patch_id(r):
    """Output file name for one patch: the dataset's pair_id if it has one
    (paired fake-disease data), else the image path made filesystem-safe
    (e.g. GVHD: 'NIH-000007_upper_trunk/NIH-000007_upper_00000.png'
    -> 'NIH-000007_upper_trunk__NIH-000007_upper_00000'). Unique and stable either way."""
    return r.get('pair_id') or Path(r['image']).with_suffix('').as_posix().replace('/', '__')


def to_pil(t):
    return Image.fromarray((t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255
                            + 0.5).astype(np.uint8), 'RGB')


def image_at(path, size):
    with Image.open(path) as im:
        return im.convert('RGB').resize(size, Image.Resampling.BICUBIC)


def valid_png(path, expected_size):
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        with Image.open(path) as im:
            if im.size != expected_size:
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


def atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.partial.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def write_csv(path, records):
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records.values())
    os.replace(tmp, path)


def gallery(rows, out, size):
    if not rows:
        return
    names = ['Input', 'Mask', 'Healthy target', 'Reconstruction', 'Baseline (B)']
    w, h = size[0], size[1] + 32
    canvas = Image.new('RGB', (len(names) * w, len(rows) * h), 'white')
    d = ImageDraw.Draw(canvas)
    for i, pictures in enumerate(rows):
        for j, (name, pic) in enumerate(zip(names, pictures)):
            d.text((j * w + 5, i * h + 8), name, fill='black')
            canvas.paste(pic.convert('RGB').resize(size), (j * w, i * h + 32))
    canvas.save(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt', type=Path, required=True, help='model .pt (e.g. best_auroc.pt)')
    p.add_argument('--model_script', type=Path, default=Path('/workspace/code/try7/model.py'),
                   help='model.py of the try folder the checkpoint was trained with')
    p.add_argument('--data-root', type=Path, default=Path('/workspace/dataset/hands_fake_disease'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--splits', nargs='+', choices=('train', 'val', 'test'), default=['train', 'val'])
    p.add_argument('--limit', type=int, default=0, help='Per split; 0=all')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--gallery-count', type=int, default=12)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    if a.batch_size < 1 or a.limit < 0:
        p.error('Invalid batch size or limit')
    if a.device == 'auto':
        a.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(a.device)
    root, out = a.data_root.resolve(), a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    print(f'Loading {a.ckpt} on {device}...', flush=True)
    model, _, model_args, epoch = load_model(a.model_script, a.ckpt, device)
    SIZE = (model.size, model.size)
    # VAE-style models (minimal_from_original) sample z in forward() unless told
    # not to, even in eval mode; their own evaluate() passes stochastic=False.
    fwd_kwargs = ({'stochastic': False}
                  if 'stochastic' in inspect.signature(model.forward).parameters else {})

    with (root / 'XXXX-34').open(newline='', encoding='utf-8-sig') as f:
        metadata = [r for r in csv.DictReader(f) if r['label'] in ('0', '1')]
    selected = [r for r in metadata if r['split'] in a.splits]
    selected.sort(key=lambda r: (r['split'], r.get('pair_id', ''), r['image']))
    if a.limit:
        selected = [r for split in a.splits for r in [x for x in selected if x['split'] == split][:a.limit]]

    config = dict(
        ckpt=str(a.ckpt.resolve()), model_script=model.source_script,
        epoch=epoch, data_root=str(root), size=SIZE, seed=a.seed,
        model_args=model_args,
        outputs='recon = full reconstruction; base = pseudo-healthy baseline B(T,P) '
                '(no disease residual); latents npz = skin/pig/mu from model.encode '
                'in eval mode. No reference-guided arm.',
        note='healthy_reference is evaluation-only and never given to the model.',
    )
    cfg = out / 'config.json'
    if cfg.exists():
        old = json.loads(cfg.read_text())
        new = json.loads(json.dumps(config))
        old_args, new_args = old.pop('model_args', {}), new.pop('model_args', {})
        if old != new or not same_model_args(old_args, new_args, type(model)):
            raise RuntimeError('Output configuration differs; use a new --out directory')
    else:
        cfg.write_text(json.dumps(config, indent=2))

    manifest = out / 'manifest.csv'
    records = {}
    if a.resume and manifest.exists():
        with manifest.open(newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                records[(r['split'], r['image'])] = r

    def paths(r):
        pid = patch_id(r)
        return (out / 'recon' / r['split'] / f'{pid}.png',
                out / 'base' / r['split'] / f'{pid}.png',
                out / 'latents' / r['split'] / f'{pid}.npz')

    def done(r):
        rec = records.get((r['split'], r['image']))
        rp, bp, lp = paths(r)
        return (rec is not None and rec['status'] in ('generated', 'reused')
                and valid_png(rp, SIZE) and valid_png(bp, SIZE) and lp.is_file())

    todo = [r for r in selected if not (a.resume and done(r))]
    for r in selected:
        if a.resume and done(r):
            records[(r['split'], r['image'])]['status'] = 'reused'
    print(f'{len(selected)} patches selected, {len(todo)} to run', flush=True)

    loader = DataLoader(Patches(todo, root, model.size), batch_size=a.batch_size,
                        shuffle=False, num_workers=a.workers)
    errors, n_done = 0, 0
    for x, idx in loader:
        batch = [todo[i] for i in idx.tolist()]
        try:
            with torch.inference_mode():
                o = model(x.to(device), **fwd_kwargs)
            mse = (o['recon'] - x.to(device)).square().flatten(1).mean(1)
            mae = (o['recon'] - x.to(device)).abs().flatten(1).mean(1).cpu().numpy()
            psnr = (-10 * torch.log10(mse.clamp_min(1e-10))).cpu().numpy()
            skin, pig, mu = (o[k].float().cpu().numpy() for k in ('skin', 'pig', 'mu'))
        except Exception as exc:
            traceback.print_exc()
            o = None
        for b, r in enumerate(batch):
            rp, bp, lp = paths(r)
            cov = float(r.get('erythema_fraction') or 0)
            bucket = ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%'][sum(cov >= e for e in (0.2, 0.4, 0.6, 0.8))]
            rec = dict(split=r['split'], pair_id=patch_id(r), patient_id=r['patient_id'],
                       set_id=r['set_id'], label=r['label'], ita=r.get('ita', ''),
                       erythema_fraction=cov, coverage_bucket=bucket,
                       image=r['image'], mask=r.get('mask', ''),
                       healthy_reference=r.get('healthy_reference', ''),
                       recon_output=rp.relative_to(out).as_posix(),
                       base_output=bp.relative_to(out).as_posix(),
                       latent_output=lp.relative_to(out).as_posix(),
                       recon_mae='', recon_psnr='', status='', error='')
            try:
                if o is None:
                    raise RuntimeError('batch forward pass failed')
                atomic_png(to_pil(o['recon'][b]), rp)
                atomic_png(to_pil(o['base'][b]), bp)
                atomic_npz(lp, skin=skin[b], pig=pig[b], mu=mu[b])
                rec.update(recon_mae=float(mae[b]), recon_psnr=float(psnr[b]), status='generated')
            except Exception as exc:
                rec['status'], rec['error'] = 'error', repr(exc)
                errors += 1
            records[(r['split'], r['image'])] = rec
        n_done += len(batch)
        write_csv(manifest, records)
        print(f'{n_done}/{len(todo)}: {batch[-1]["split"]} {patch_id(batch[-1])}', flush=True)
    write_csv(manifest, records)

    # Gallery: first diseased patches (like LaMa's), falling back to any patch.
    previews = []
    ok = [r for r in selected if records.get((r['split'], r['image']), {}).get('status') in ('generated', 'reused')]
    ok.sort(key=lambda r: r['label'] != '1')
    for r in ok[:a.gallery_count]:
        rp, bp, _ = paths(r)
        mask = (image_at(root / r['mask'], SIZE) if r.get('mask') and (root / r['mask']).is_file()
                else Image.new('RGB', SIZE, 'black'))
        ref = root / r.get('healthy_reference', '')
        target = image_at(ref, SIZE) if r.get('healthy_reference') and ref.is_file() else Image.new('RGB', SIZE, 'white')
        previews.append((image_at(root / r['image'], SIZE), mask, target,
                         image_at(rp, SIZE), image_at(bp, SIZE)))
    gallery(previews, out / 'gallery.png', SIZE)

    vals = [float(r['recon_psnr']) for r in records.values() if r.get('recon_psnr') not in ('', None)]
    summary = dict(total_selected=len(selected),
                   status_counts=dict(Counter(r['status'] for r in records.values())),
                   mean_recon_psnr=float(np.mean(vals)) if vals else None)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    if errors:
        raise SystemExit(f'{errors} image(s) failed; inspect manifest.csv')


if __name__ == '__main__':
    main()
