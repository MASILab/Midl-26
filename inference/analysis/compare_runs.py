#!/usr/bin/env python3
"""Compare trained runs from SAVED INFERENCE OUTPUTS -- no re-inference.

Each --run points at an output directory of inference/vae_inference.py. Rows,
labels, masks and references come from that directory's manifest.csv; the
reconstruction and pseudo-healthy baseline come from its recon/ and base/ PNGs;
the disentangled codes come from its latents/*.npz. The only model use is a
DECODE-ONLY pass for the pigmentation-swap metrics, exactly as
inference/swaps/inference_swap.py does: the checkpoint and model script are read
from the run's config.json and the saved latents are decoded with a donor's
pigmentation code. Nothing is re-encoded.

The paired ground truth: for every diseased patch the dataset stores a
pixel-aligned clean counterpart (metadata `healthy_reference`), identical outside
the lesion mask. Lesion-removal quality is therefore measured as
    base (pseudo-healthy output)  vs  healthy_reference (clean ground truth)
both inside the lesion mask and over the whole image. The whole-image variant of
the same pair also captures leakage, since the two images agree exactly outside
the mask in the ground truth.

Metrics are reported for pooled VAL+TEST and, with a `val__` / `test__` prefix,
per split. Probes are fitted on the evaluated rows themselves with grouped
cross-validation (grouped by patient_id, so no patient appears in both the fit
and scored folds); the reported AUC is out-of-fold. The train split is not used.
This pooled analysis is a retrospective model-selection diagnostic, not an
untouched test estimate.

Caveat: all pixel metrics are computed on 8-bit PNGs, not on the float tensors
produced in-graph, so they differ from in-graph values on the order of 1/255.

--resume caches one row per run under <out>/_cache and reuses it per STAGE: a
cached run that is missing a metric -- one added to this script after the run
was cached -- has only the stage computing that metric rerun, and the result is
merged into the cached row. Stage granularity is as fine as the work divides:
every pixel/latent metric comes out of one pass over the rows, so a new pixel
metric costs that pass again but reuses the swaps, and a new swap metric reuses
the pass. See STAGE_KEYS: a new metric must be listed there to be noticed.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import inspect
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

import metric_kernels as mk

SPLITS = ('val', 'test')
# Fallback data root for external runs whose config.json has none (e.g. LaMa).
DEFAULT_DATA_ROOT = '/workspace/dataset/hands_fake_disease'
# Paired removal metrics (column, per-image array in `acc`). Besides the mean,
# each gets a '<column>_std': the sample standard deviation over the images.
REMOVAL_METRICS = (
    ('lpips_inside_lesion', 'lpips_inside'), ('l1_inside_lesion', 'l1_inside'),
    ('gram_inside_lesion', 'gram_inside'), ('gmsd_inside_lesion', 'gmsd_inside'),
    ('lpips_image', 'lpips_image'), ('l1_image', 'l1_image'),
    ('gram_image', 'gram_image'), ('gmsd_image', 'gmsd_image'),
    ('mhd_inside_lesion', 'mhd_inside'), ('mhd_outside_lesion', 'mhd_outside'),
)
REMOVAL_STD_KEYS = tuple(f'{column}_std' for column, _ in REMOVAL_METRICS)


def save_per_image(path, rows, acc):
    """One line per image with a paired reference: ids + every removal metric,
    for paired significance tests across runs (make_latex_table.py --std)."""
    keep = [i for i in range(len(rows)) if np.isfinite(acc['l1_inside'][i])]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['pair_id', 'patient_id', 'split'] + [c for c, _ in REMOVAL_METRICS])
        for i in keep:
            r = rows[i]
            w.writerow([r.get('pair_id', ''), r.get('patient_id', ''), r.get('split', '')]
                       + [f'{float(acc[k][i]):.8g}' for _, k in REMOVAL_METRICS])
    os.replace(tmp, path)


def removal_stds(acc, subset):
    """'<column>_std' for every paired removal metric over `subset` (sample
    std, ddof=1, ignoring images without a reference; nan below 2 images)."""
    out = {}
    for column, key in REMOVAL_METRICS:
        v = acc[key][subset]
        v = v[np.isfinite(v)]
        out[f'{column}_std'] = float(np.std(v, ddof=1)) if v.size > 1 else float('nan')
    return out


# ============================================================================
# Run loading
# ============================================================================

def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(Path(path).resolve()))
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load module: {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Older inference dirs record pre-move paths (/workspace..., /workspace-2...)
# in config.json; those trees now live under /XXXX-31/XXXX-11/XXXX-1. A recorded
# path that does not exist is rewritten by the first OLD -> NEW prefix here
# whose result does exist. --path_map OLD=NEW entries are tried first.
PATH_MAP = [('/workspace-global', '/XXXX-31/XXXX-11/XXXX-1/workspace-global'),
            ('/workspace-2', '/XXXX-31/XXXX-11/XXXX-1/workspace-2'),
            ('/workspace', '/XXXX-31/XXXX-11/XXXX-1/workspace')]


def relocate(path):
    """`path` if it exists, else the first existing PATH_MAP rewrite of it."""
    if not path or Path(path).exists():
        return path
    p = str(path)
    for old, new in PATH_MAP:
        old = old.rstrip('/')
        if p == old or p.startswith(old + '/'):
            cand = new.rstrip('/') + p[len(old):]
            if Path(cand).exists():
                return cand
    return path


def relocate_config(config):
    """config.json with its file paths (ckpt, model_script, data_root) relocated."""
    for k in ('ckpt', 'model_script', 'data_root'):
        if config.get(k):
            config[k] = relocate(config[k])
    return config


def add_path_maps(entries):
    for e in reversed(entries or []):
        if '=' not in e:
            raise SystemExit(f'--path_map must be OLD=NEW, got {e!r}')
        PATH_MAP.insert(0, tuple(e.split('=', 1)))


def checkpoint_args(ckpt):
    """The training args a checkpoint recorded (train.py saves vars(args))."""
    cfg = ckpt.get('args', {}) if isinstance(ckpt, dict) else {}
    return dict(cfg) if isinstance(cfg, dict) else dict(vars(cfg))


def model_kwargs(model_cls, cfg):
    """Every recorded training arg that model_cls's constructor takes, by name.
    train.py passes its argparse values to Model under the same names, so this
    follows whatever the model.py in use accepts (try8's tex_context, ...)
    instead of a fixed key list."""
    params = inspect.signature(model_cls.__init__).parameters
    return {n: cfg[n] for n, prm in params.items()
            if n != 'self' and n in cfg
            and prm.kind in (prm.POSITIONAL_OR_KEYWORD, prm.KEYWORD_ONLY)}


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


def build_model(module, ckpt, ckpt_path, script):
    """module.Model built from the checkpoint's own args, weights loaded strictly."""
    cfg = checkpoint_args(ckpt)
    kwargs = model_kwargs(module.Model, cfg)
    model = module.Model(**kwargs)
    try:
        model.load_state_dict(state_dict_of(ckpt), strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f'{ckpt_path}: weights do not fit Model(**{kwargs}) from {script}. Those are '
            'all the args the checkpoint recorded that this Model accepts, so this model.py '
            'most likely differs from the one the run was trained with; re-run '
            'vae_inference.py with --model_script pointing at that version.') from exc
    return model, cfg


def read_run(inference_dir, splits, limit=0):
    """Manifest rows and config.json of one inference output directory."""
    inference_dir = Path(inference_dir)
    config = relocate_config(json.loads((inference_dir / 'config.json').read_text()))
    with (inference_dir / 'manifest.csv').open(newline='', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f)
                if r['split'] in splits and r['label'] in ('0', '1')
                and r['status'] in ('generated', 'reused')]
    if not rows:
        raise RuntimeError(f'{inference_dir}: no usable rows for splits {splits}. '
                           'Re-run vae_inference.py with those splits.')
    missing = [s for s in splits if not any(r['split'] == s for r in rows)]
    if missing:
        print(f'  [warn] {inference_dir.name}: no rows for split(s) {missing}', flush=True)
    if limit:
        # Keep both classes represented when truncating, so a smoke test still
        # exercises the diseased-only metrics and the probes.
        kept = []
        for split in splits:
            for label in ('1', '0'):
                part = [r for r in rows if r['split'] == split and r['label'] == label]
                kept.extend(part[:max(1, limit // 2)])
        rows = kept
    return rows, config


def load_decoder(config, device):
    """Load the run's checkpoint for decode-only use. Returns (model, cfg)."""
    script, ckpt_path = relocate(config['model_script']), relocate(config['ckpt'])
    module = load_module(script, 'compare_model')
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model, cfg = build_model(module, ckpt, ckpt_path, script)
    model.to(device).eval()
    return model, cfg


def decode(model, skin, pig, mu):
    """Full reconstruction only, across the try5/try6/try7 model.py signatures."""
    out = _decode_raw(model, skin, pig, mu)
    return out[0] if isinstance(out, (tuple, list)) else out


def decode_parts(model, skin, pig, mu):
    """(recon, base) from a decode, as inference_swap.py uses return_parts=True.

    `base` is the pseudo-healthy output: the skin features decoded without the
    disease residual. Raises if the model cannot return it, since the residual
    metrics are meaningless without it.
    """
    out = _decode_raw(model, skin, pig, mu)
    if not isinstance(out, (tuple, list)) or len(out) < 2:
        raise RuntimeError('model.decode did not return a (recon, base) pair; '
                           'run with --no_swap to fall back to the saved PNGs.')
    return out[0], out[1]


def _decode_raw(model, skin, pig, mu):
    try:
        return model.decode(skin, pig, mu, return_parts=True)
    except TypeError:
        return model.decode(skin, pig, mu)


# ============================================================================
# Dataset over saved outputs
# ============================================================================

class SavedOutputs(Dataset):
    """Yields input / base / recon / reference / mask / latents for one manifest row.

    `mask` is all-zero and `has_mask` false when the row has no annotation; the
    same holds for `reference` / `has_ref`. Healthy rows have neither, which is
    why the removal metrics are diseased-only by construction.

    base/recon are the saved 8-bit PNGs; the saved latents are returned alongside
    so that the caller can re-derive them in float with a decode-only pass (see
    `pixel_pass`), which matters for the residual metrics.
    """

    def __init__(self, rows, inference_dir, data_root, size):
        self.rows = rows
        self.inference_dir = Path(inference_dir)
        self.data_root = Path(data_root)
        self.size = int(size)

    def __len__(self):
        return len(self.rows)

    def _rgb(self, path):
        with Image.open(path) as im:
            return TF.to_tensor(TF.resize(im.convert('RGB'), [self.size, self.size]))

    def __getitem__(self, i):
        r = self.rows[i]
        x = self._rgb(self.data_root / r['image'])
        base = self._rgb(self.inference_dir / r['base_output'])
        recon = self._rgb(self.inference_dir / r['recon_output'])
        ref_name = (r.get('healthy_reference') or '').strip()
        ref_path = self.data_root / ref_name if ref_name else None
        has_ref = bool(ref_name) and ref_path.is_file()
        ref = self._rgb(ref_path) if has_ref else torch.zeros_like(x)
        mask_name = (r.get('mask') or '').strip()
        mask_path = self.data_root / mask_name if mask_name else None
        has_mask = bool(mask_name) and mask_path.is_file()
        if has_mask:
            with Image.open(mask_path) as im:
                arr = np.asarray(im.convert('L').resize((self.size, self.size),
                                                        Image.Resampling.NEAREST))
            mask = torch.from_numpy((arr > 0).astype(np.float32)).unsqueeze(0)
        else:
            mask = torch.zeros(1, self.size, self.size)
        with np.load(self.inference_dir / r['latent_output']) as npz:
            latents = {k: torch.from_numpy(np.asarray(npz[k], dtype=np.float32))
                       for k in ('skin', 'pig', 'mu')}
        return {'i': i, 'x': x, 'base': base, 'recon': recon, 'ref': ref, 'mask': mask,
                'has_ref': torch.tensor(has_ref), 'has_mask': torch.tensor(has_mask),
                **{f'lat_{k}': v for k, v in latents.items()}}


# ============================================================================
# Pixel-metric pass (one pass over every selected row)
# ============================================================================

def pixel_pass(rows, inference_dir, data_root, size, device, args, vgg, lpips, inception,
               model=None):
    """Per-row pixel metrics plus Inception features for the FID populations.

    When `model` is given, base and recon are re-derived in FLOAT by decoding the
    saved latents (decode-only, nothing re-encoded) instead of being read back
    from the 8-bit PNGs. This matters: on healthy patches |recon - base| is around
    7e-5, far below the 1/255 PNG quantisation step, so residual usage, residual
    dependence and the selectivity ratio are pure rounding noise if they are read
    from PNGs. `decode_vs_png_recon_l1` reports how far the decode drifts from the
    saved PNGs, as an integrity check on the pairing.
    """
    loader = DataLoader(SavedOutputs(rows, inference_dir, data_root, size),
                        batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers)
    n = len(rows)
    acc = {k: np.full(n, np.nan, dtype=np.float64) for k in (
        'l1_inside', 'l1_image', 'lpips_inside', 'lpips_image',
        'gram_inside', 'gram_image', 'gmsd_inside', 'gmsd_image',
        'mhd_inside', 'mhd_outside',
        'dice', 'dice_threshold', 'recon_l1', 'recon_mse', 'base_l1', 'usage', 'red_shift',
        'loc_inside_sum', 'loc_inside_n', 'loc_outside_sum', 'loc_outside_n',
        'decode_vs_png_recon', 'decode_vs_png_base')}
    acc['tone_rgb'] = np.full((n, 3), np.nan, dtype=np.float64)
    fid_feats = {'base': {}, 'ref': {}}
    done = 0
    for batch in loader:
        idx = batch['i'].numpy()
        x = batch['x'].to(device, non_blocking=True)
        base = batch['base'].to(device, non_blocking=True)
        recon = batch['recon'].to(device, non_blocking=True)
        ref = batch['ref'].to(device, non_blocking=True)
        mask = batch['mask'].to(device, non_blocking=True)
        has_ref = batch['has_ref'].to(device)
        has_mask = batch['has_mask'].to(device)

        if model is not None:
            with torch.no_grad():
                parts = decode_parts(model, batch['lat_skin'].to(device),
                                     batch['lat_pig'].to(device), batch['lat_mu'].to(device))
            float_recon, float_base = parts
            acc['decode_vs_png_recon'][idx] = \
                (float_recon.clamp(0, 1) - recon).abs().flatten(1).mean(1).cpu().numpy()
            acc['decode_vs_png_base'][idx] = \
                (float_base.clamp(0, 1) - base).abs().flatten(1).mean(1).cpu().numpy()
            recon, base = float_recon.clamp(0, 1), float_base.clamp(0, 1)

        # --- metrics that need no reference ---------------------------------
        acc['recon_l1'][idx] = (recon - x).abs().flatten(1).mean(1).cpu().numpy()
        acc['recon_mse'][idx] = (recon - x).square().flatten(1).mean(1).cpu().numpy()
        acc['base_l1'][idx] = (base - x).abs().flatten(1).mean(1).cpu().numpy()
        residual = recon - base
        acc['usage'][idx] = residual.abs().flatten(1).mean(1).cpu().numpy()
        acc['red_shift'][idx] = residual[:, 0].mean((1, 2)).cpu().numpy()

        # Residual localisation: |recon - base| inside vs outside the annotation.
        # Sums and counts are kept so that pooling gives a true pixel ratio.
        magnitude = residual.abs().mean(dim=1, keepdim=True)
        valid = has_mask.float().view(-1, 1, 1, 1)
        acc['loc_inside_sum'][idx] = (magnitude * mask * valid).sum((1, 2, 3)).cpu().numpy()
        acc['loc_inside_n'][idx] = (mask * valid).sum((1, 2, 3)).cpu().numpy()
        acc['loc_outside_sum'][idx] = (magnitude * (1 - mask) * valid).sum((1, 2, 3)).cpu().numpy()
        acc['loc_outside_n'][idx] = ((1 - mask) * valid).sum((1, 2, 3)).cpu().numpy()

        # Tone reference pixels: non-lesion skin for diseased rows, all pixels
        # for healthy rows (which carry no mask).
        tone_mask = torch.where(has_mask.view(-1, 1, 1, 1).bool(), 1 - mask,
                                torch.ones_like(mask))
        acc['tone_rgb'][idx] = mk.masked_mean_rgb(x, tone_mask)

        # --- DICE of the Otsu-thresholded |input - base| against the mask ----
        sel = has_mask.cpu().numpy().astype(bool)
        if sel.any():
            diff = mk.l1_maps(x, base)[sel]
            thr, dice = mk.dice_per_image(diff, mask[sel])
            acc['dice_threshold'][idx[sel]] = thr
            acc['dice'][idx[sel]] = dice

        # --- paired removal metrics: base vs healthy_reference --------------
        pair = (has_ref & has_mask).cpu().numpy().astype(bool)
        if pair.any():
            b, g, m = base[pair], ref[pair], mask[pair]
            sub = idx[pair]
            l1 = mk.l1_maps(b, g)
            acc['l1_inside'][sub] = mk.masked_mean(l1, m).cpu().numpy()
            acc['l1_image'][sub] = l1.flatten(1).mean(1).cpu().numpy()
            if lpips is not None:
                d = lpips.maps(b, g)
                acc['lpips_inside'][sub] = mk.masked_mean(d, m).cpu().numpy()
                acc['lpips_image'][sub] = d.flatten(1).mean(1).cpu().numpy()
            acc['gram_inside'][sub] = mk.gram_distance(vgg, b, g, m).cpu().numpy()
            acc['gram_image'][sub] = mk.gram_distance(vgg, b, g, None).cpu().numpy()
            acc['gmsd_inside'][sub] = mk.gmsd(b, g, m).cpu().numpy()
            acc['gmsd_image'][sub] = mk.gmsd(b, g, None).cpu().numpy()
            mhd_in, mhd_out = mk.mhd_per_image(b, g, m)
            acc['mhd_inside'][sub] = mhd_in
            acc['mhd_outside'][sub] = mhd_out
            if inception is not None:
                fb, fg = inception(b), inception(g)
                for k, pos in enumerate(sub):
                    fid_feats['base'][int(pos)] = fb[k]
                    fid_feats['ref'][int(pos)] = fg[k]
        done += len(idx)
        if done % (args.batch_size * 10) < args.batch_size:
            print(f'    pixels {done}/{n}', flush=True)
    return acc, fid_feats


# ============================================================================
# External inpainting runs (LaMa, MFSNet+inpainter, ...)
# ============================================================================
# These runs have no latents, no recon and no decodable checkpoint -- only a
# pseudo-healthy image per row (the inpainter output). For them we compute ONLY
# the metrics that make sense: pseudo-healthy vs healthy_reference (L1/LPIPS/Gram
# inside-lesion and whole-image), DICE of |input - pseudo| against the mask, and
# FID of the pseudo-healthy population vs the real references. Everything latent-
# based (probes, residual selectivity, pigmentation swap) is left NaN, so those
# runs simply do not compete in those categories.

def read_run_external(inference_dir, column, splits, limit=0):
    """Manifest rows + config for an inpainting run; `column` names the manifest
    field holding the pseudo-healthy PNG path (e.g. zero_output, guided_output,
    pseudo_healthy_output)."""
    inference_dir = Path(inference_dir)
    config = relocate_config(json.loads((inference_dir / 'config.json').read_text()))
    with (inference_dir / 'manifest.csv').open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if column not in (reader.fieldnames or []):
            raise RuntimeError(f'{inference_dir}: column {column!r} not in manifest '
                               f'(have: {reader.fieldnames}).')
        rows = []
        for r in reader:
            if r['split'] not in splits:
                continue
            if (r.get('status') or '').strip() == 'error':
                continue
            out = (r.get(column) or '').strip()
            if not out or not (inference_dir / out).is_file():
                continue
            # label may be absent (LaMa manifest): derive from mask presence.
            if 'label' not in r or r.get('label') in (None, ''):
                r['label'] = '1' if (r.get('mask') or '').strip() else '0'
            if r['label'] not in ('0', '1'):
                continue
            r['_pseudo_output'] = out
            rows.append(r)
    if not rows:
        raise RuntimeError(f'{inference_dir}: no usable rows (column {column!r}, '
                           f'splits {splits}).')
    if limit:
        kept = []
        for split in splits:
            for label in ('1', '0'):
                part = [r for r in rows if r['split'] == split and r['label'] == label]
                kept.extend(part[:max(1, limit // 2)])
        rows = kept
    return rows, config


class ExternalOutputs(Dataset):
    """input / pseudo-healthy / reference / mask for one external-run row."""

    def __init__(self, rows, inference_dir, data_root, size):
        self.rows, self.inference_dir = rows, Path(inference_dir)
        self.data_root, self.size = Path(data_root), int(size)

    def __len__(self):
        return len(self.rows)

    def _rgb(self, path):
        with Image.open(path) as im:
            return TF.to_tensor(TF.resize(im.convert('RGB'), [self.size, self.size]))

    def __getitem__(self, i):
        r = self.rows[i]
        x = self._rgb(self.data_root / r['image'])
        base = self._rgb(self.inference_dir / r['_pseudo_output'])
        ref_name = (r.get('healthy_reference') or '').strip()
        ref_path = self.data_root / ref_name if ref_name else None
        has_ref = bool(ref_name) and ref_path.is_file()
        ref = self._rgb(ref_path) if has_ref else torch.zeros_like(x)
        mask_name = (r.get('mask') or '').strip()
        mask_path = self.data_root / mask_name if mask_name else None
        has_mask = bool(mask_name) and mask_path.is_file()
        if has_mask:
            with Image.open(mask_path) as im:
                arr = np.asarray(im.convert('L').resize((self.size, self.size),
                                                        Image.Resampling.NEAREST))
            mask = torch.from_numpy((arr > 0).astype(np.float32)).unsqueeze(0)
        else:
            mask = torch.zeros(1, self.size, self.size)
        return {'i': i, 'x': x, 'base': base, 'ref': ref, 'mask': mask,
                'has_ref': torch.tensor(has_ref), 'has_mask': torch.tensor(has_mask)}


def pixel_pass_external(rows, inference_dir, data_root, size, device, args,
                        vgg, lpips, inception):
    """Only the reference-based pixel metrics + FID features for an external run."""
    loader = DataLoader(ExternalOutputs(rows, inference_dir, data_root, size),
                        batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    n = len(rows)
    acc = {k: np.full(n, np.nan, dtype=np.float64) for k in (
        'l1_inside', 'l1_image', 'lpips_inside', 'lpips_image',
        'gram_inside', 'gram_image', 'gmsd_inside', 'gmsd_image',
        'mhd_inside', 'mhd_outside',
        'dice', 'dice_threshold')}
    fid_feats = {'base': {}, 'ref': {}}
    done = 0
    for batch in loader:
        idx = batch['i'].numpy()
        x = batch['x'].to(device, non_blocking=True)
        base = batch['base'].to(device, non_blocking=True)
        ref = batch['ref'].to(device, non_blocking=True)
        mask = batch['mask'].to(device, non_blocking=True)
        has_ref = batch['has_ref'].to(device)
        has_mask = batch['has_mask'].to(device)

        sel = has_mask.cpu().numpy().astype(bool)
        if sel.any():
            diff = mk.l1_maps(x, base)[sel]
            thr, dice = mk.dice_per_image(diff, mask[sel])
            acc['dice_threshold'][idx[sel]] = thr
            acc['dice'][idx[sel]] = dice

        pair = (has_ref & has_mask).cpu().numpy().astype(bool)
        if pair.any():
            b, g, m = base[pair], ref[pair], mask[pair]
            sub = idx[pair]
            l1 = mk.l1_maps(b, g)
            acc['l1_inside'][sub] = mk.masked_mean(l1, m).cpu().numpy()
            acc['l1_image'][sub] = l1.flatten(1).mean(1).cpu().numpy()
            if lpips is not None:
                d = lpips.maps(b, g)
                acc['lpips_inside'][sub] = mk.masked_mean(d, m).cpu().numpy()
                acc['lpips_image'][sub] = d.flatten(1).mean(1).cpu().numpy()
            acc['gram_inside'][sub] = mk.gram_distance(vgg, b, g, m).cpu().numpy()
            acc['gram_image'][sub] = mk.gram_distance(vgg, b, g, None).cpu().numpy()
            acc['gmsd_inside'][sub] = mk.gmsd(b, g, m).cpu().numpy()
            acc['gmsd_image'][sub] = mk.gmsd(b, g, None).cpu().numpy()
            mhd_in, mhd_out = mk.mhd_per_image(b, g, m)
            acc['mhd_inside'][sub] = mhd_in
            acc['mhd_outside'][sub] = mhd_out
            if inception is not None:
                fb, fg = inception(b), inception(g)
                for k, pos in enumerate(sub):
                    fid_feats['base'][int(pos)] = fb[k]
                    fid_feats['ref'][int(pos)] = fg[k]
        done += len(idx)
        if done % (args.batch_size * 10) < args.batch_size:
            print(f'    pixels {done}/{n}', flush=True)
    return acc, fid_feats


def summarize_external(subset, rows, acc, fid_feats, min_fid_n):
    """Only the applicable metrics for an external inpainting run."""
    subset = np.asarray(subset, dtype=int)
    labels = np.array([int(rows[i]['label']) for i in subset])
    nm = lambda key: (float(np.nanmean(acc[key][subset])) if subset.size else float('nan'))
    count = lambda key: int(np.isfinite(acc[key][subset]).sum())
    fid, fid_n = fid_for(subset, fid_feats, min_fid_n)
    return {
        **removal_stds(acc, subset),
        'n': int(subset.size), 'n_healthy': int((labels == 0).sum()),
        'n_diseased': int((labels == 1).sum()),
        'lpips_inside_lesion': nm('lpips_inside'),
        'l1_inside_lesion': nm('l1_inside'),
        'gram_inside_lesion': nm('gram_inside'),
        'gmsd_inside_lesion': nm('gmsd_inside'),
        'lpips_image': nm('lpips_image'),
        'l1_image': nm('l1_image'),
        'gram_image': nm('gram_image'),
        'gmsd_image': nm('gmsd_image'),
        'mhd_inside_lesion': nm('mhd_inside'),
        'mhd_outside_lesion': nm('mhd_outside'),
        'n_paired_reference': count('l1_inside'),
        'dice_input_base': nm('dice'),
        'dice_threshold_mean': nm('dice_threshold'),
        'n_dice': count('dice'),
        'fid_base_vs_reference': fid, 'fid_n': fid_n,
    }


# ============================================================================
# Latents and probes
# ============================================================================

def pooled_vector(array):
    """Compact descriptor of a latent: channel mean, channel std, 4x4 average pool.

    A plain spatial mean (what the previous version used) collapses a 2x32x32
    disease map to two numbers, which badly understates what a probe could read
    out of it. The pooled descriptor keeps coarse spatial structure while staying
    small enough for a logistic probe on a few thousand rows.
    """
    a = np.asarray(array, dtype=np.float32)
    if a.ndim == 1:
        return a
    c = a.shape[0]
    flat = a.reshape(c, -1)
    pooled = torch.nn.functional.adaptive_avg_pool2d(
        torch.from_numpy(a).unsqueeze(0), 4).squeeze(0).reshape(-1).numpy()
    return np.concatenate([flat.mean(1), flat.std(1), pooled])


def load_latents(rows, inference_dir):
    """Spatial-mean and pooled descriptors for skin / pig / mu of every row."""
    inference_dir = Path(inference_dir)
    mean_feats = defaultdict(list)
    pool_feats = defaultdict(list)
    for r in rows:
        with np.load(inference_dir / r['latent_output']) as npz:
            for name, key in (('texture', 'skin'), ('pig', 'pig'), ('disease', 'mu')):
                a = np.asarray(npz[key], dtype=np.float32)
                mean_feats[name].append(a if a.ndim == 1 else a.reshape(a.shape[0], -1).mean(1))
                pool_feats[name].append(pooled_vector(a))
    return ({k: np.stack(v) for k, v in mean_feats.items()},
            {k: np.stack(v) for k, v in pool_feats.items()})


def grouped_probe_auc(features, labels, groups, seed, folds=5):
    """Out-of-fold AUC of a logistic probe, grouped by patient so no patient is
    in both the fit and the scored fold. Returns NaN when it cannot be computed.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    if len(np.unique(labels)) < 2 or not np.isfinite(features).all():
        return float('nan')
    n_splits = min(folds, len(np.unique(groups)), int(np.bincount(labels).min()))
    if n_splits < 2:
        return float('nan')
    oof = np.full(len(labels), np.nan)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fit_idx, score_idx in splitter.split(features, labels, groups):
        if len(np.unique(labels[fit_idx])) < 2:
            continue
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=3000, class_weight='balanced'))
        clf.fit(features[fit_idx], labels[fit_idx])
        oof[score_idx] = clf.predict_proba(features[score_idx])[:, 1]
    keep = np.isfinite(oof)
    if keep.sum() < 2 or len(np.unique(labels[keep])) < 2:
        return float('nan')
    return float(roc_auc_score(labels[keep], oof[keep]))


def pig_consistency(pig, set_ids, labels):
    """Cosine agreement of each patch's pigmentation code with the mean code of
    the OTHER healthy patches of the same set (patient + body region).
    """
    values = []
    for group in np.unique(set_ids):
        idx = np.where(set_ids == group)[0]
        healthy = idx[labels[idx] == 0]
        if len(healthy) < 2:
            continue
        for i in idx:
            refs = healthy[healthy != i]
            if len(refs) == 0:
                continue
            a, b = pig[i], pig[refs].mean(axis=0)
            values.append(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)))
    return (float(np.mean(values)) if values else float('nan')), len(values)


# ============================================================================
# Pigmentation swap (decode-only)
# ============================================================================

@torch.no_grad()
def pigmentation_swap(rows, acc, inference_dir, data_root, size, device, model, args):
    """Tone error of a pigmentation swap, measured against the DONOR's own tone.

    For each target the donor's pigmentation code replaces the target's, the saved
    latents are decoded, and the tone of the OUTPUT is compared with the tone of
    the donor's real image. This asks the question directly -- did the output take
    on the donor's skin tone? -- rather than comparing against a predicted RGB
    shift, which conflated a wrong tone with a wrong prediction of the shift.

    Tone is a mask-excluded mean (non-lesion pixels for diseased patches, all
    pixels for healthy ones) in RGB, and in CIELAB as CIEDE2000 plus ITA error.
    Donors are healthy patches of a DIFFERENT patient, so the tone target is a
    clean skin tone and the swap is a real change.
    """
    labels = np.array([int(r['label']) for r in rows])
    patients = np.array([r['patient_id'] for r in rows])
    tone = acc['tone_rgb']
    usable = np.where(np.isfinite(tone).all(axis=1))[0]
    donors_pool = usable[labels[usable] == 0]
    if len(donors_pool) < 2 or len(usable) < 2:
        return {'pig_swap_n': 0}
    rng = np.random.default_rng(args.seed)
    targets = rng.permutation(usable)[:args.swap_pairs]
    pairs = []
    for t in targets:
        options = donors_pool[patients[donors_pool] != patients[t]]
        if len(options) == 0:
            continue
        pairs.append((int(t), int(rng.choice(options))))
    if not pairs:
        return {'pig_swap_n': 0}

    inference_dir, data_root = Path(inference_dir), Path(data_root)

    def latents(indices):
        arrays = [np.load(inference_dir / rows[i]['latent_output']) for i in indices]
        out = tuple(torch.from_numpy(np.stack([np.asarray(a[k]) for a in arrays])).to(device)
                    for k in ('skin', 'pig', 'mu'))
        for a in arrays:
            a.close()
        return out

    def mask_of(i):
        name = (rows[i].get('mask') or '').strip()
        path = data_root / name if name else None
        if not name or not path.is_file():
            return torch.ones(1, size, size)
        with Image.open(path) as im:
            arr = np.asarray(im.convert('L').resize((size, size), Image.Resampling.NEAREST))
        return torch.from_numpy((arr == 0).astype(np.float32)).unsqueeze(0)

    rgb_err, de_err, ita_err, rgb_pre, de_pre = [], [], [], [], []
    for start in range(0, len(pairs), args.batch_size):
        chunk = pairs[start:start + args.batch_size]
        ti = [t for t, _ in chunk]
        di = [d for _, d in chunk]
        skin_t, pig_t, mu_t = latents(ti)
        _, pig_d, _ = latents(di)
        swapped = decode(model, skin_t, pig_d, mu_t).clamp(0, 1)
        original = decode(model, skin_t, pig_t, mu_t).clamp(0, 1)
        tone_mask = torch.stack([mask_of(i) for i in ti]).to(device)
        swap_rgb = mk.masked_mean_rgb(swapped, tone_mask)
        orig_rgb = mk.masked_mean_rgb(original, tone_mask)
        donor_rgb = tone[di]
        swap_lab, orig_lab, donor_lab = (mk.srgb_to_lab(a) for a in (swap_rgb, orig_rgb, donor_rgb))
        rgb_err.extend(np.abs(swap_rgb - donor_rgb).mean(axis=1).tolist())
        rgb_pre.extend(np.abs(orig_rgb - donor_rgb).mean(axis=1).tolist())
        de_err.extend(mk.delta_e_2000(swap_lab, donor_lab).tolist())
        de_pre.extend(mk.delta_e_2000(orig_lab, donor_lab).tolist())
        ita_err.extend(np.abs(mk.ita_degrees(swap_lab) - mk.ita_degrees(donor_lab)).tolist())

    nanmean = lambda v: float(np.nanmean(v)) if len(v) else float('nan')
    return {
        'pig_swap_rgb_error': nanmean(rgb_err),
        'pig_swap_rgb_error_preswap': nanmean(rgb_pre),
        'pig_swap_lab_de2000': nanmean(de_err),
        'pig_swap_lab_de2000_preswap': nanmean(de_pre),
        'pig_swap_ita_error_deg': nanmean(ita_err),
        'pig_swap_n': len(rgb_err),
    }


@torch.no_grad()
def texture_swap(rows, inference_dir, data_root, size, device, model, args, vgg, lpips):
    """Texture-swap quality: decode(donor texture, target pig, target mu) and
    measure how close the OUTPUT's texture is to the DONOR's real patch, by Gram
    distance and LPIPS (whole image). Donors are a different patient. Two numbers
    only; reported, not ranked.
    """
    patients = np.array([r['patient_id'] for r in rows])
    rng = np.random.default_rng(args.seed)
    targets = rng.permutation(len(rows))[:args.swap_pairs]
    pairs = []
    for t in targets:
        options = np.where(patients != patients[t])[0]
        if len(options):
            pairs.append((int(t), int(rng.choice(options))))
    if not pairs:
        return {'tex_swap_n': 0}

    inference_dir, data_root = Path(inference_dir), Path(data_root)

    def latents(indices):
        arrays = [np.load(inference_dir / rows[i]['latent_output']) for i in indices]
        out = tuple(torch.from_numpy(np.stack([np.asarray(a[k]) for a in arrays])).to(device)
                    for k in ('skin', 'pig', 'mu'))
        for a in arrays:
            a.close()
        return out

    def donor_images(indices):
        imgs = []
        for i in indices:
            with Image.open(data_root / rows[i]['image']) as im:
                imgs.append(TF.to_tensor(TF.resize(im.convert('RGB'), [size, size])))
        return torch.stack(imgs).to(device)

    gram_err, lpips_err = [], []
    for start in range(0, len(pairs), args.batch_size):
        chunk = pairs[start:start + args.batch_size]
        ti = [t for t, _ in chunk]
        di = [d for _, d in chunk]
        skin_t, pig_t, mu_t = latents(ti)
        skin_d, _, _ = latents(di)
        swapped = decode(model, skin_d, pig_t, mu_t).clamp(0, 1)
        donor = donor_images(di)
        gram_err.extend(mk.gram_distance(vgg, swapped, donor, None).cpu().numpy().tolist())
        if lpips is not None:
            lpips_err.extend(lpips.maps(swapped, donor).flatten(1).mean(1).cpu().numpy().tolist())

    nanmean = lambda v: float(np.nanmean(v)) if len(v) else float('nan')
    return {
        'tex_swap_gram_error': nanmean(gram_err),
        'tex_swap_lpips_error': nanmean(lpips_err),
        'tex_swap_n': len(gram_err),
    }


# ============================================================================
# Aggregation
# ============================================================================

def fid_for(subset, fid_feats, min_n):
    """FID between the baseline outputs and their paired clean references."""
    base = np.array([fid_feats['base'][i] for i in subset if i in fid_feats['base']])
    ref = np.array([fid_feats['ref'][i] for i in subset if i in fid_feats['ref']])
    if len(base) < min_n or len(ref) < min_n:
        return float('nan'), len(base)
    return mk.frechet_distance(base, ref), len(base)


def summarize(subset, rows, acc, mean_feats, pool_feats, fid_feats, seed, min_fid_n):
    """Every metric for one subset of row indices."""
    subset = np.asarray(subset, dtype=int)
    labels = np.array([int(rows[i]['label']) for i in subset])
    patients = np.array([rows[i]['patient_id'] for i in subset])
    set_ids = np.array([rows[i]['set_id'] for i in subset])
    healthy, diseased = labels == 0, labels == 1
    nm = lambda key, sel=None: (float(np.nanmean(acc[key][subset if sel is None else subset[sel]]))
                                if (subset if sel is None else subset[sel]).size else float('nan'))
    count = lambda key: int(np.isfinite(acc[key][subset]).sum())

    inside_n = float(np.nansum(acc['loc_inside_n'][subset]))
    outside_n = float(np.nansum(acc['loc_outside_n'][subset]))
    inside_mean = float(np.nansum(acc['loc_inside_sum'][subset]) / inside_n) if inside_n else float('nan')
    outside_mean = float(np.nansum(acc['loc_outside_sum'][subset]) / outside_n) if outside_n else float('nan')
    localization = (inside_mean / max(outside_mean, 1e-8)
                    if np.isfinite(inside_mean) and np.isfinite(outside_mean) else float('nan'))
    usage_h, usage_d = nm('usage', healthy), nm('usage', diseased)
    dependence = nm('base_l1', healthy) - nm('recon_l1', healthy)
    fid, fid_n = fid_for(subset, fid_feats, min_fid_n)
    cons, cons_n = pig_consistency(mean_feats['pig'][subset], set_ids, labels)

    out = {
        'n': int(subset.size), 'n_healthy': int(healthy.sum()), 'n_diseased': int(diseased.sum()),
        # --- lesion removal: base vs pixel-aligned clean reference ----------
        'lpips_inside_lesion': nm('lpips_inside'),
        'l1_inside_lesion': nm('l1_inside'),
        'gram_inside_lesion': nm('gram_inside'),
        'gmsd_inside_lesion': nm('gmsd_inside'),
        'lpips_image': nm('lpips_image'),
        'l1_image': nm('l1_image'),
        'gram_image': nm('gram_image'),
        'gmsd_image': nm('gmsd_image'),
        'mhd_inside_lesion': nm('mhd_inside'),
        'mhd_outside_lesion': nm('mhd_outside'),
        'n_paired_reference': count('l1_inside'),
        # --- localisation of the removal -----------------------------------
        'dice_input_base': nm('dice'),
        'dice_threshold_mean': nm('dice_threshold'),
        'n_dice': count('dice'),
        'disease_residual_localization': localization,
        'disease_residual_inside_mean': inside_mean,
        'disease_residual_outside_mean': outside_mean,
        'healthy_residual_usage': usage_h,
        'diseased_residual_usage': usage_d,
        'residual_selectivity_ratio': usage_d / max(usage_h, 1e-8),
        # --- realism of the pseudo-healthy output --------------------------
        'fid_base_vs_reference': fid, 'fid_n': fid_n,
        # --- plain reconstruction, reported but not ranked ------------------
        'recon_l1_all': nm('recon_l1'),
        'recon_psnr_all': -10 * math.log10(max(nm('recon_mse'), 1e-12)),
        'recon_l1_healthy': nm('recon_l1', healthy),
        'recon_l1_diseased': nm('recon_l1', diseased),
        'base_l1_healthy': nm('base_l1', healthy),
        'healthy_residual_dependence': dependence,
        'healthy_residual_dependence_abs': abs(dependence),
        'healthy_red_shift': nm('red_shift', healthy),
        'diseased_red_shift': nm('red_shift', diseased),
        'pig_consistency_cosine': cons, 'pig_consistency_n': cons_n,
        # --- integrity of the decode against the saved PNGs -----------------
        'decode_vs_png_recon_l1': nm('decode_vs_png_recon'),
        'decode_vs_png_base_l1': nm('decode_vs_png_base'),
    }
    out.update(removal_stds(acc, subset))
    # Healthy residual usage below one 8-bit step cannot be measured from PNGs.
    out['healthy_residual_usage_below_quant'] = bool(
        np.isfinite(usage_h) and usage_h < 1.0 / 255.0)
    # --- disentanglement probes, fitted on these rows with grouped CV -------
    for name in ('pig', 'disease', 'texture'):
        out[f'{name}_probe_auc'] = grouped_probe_auc(
            mean_feats[name][subset], labels, patients, seed)
        out[f'{name}_probe_auc_pooled'] = grouped_probe_auc(
            pool_feats[name][subset], labels, patients, seed)
    out['pig_leakage_distance'] = abs(out['pig_probe_auc'] - 0.5)
    out['pig_leakage_distance_pooled'] = abs(out['pig_probe_auc_pooled'] - 0.5)
    out['disease_pig_probe_gap'] = out['disease_probe_auc'] - out['pig_probe_auc']
    return out


# ============================================================================
# Ranking
# ============================================================================

# The categories the comparison is judged on: the metrics asked for, plus
# disease discrimination, pigmentation leakage and residual selectivity. Every
# other metric is reported but takes no part in the category wins.
CRITERIA = (
    ('LPIPS inside lesion', 'lpips_inside_lesion', 'min'),
    ('L1 inside lesion', 'l1_inside_lesion', 'min'),
    ('Gram matrix inside lesion', 'gram_inside_lesion', 'min'),
    ('LPIPS whole image', 'lpips_image', 'min'),
    ('L1 whole image', 'l1_image', 'min'),
    ('Gram matrix whole image', 'gram_image', 'min'),
    ('GMSD inside lesion', 'gmsd_inside_lesion', 'min'),
    ('GMSD whole image', 'gmsd_image', 'min'),
    ('Modified Hausdorff inside lesion', 'mhd_inside_lesion', 'min'),
    ('Modified Hausdorff outside lesion', 'mhd_outside_lesion', 'min'),
    ('DICE on input-output diff', 'dice_input_base', 'max'),
    ('FID baseline vs real references', 'fid_base_vs_reference', 'min'),
    ('Pigmentation swap RGB tone error', 'pig_swap_rgb_error', 'min'),
    ('Pigmentation swap CIELAB error', 'pig_swap_lab_de2000', 'min'),
    ('Disease discrimination', 'disease_probe_auc', 'max'),
    ('Pigmentation leakage (chance proximity)', 'pig_leakage_distance', 'min'),
    ('Residual selectivity', 'residual_selectivity_ratio', 'max'),
)


def choose(rows, field, direction):
    """Winner(s) and best value for one category; ties share the win."""
    valid = [r for r in rows if isinstance(r.get(field), (int, float))
             and np.isfinite(r[field])]
    if not valid:
        return [], None
    best = min(r[field] for r in valid) if direction == 'min' else max(r[field] for r in valid)
    return [r['name'] for r in valid if abs(r[field] - best) < 1e-10], best


# ============================================================================
# Reporting
# ============================================================================

def write_csv(path, rows):
    columns, seen = [], set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                columns.append(k)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval='')
        writer.writeheader()
        writer.writerows(rows)


def fmt(v):
    if isinstance(v, float):
        return 'nan' if not np.isfinite(v) else f'{v:.6f}'
    return str(v)


def report_column(field, prefix):
    """The column the ranking should read for one metric.

    The swap metrics are computed once over all evaluated rows and have no
    per-split columns, so a 'test__' prefix would simply find nothing. Those
    fall back to the pooled column and the report says so, rather than silently
    dropping the category.
    """
    if field in PIG_SWAP_KEYS or field in TEX_SWAP_KEYS:
        return field, bool(prefix)
    return prefix + field, False


def report(rows, splits, notes, report_split='pooled'):
    prefix = '' if report_split == 'pooled' else f'{report_split}__'
    scope = (f'pooled {" + ".join(splits)}' if report_split == 'pooled'
             else f'{report_split.upper()} ONLY')
    lines = [
        'RUN COMPARISON FROM SAVED INFERENCE OUTPUTS',
        f'Splits computed: {" + ".join(splits)} '
        '(pooled columns are unprefixed; per-split columns use a "<split>__" prefix).',
        f'The category wins below are read off: {scope}.',
        'No re-inference: pixel metrics come from the saved recon/ and base/ PNGs,',
        'codes from latents/*.npz, and the pigmentation swap from a decode-only pass.',
        '',
        'Lesion removal = base (pseudo-healthy output) vs healthy_reference, the',
        'pixel-aligned clean counterpart of each diseased patch. Inside-lesion',
        'variants are mask-weighted; whole-image variants also expose leakage,',
        'since ground truth and input agree exactly outside the mask.',
        'DICE thresholds |input - base| per image with Otsu and scores it against',
        'the annotation. FID compares baseline outputs with their paired references.',
        'Probes are out-of-fold, grouped by patient_id, fitted on the evaluated rows',
        'themselves; the train split is not used. Pigmentation swap error is the',
        'distance between the SWAPPED OUTPUT tone and the DONOR image tone, over',
        'non-lesion pixels, in RGB and in CIELAB (CIEDE2000, plus ITA).',
        'base/recon come from a float decode of the saved latents when a',
        'checkpoint is available, and from the saved 8-bit PNGs under --no_swap;',
        'the input image, reference and mask are always the 8-bit dataset files.',
        'This pooled analysis is retrospective model selection, not an untouched',
        'test estimate.',
        '',
    ]
    lines += notes
    sources = {r['name']: r.get('residual_source', 'png_8bit') for r in rows}
    for name, source in sources.items():
        if source == 'float_decode':
            lines.append(f'{name}: residual metrics from a float decode of the saved latents; '
                         f'decode vs saved PNG L1 = {fmt(next(r for r in rows if r["name"] == name).get("decode_vs_png_recon_l1"))}.')
        else:
            lines.append(f'{name}: residual metrics read from 8-bit PNGs (--no_swap).')
    quantised = [r['name'] for r in rows if r.get('healthy_residual_usage_below_quant')]
    if quantised:
        lines.append('[note] healthy residual usage is below one 8-bit step (1/255) for '
                     f'{", ".join(quantised)}: the healthy residual is smaller than PNG '
                     'resolution, so residual selectivity and residual dependence are only '
                     'meaningful from the float decode, not from the saved PNGs.')
    lines.append('')
    lines.append('Metrics outside the categories below are reported but take no part '
                 'in the category wins.')
    lines.append('')
    votes = defaultdict(int)
    for title, field, direction in CRITERIA:
        column, pooled_fallback = report_column(field, prefix)
        winners, value = choose(rows, column, direction)
        note = '  [pooled: no per-split variant]' if pooled_fallback else ''
        lines.append(f'{title}: {", ".join(winners) if winners else "N/A"}  '
                     f'({column}={fmt(value) if value is not None else "nan"}){note}')
        for w in winners:
            votes[w] += 1
    lines += ['', 'CATEGORY WINS (descriptive; categories are correlated):']
    for name in [r['name'] for r in rows]:
        votes.setdefault(name, 0)
    for name, n in sorted(votes.items(), key=lambda kv: -kv[1]):
        lines.append(f'  {name}: {n} / {len(CRITERIA)}')
    lines += ['', 'ALL METRICS PER RUN:']
    for r in rows:
        lines.append(f'\n{r["name"]}  ({r["inference_dir"]})')
        for k, v in r.items():
            if k not in ('name', 'inference_dir'):
                lines.append(f'  {k}: {fmt(v)}')
    return lines


# ============================================================================
# Resume: which metrics each stage produces
# ============================================================================
# --resume caches one JSON row per run under <out>/_cache. The cache is reused
# at STAGE granularity, not per run: a stage is recomputed when the cached row
# is missing any of the columns that stage produces -- which is exactly what a
# metric added to this script after the run was cached looks like. Recomputed
# stages are merged into the cached row, so metrics already in it (and the
# expensive stages that produced them) are not recomputed.
#
# ADDING A METRIC: list its column name below, under the stage that computes it.
# An unlisted metric is invisible to --resume, so a cached run counts as
# complete and that metric is never filled in for it. check_registry() warns
# when a freshly computed row carries a column this registry does not know, so
# a forgotten entry shows up on the first run that computes it.

PROBE_KEYS = tuple(f'{name}_probe_auc{suffix}'
                   for name in ('pig', 'disease', 'texture')
                   for suffix in ('', '_pooled'))

# summarize(): the full-model pixel/latent/probe pass over the saved outputs.
PIXEL_KEYS = (
    'n', 'n_healthy', 'n_diseased',
    'lpips_inside_lesion', 'l1_inside_lesion', 'gram_inside_lesion', 'gmsd_inside_lesion',
    'lpips_image', 'l1_image', 'gram_image', 'gmsd_image',
    'mhd_inside_lesion', 'mhd_outside_lesion', 'n_paired_reference', *REMOVAL_STD_KEYS,
    'dice_input_base', 'dice_threshold_mean', 'n_dice',
    'disease_residual_localization', 'disease_residual_inside_mean',
    'disease_residual_outside_mean',
    'healthy_residual_usage', 'diseased_residual_usage', 'residual_selectivity_ratio',
    'fid_base_vs_reference', 'fid_n',
    'recon_l1_all', 'recon_psnr_all', 'recon_l1_healthy', 'recon_l1_diseased',
    'base_l1_healthy',
    'healthy_residual_dependence', 'healthy_residual_dependence_abs',
    'healthy_red_shift', 'diseased_red_shift',
    'pig_consistency_cosine', 'pig_consistency_n',
    'decode_vs_png_recon_l1', 'decode_vs_png_base_l1',
    'healthy_residual_usage_below_quant',
    *PROBE_KEYS,
    'pig_leakage_distance', 'pig_leakage_distance_pooled', 'disease_pig_probe_gap',
)
# summarize_external(): the reference-based subset for an inpainting baseline.
EXTERNAL_KEYS = (
    'n', 'n_healthy', 'n_diseased',
    'lpips_inside_lesion', 'l1_inside_lesion', 'gram_inside_lesion', 'gmsd_inside_lesion',
    'lpips_image', 'l1_image', 'gram_image', 'gmsd_image',
    'mhd_inside_lesion', 'mhd_outside_lesion', 'n_paired_reference', *REMOVAL_STD_KEYS,
    'dice_input_base', 'dice_threshold_mean', 'n_dice',
    'fid_base_vs_reference', 'fid_n',
)
PIG_SWAP_KEYS = ('pig_swap_rgb_error', 'pig_swap_rgb_error_preswap', 'pig_swap_lab_de2000',
                 'pig_swap_lab_de2000_preswap', 'pig_swap_ita_error_deg', 'pig_swap_n')
TEX_SWAP_KEYS = ('tex_swap_gram_error', 'tex_swap_lpips_error', 'tex_swap_n')

STAGE_KEYS = {'pixel': PIXEL_KEYS, 'pixel_external': EXTERNAL_KEYS,
              'pig_swap': PIG_SWAP_KEYS, 'tex_swap': TEX_SWAP_KEYS}
# Only the pixel stages are summarised per split as well as pooled.
PER_SPLIT_STAGES = ('pixel', 'pixel_external')
# Bookkeeping columns, not metrics: never a reason to recompute anything. The
# swap counts are here too because the --no_swap and external paths write them
# as plain zeros without running the swap stages.
META_KEYS = ('name', 'inference_dir', 'checkpoint', 'epoch', 'splits', 'splits_requested',
             'run_type', 'residual_source', 'pig_swap_n', 'tex_swap_n')


def run_stages(external, no_swap):
    """The stages one run is made of, in the order they must run."""
    if external:
        return ('pixel_external',)
    return ('pixel',) if no_swap else ('pixel', 'pig_swap', 'tex_swap')


def stage_keys(stage, splits):
    """Every column `stage` fills: pooled, plus its per-split prefixed copies."""
    pooled = STAGE_KEYS[stage]
    if stage in PER_SPLIT_STAGES:
        return [*pooled, *(f'{s}__{k}' for s in splits for k in pooled)]
    return list(pooled)


def cache_splits(cached, requested):
    """(splits whose per-split columns the cache should have, splits it was built for).

    A run with no rows for a requested split has no '<split>__' columns and
    never will, so those columns are only expected for the splits the cached row
    reports it evaluated. `splits_requested` records what the cached invocation
    looked for; rows cached before that field existed fall back to the splits
    they found.
    """
    present = [s for s in (cached.get('splits') or '').split('+') if s]
    asked = [s for s in (cached.get('splits_requested') or '').split('+') if s] or present
    return [s for s in requested if s in present], asked


def plan_stages(cached, stages, requested_splits, recompute):
    """(stages to run, {stage: why}) for one run, given its cached row or None.

    A stage runs when the cache lacks any column it produces, when the cached
    row was built for a different set of splits, or when --recompute names the
    stage or one of its columns.
    """
    if cached is None:
        return list(stages), {}
    if 'all' in recompute:
        return list(stages), {s: ['forced by --recompute all'] for s in stages}
    splits, asked = cache_splits(cached, requested_splits)
    # The pooled columns are computed over the UNION of the requested splits, so
    # ANY change to that set -- adding a split, or narrowing to one of them --
    # invalidates them, not just an addition.
    changed = set(asked) != set(requested_splits)
    todo, why = [], {}
    for stage in stages:
        reasons = [k for k in stage_keys(stage, splits) if k not in cached]
        if stage in PER_SPLIT_STAGES and changed:
            reasons = [f'cache was built for splits {"+".join(asked) or "?"}, this run '
                       f'asks for {"+".join(requested_splits)}: pooled columns differ'] + reasons
        if stage in recompute:
            reasons = [f'forced by --recompute {stage}'] + reasons
        else:
            forced = [k for k in recompute if k in STAGE_KEYS[stage]]
            if forced:
                reasons = [f'forced by --recompute {", ".join(forced)}'] + reasons
        if reasons:
            todo.append(stage)
            why[stage] = reasons
    return todo, why


def check_registry(row, external):
    """Warn about a computed column no stage in the registry claims."""
    known = set(META_KEYS)
    for stage in run_stages(external, no_swap=False):
        known.update(STAGE_KEYS[stage])
    extra = sorted({k.split('__', 1)[-1] for k in row} - known)
    if extra:
        print(f'  [warn] computed columns missing from the resume registry: '
              f'{", ".join(extra)}. --resume cannot see that a cached run lacks '
              f'them; add them to STAGE_KEYS in {Path(__file__).name}.', flush=True)


class InputsAndMasks(Dataset):
    """Input image and lesion mask only -- all the skin-tone reference needs."""

    def __init__(self, rows, data_root, size):
        self.rows, self.data_root, self.size = rows, Path(data_root), int(size)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        with Image.open(self.data_root / r['image']) as im:
            x = TF.to_tensor(TF.resize(im.convert('RGB'), [self.size, self.size]))
        mask_name = (r.get('mask') or '').strip()
        mask_path = self.data_root / mask_name if mask_name else None
        has_mask = bool(mask_name) and mask_path.is_file()
        if has_mask:
            with Image.open(mask_path) as im:
                arr = np.asarray(im.convert('L').resize((self.size, self.size),
                                                        Image.Resampling.NEAREST))
            mask = torch.from_numpy((arr > 0).astype(np.float32)).unsqueeze(0)
        else:
            mask = torch.zeros(1, self.size, self.size)
        return {'i': i, 'x': x, 'mask': mask, 'has_mask': torch.tensor(has_mask)}


def tone_pass(rows, data_root, size, device, args):
    """`acc['tone_rgb']` on its own, for a pigmentation swap resumed without the
    pixel pass: the swap needs every donor's real skin tone and nothing else, so
    this reads the input images and masks only -- no decode, no LPIPS, no FID.
    """
    loader = DataLoader(InputsAndMasks(rows, data_root, size), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers)
    tone = np.full((len(rows), 3), np.nan, dtype=np.float64)
    done = 0
    for batch in loader:
        idx = batch['i'].numpy()
        x = batch['x'].to(device, non_blocking=True)
        mask = batch['mask'].to(device, non_blocking=True)
        has_mask = batch['has_mask'].to(device)
        tone_mask = torch.where(has_mask.view(-1, 1, 1, 1).bool(), 1 - mask,
                                torch.ones_like(mask))
        tone[idx] = mk.masked_mean_rgb(x, tone_mask)
        done += len(idx)
        if done % (args.batch_size * 10) < args.batch_size:
            print(f'    tone {done}/{len(rows)}', flush=True)
    return {'tone_rgb': tone}


# ============================================================================
# Main
# ============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', action='append', required=True,
                    help='NAME=/path/to/inference_output_dir (repeat). A vae_inference.py '
                         'output (manifest.csv + config.json). For an inpainting baseline '
                         'that has only a pseudo-healthy image per row (LaMa, MFSNet+inpainter), '
                         'use NAME=/path:COLUMN where COLUMN is the manifest field holding that '
                         'PNG path (e.g. zero_output, guided_output, pseudo_healthy_output); only '
                         'the reference-based metrics are computed for it.')
    ap.add_argument('--out', required=True)
    ap.add_argument('--path_map', action='append', default=[], metavar='OLD=NEW',
                    help='extra prefix rewrite for paths recorded in config.json that no '
                         'longer exist (tried before the built-in /workspace* -> '
                         '/XXXX-31/XXXX-11/XXXX-1/workspace* maps); repeatable')
    ap.add_argument('--data_root', default=None,
                    help='Override the data root recorded in each run config.json.')
    ap.add_argument('--splits', nargs='+', default=list(SPLITS), choices=['train', 'val', 'test'])
    ap.add_argument('--lpips_net', default='alex', choices=['alex', 'vgg', 'squeeze'])
    ap.add_argument('--no_lpips', action='store_true', help='Skip LPIPS (leaves those columns nan).')
    ap.add_argument('--no_fid', action='store_true', help='Skip FID (leaves that column nan).')
    ap.add_argument('--no_swap', action='store_true',
                    help='Skip the decode-only pigmentation swap, so no checkpoint is needed.')
    ap.add_argument('--swap_pairs', type=int, default=512)
    ap.add_argument('--limit', type=int, default=0,
                    help='Per split, for smoke tests; 0 = all rows.')
    ap.add_argument('--min_fid_n', type=int, default=256,
                    help='Below this many images per population FID is left as nan.')
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--resume', action='store_true',
                    help='reuse per-run metrics cached under <out>/_cache. Reuse is per '
                         'STAGE, not per run: a cached run whose row is missing a metric '
                         '(a metric added to this script after it was cached) has only the '
                         'stage that computes that metric rerun, and the new values are '
                         'merged into the cached row.')
    ap.add_argument('--report_split', default='pooled', choices=['pooled', 'val', 'test'],
                    help='which columns the summary.txt ranking and category wins are '
                         'read off (default pooled). This changes only the REPORT: every '
                         'split in --splits is still computed, cached and written to '
                         'comparison.csv, so --report_split test needs no recomputation.')
    ap.add_argument('--recompute', nargs='*', default=[], metavar='NAME',
                    help='with --resume, force these stages or metric columns to be '
                         'recomputed even though they are cached: a stage name '
                         "(pixel, pixel_external, pig_swap, tex_swap), any metric column "
                         "name, or 'all' for the whole cache. Comma- or space-separated.")
    a = ap.parse_args()
    add_path_maps(a.path_map)

    recompute = [part for entry in a.recompute
                 for part in entry.replace(',', ' ').split() if part]
    valid = {'all', *STAGE_KEYS}
    for keys in STAGE_KEYS.values():
        valid.update(keys)
    unknown = [r for r in recompute if r not in valid]
    if unknown:
        ap.error(f'--recompute: unknown stage or metric {", ".join(unknown)}. Stages: '
                 f'{", ".join(STAGE_KEYS)}; otherwise any metric column name, or "all".')
    if recompute and not a.resume:
        print('[note] --recompute does nothing without --resume: every run is computed '
              'from scratch anyway.', flush=True)

    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    cache_dir = outdir / '_cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    per_image_dir = outdir / 'per_image'      # per-image removal metrics, one CSV per run

    def save_cache(name, row):
        tmp = cache_dir / f'{name}.json.partial'
        tmp.write_text(json.dumps(row, default=float))
        os.replace(tmp, cache_dir / f'{name}.json')

    def read_cache(name):
        path = cache_dir / f'{name}.json'
        if not (a.resume and path.exists()):
            return None
        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, OSError) as exc:
            print(f'  [warn] {path} is unusable ({exc}); recomputing {name}', flush=True)
            return None

    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    vgg = mk.VGGFeatures(device)
    lpips = None if a.no_lpips else mk.LPIPS(device, a.lpips_net)
    inception = None if a.no_fid else mk.InceptionFeatures(device)
    notes = []
    if lpips is not None:
        notes.append(f'LPIPS backbone: {lpips.name} (spatial map, mask-weighted inside lesion).')
    else:
        notes.append('LPIPS skipped (--no_lpips).')
    if inception is not None:
        notes.append(f'FID Inception backend: {inception.backend}.')
        if inception.backend != 'pytorch_fid':
            notes.append('  [warn] torchvision Inception weights: FID values are comparable '
                         'between these runs only, not with published FIDs.')
    else:
        notes.append('FID skipped (--no_fid).')

    rows_out = []
    for entry in a.run:
        if '=' not in entry:
            ap.error('--run must be NAME=/path/to/inference_output_dir')
        name, rest = entry.split('=', 1)
        path, column = rest.rsplit(':', 1) if ':' in rest else (rest, None)

        cached = read_cache(name)
        stages = run_stages(column is not None, a.no_swap)
        todo, why = plan_stages(cached, stages, a.splits, recompute)
        pix = stages[0]                     # 'pixel' or 'pixel_external'
        if cached is not None and pix not in todo and not (per_image_dir / f'{name}.csv').exists():
            todo.insert(0, pix)
            why[pix] = [f'no per_image/{name}.csv (needed for significance tests)']
        if cached is not None and not todo:
            rows_out.append(cached)
            print(f'[SKIP] {name}: every metric of {", ".join(stages)} is cached '
                  f'in {cache_dir / f"{name}.json"}', flush=True)
            continue

        print(f'[EVAL] {name}: {path}' + (f' (external, {column})' if column else ''),
              flush=True)
        if cached is not None:
            for stage in todo:
                reasons = why.get(stage) or ['forced']
                head = ', '.join(reasons[:6])
                more = f' (+{len(reasons) - 6} more)' if len(reasons) > 6 else ''
                print(f'  [stage {stage}] recomputing: {head}{more}', flush=True)
            reused = [s for s in stages if s not in todo]
            if reused:
                print(f'  [reuse] cached metrics kept for: {", ".join(reused)}', flush=True)

        # --- external inpainting run: reference-based metrics only ----------
        if column is not None:
            rows, config = read_run_external(path, column, a.splits, a.limit)
            data_root = a.data_root or config.get('data_root') or relocate(DEFAULT_DATA_ROOT)
            size = config['size'][0] if isinstance(config['size'], (list, tuple)) else int(config['size'])
            print(f'  {len(rows)} rows, size {size}, data_root {data_root}', flush=True)
            acc, fid_feats = pixel_pass_external(rows, path, data_root, size, device, a,
                                                 vgg, lpips, inception)
            save_per_image(per_image_dir / f'{name}.csv', rows, acc)
            splits_present = [s for s in a.splits if any(r['split'] == s for r in rows)]
            # The cached row is the starting point so that columns this version
            # no longer computes survive the merge; everything the external
            # stage produces is overwritten below.
            row = dict(cached) if cached is not None else {}
            row.update({'name': name, 'inference_dir': str(Path(path).resolve()),
                        'checkpoint': '', 'epoch': '', 'splits': '+'.join(splits_present),
                        'splits_requested': '+'.join(a.splits),
                        'run_type': f'inpaint_external ({column})'})
            row.update(summarize_external(np.arange(len(rows)), rows, acc, fid_feats, a.min_fid_n))
            for split in splits_present:
                idx = np.array([i for i, r in enumerate(rows) if r['split'] == split])
                per = summarize_external(idx, rows, acc, fid_feats, a.min_fid_n)
                row.update({f'{split}__{k}': v for k, v in per.items()})
            row['residual_source'] = 'n/a (external pseudo-healthy run)'
            row['pig_swap_n'] = 0
            row['tex_swap_n'] = 0
            check_registry(row, external=True)
            save_cache(name, row)
            rows_out.append(row)
            print(f'  done: {row.get("n_paired_reference", 0)} paired references', flush=True)
            continue

        rows, config = read_run(path, a.splits, a.limit)
        data_root = a.data_root or config['data_root']
        size = config['size'][0] if isinstance(config['size'], (list, tuple)) else int(config['size'])
        print(f'  {len(rows)} rows, size {size}, data_root {data_root}', flush=True)

        # The cached row is the starting point: the stages in `todo` overwrite
        # their own columns and every other cached metric is carried over.
        row = dict(cached) if cached is not None else {}
        row.update({'name': name, 'inference_dir': str(Path(path).resolve()),
                    'checkpoint': config.get('ckpt', ''), 'epoch': config.get('epoch', '')})

        # The decoder gives float base/recon for the residual metrics as well as
        # the swaps, so it is needed by every stage here except a --no_swap
        # pixel pass. It is loaded only if a stage that uses it is running.
        need_model = ('pixel' in todo and not a.no_swap) or bool({'pig_swap', 'tex_swap'} & set(todo))
        model = load_decoder(config, device)[0] if need_model else None
        acc = None
        try:
            if 'pixel' in todo:
                acc, fid_feats = pixel_pass(rows, path, data_root, size, device, a,
                                            vgg, lpips, inception, model)
                save_per_image(per_image_dir / f'{name}.csv', rows, acc)
                mean_feats, pool_feats = load_latents(rows, path)
                splits_present = [s for s in a.splits if any(r['split'] == s for r in rows)]
                row['splits'] = '+'.join(splits_present)
                row['splits_requested'] = '+'.join(a.splits)
                row.update(summarize(np.arange(len(rows)), rows, acc, mean_feats, pool_feats,
                                     fid_feats, a.seed, a.min_fid_n))
                for split in splits_present:
                    idx = np.array([i for i, r in enumerate(rows) if r['split'] == split])
                    per = summarize(idx, rows, acc, mean_feats, pool_feats, fid_feats,
                                    a.seed, a.min_fid_n)
                    row.update({f'{split}__{k}': v for k, v in per.items()})
                row['residual_source'] = 'png_8bit' if model is None else 'float_decode'
            if 'pig_swap' in todo:
                # Resumed on its own, the swap still needs each donor's real skin
                # tone, which the pixel pass would have accumulated.
                if acc is None:
                    print('  tone reference pass (pixel metrics are cached)', flush=True)
                    acc = tone_pass(rows, data_root, size, device, a)
                row.update(pigmentation_swap(rows, acc, path, data_root, size, device, model, a))
            if 'tex_swap' in todo:
                row.update(texture_swap(rows, path, data_root, size, device, model, a, vgg, lpips))
            if a.no_swap:
                row.setdefault('pig_swap_n', 0)
                row.setdefault('tex_swap_n', 0)
        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        check_registry(row, external=False)
        save_cache(name, row)
        rows_out.append(row)
        print(f'  done: {row.get("pig_swap_n", 0)} pig / {row.get("tex_swap_n", 0)} tex '
              f'swap pairs, {row.get("n_paired_reference", 0)} paired references', flush=True)

    write_csv(outdir / 'comparison.csv', rows_out)
    lines = report(rows_out, a.splits, notes, a.report_split)
    (outdir / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:lines.index('ALL METRICS PER RUN:')]))
    print(f'Saved {outdir / "comparison.csv"} and {outdir / "summary.txt"}')


if __name__ == '__main__':
    main()
