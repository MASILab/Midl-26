#!/usr/bin/env python3
"""Evaluate (and compare) runs WITHOUT paired healthy ground truth.

For datasets like the GVHD XXXX-34: no pixel-aligned clean counterpart
(no healthy_reference / pair id) exists, and skin varies too much from patch to
patch to use another patch as a stand-in. So nothing here compares a baseline
against "the patient's healthy skin" and nothing is lesion-mask specific.
Instead the run is judged on:

  factors   swap-based factor analysis of the three codes (texture T,
            pigmentation P, disease Z):
              * pigmentation swap: output tone vs the donor's tone
              * texture swap:      output texture vs the donor's patch
              * swap-consistency matrix: swap ONE code for a donor's, decode,
                re-encode the output with the model's own encoders, and ask
                for each re-encoded code whether it matches the recipient (0)
                or the donor (1). Ideal = identity matrix: the swapped code
                follows the donor, the other two stay with the recipient.
              * the same matrix measured in image space (tone in CIELAB,
                grayscale texture Gram), independent of the encoders
  probes    out-of-fold (grouped by patient) logistic probes: can disease be
            read from each code? (disease: high; pig/texture: chance)
  realism   unpaired FID / KID of diseased baselines vs real healthy patches
  recon     reconstruction quality and residual use on healthy vs diseased
  figures   disease removal / disease swap / pigmentation swap / texture swap
            grids (as inference_swap.py)
  pca       disease latent by label, pigmentation latent by ITA and by label,
            texture latent by label (as inference_plot_latens.py)

INPUT: each --run NAME=DIR is an output directory of inference/vae_inference.py
(manifest.csv, config.json, latents/*.npz). Needed manifest columns: split,
label, image, patient_id, set_id, latent_output (+ status, mask, ita, ita_valid
if present). recon / base are re-derived in float by DECODING the saved latents
with the run's checkpoint (config.json: model_script, ckpt); the swap-
consistency matrix additionally ENCODES decoded images. metric_kernels.py must
sit next to this file.

OUTPUT (--out): comparison.csv, summary.txt (category wins + all metrics), and
per run <NAME>/metrics.json, <NAME>/factor_matrix.png, <NAME>/figures/,
<NAME>/pca/.

Probes are fitted on the evaluated rows themselves (grouped CV); the train
split is not used. This is a retrospective model-selection diagnostic.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import inspect
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

import metric_kernels as mk

SPLITS = ('val', 'test')
FACTORS = ('texture', 'pig', 'disease')          # order of the codes (skin, pig, mu)
NAN = float('nan')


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
    """Usable manifest rows (requested splits) and config.json of one run."""
    inference_dir = Path(inference_dir)
    config = relocate_config(json.loads((inference_dir / 'config.json').read_text()))
    with (inference_dir / 'manifest.csv').open(newline='', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f)
                if r['split'] in splits and r['label'] in ('0', '1')
                and r.get('status', 'generated') in ('generated', 'reused')]
    if not rows:
        raise RuntimeError(f'{inference_dir}: no usable rows for splits {splits}.')
    if limit:
        # keep both classes per split so a smoke test exercises every metric
        kept = []
        for split in splits:
            for label in ('1', '0'):
                part = [r for r in rows if r['split'] == split and r['label'] == label]
                kept.extend(part[:max(1, limit // 2)])
        rows = kept
    return rows, config


def image_size(config):
    s = config['size']
    return int(s[0] if isinstance(s, (list, tuple)) else s)


def load_decoder(config, device):
    """The run's checkpoint in eval mode. Returns (model, epoch)."""
    script, ckpt_path = relocate(config['model_script']), relocate(config['ckpt'])
    module = load_module(script, 'eval_model')
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model, cfg = build_model(module, ckpt, ckpt_path, script)
    model.to(device).eval()
    return model, ckpt.get('epoch')


@torch.no_grad()
def decode_parts(model, skin, pig, mu):
    """(recon, base) in float, clamped to [0, 1]."""
    out = model.decode(skin, pig, mu, return_parts=True)
    return out[0].clamp(0, 1), out[1].clamp(0, 1)


def load_latents(rows, idx, inference_dir, device):
    """Stacked (skin, pig, mu) tensors for the given row indices."""
    arrays = [np.load(Path(inference_dir) / rows[i]['latent_output']) for i in idx]
    out = tuple(torch.from_numpy(np.stack([np.asarray(a[k], dtype=np.float32) for a in arrays]))
                .to(device) for k in ('skin', 'pig', 'mu'))
    for a in arrays:
        a.close()
    return out


def load_rgb(path, size):
    with Image.open(path) as im:
        return TF.to_tensor(TF.resize(im.convert('RGB'), [size, size]))


def load_mask(row, data_root, size):
    """(1,H,W) float lesion mask, or None. Only used to keep lesion pixels out
    of a tone average and to outline lesions in the figures."""
    name = (row.get('mask') or '').strip()
    path = Path(data_root) / name if name else None
    if not name or not path.is_file():
        return None
    with Image.open(path) as im:
        arr = np.asarray(im.convert('L').resize((size, size), Image.Resampling.NEAREST))
    return torch.from_numpy((arr > 0).astype(np.float32)).unsqueeze(0)


def skin_mask(rows, idx, data_root, size, device):
    """Non-lesion pixels of each row (all pixels if it has no mask)."""
    out = []
    for i in idx:
        m = load_mask(rows[i], data_root, size)
        out.append(torch.ones(1, size, size) if m is None else 1 - m)
    return torch.stack(out).to(device)


class Rows(Dataset):
    """input image, non-lesion pixel mask and saved latents of one row."""

    def __init__(self, rows, inference_dir, data_root, size):
        self.rows, self.inference_dir = rows, Path(inference_dir)
        self.data_root, self.size = Path(data_root), int(size)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        x = load_rgb(self.data_root / r['image'], self.size)
        m = load_mask(r, self.data_root, self.size)
        keep = torch.ones(1, self.size, self.size) if m is None else 1 - m
        with np.load(self.inference_dir / r['latent_output']) as npz:
            lat = {k: torch.from_numpy(np.asarray(npz[k], dtype=np.float32))
                   for k in ('skin', 'pig', 'mu')}
        return {'i': i, 'x': x, 'keep': keep, **{f'lat_{k}': v for k, v in lat.items()}}


# ============================================================================
# KID (unbiased; more reliable than FID at a few hundred images)
# ============================================================================

def kernel_inception_distance(a, b, n_subsets=20, subset_size=500, seed=0):
    """Unbiased MMD^2 with the cubic polynomial kernel, averaged over random
    subsets (Binkowski et al. 2018). NaN with fewer than 2 samples per set."""
    if len(a) < 2 or len(b) < 2:
        return NAN
    rng = np.random.default_rng(seed)
    d, m = a.shape[1], min(len(a), len(b), subset_size)
    vals = []
    for _ in range(n_subsets):
        x = a[rng.choice(len(a), m, replace=False)]
        y = b[rng.choice(len(b), m, replace=False)]
        kxx, kyy, kxy = ((x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3)
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1))
                    + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return float(np.mean(vals))


# ============================================================================
# Main pass: reconstruction, residual use, skin tone, Inception features
# ============================================================================

PER_ROW = ('recon_l1', 'recon_mse', 'recon_lpips', 'base_l1', 'usage', 'red_shift')


@torch.no_grad()
def main_pass(rows, model, inference_dir, data_root, size, device, args, lpips, inception):
    loader = DataLoader(Rows(rows, inference_dir, data_root, size), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers)
    n = len(rows)
    acc = {k: np.full(n, NAN) for k in PER_ROW}
    acc['rgb_skin_input'] = np.full((n, 3), NAN)
    feats = {'base_diseased': {}, 'input_healthy': {}}
    done = 0
    for b in loader:
        idx = b['i'].numpy()
        x, keep = b['x'].to(device), b['keep'].to(device)
        recon, base = decode_parts(model, b['lat_skin'].to(device), b['lat_pig'].to(device),
                                   b['lat_mu'].to(device))
        acc['recon_l1'][idx] = (recon - x).abs().flatten(1).mean(1).cpu().numpy()
        acc['recon_mse'][idx] = (recon - x).square().flatten(1).mean(1).cpu().numpy()
        if lpips is not None:
            acc['recon_lpips'][idx] = lpips.maps(recon, x).flatten(1).mean(1).cpu().numpy()
        acc['base_l1'][idx] = (base - x).abs().flatten(1).mean(1).cpu().numpy()
        resid = recon - base
        acc['usage'][idx] = resid.abs().flatten(1).mean(1).cpu().numpy()
        acc['red_shift'][idx] = resid[:, 0].mean((1, 2)).cpu().numpy()
        acc['rgb_skin_input'][idx] = mk.masked_mean_rgb(x, keep)   # pig-swap donor tone
        if inception is not None:
            labels = np.array([int(rows[i]['label']) for i in idx])
            for lv, key, imgs in ((0, 'input_healthy', x), (1, 'base_diseased', base)):
                sel = labels == lv
                if sel.any():
                    for k, f in zip(idx[sel], inception(imgs[torch.from_numpy(sel).to(device)])):
                        feats[key][int(k)] = f
        done += len(idx)
        if done % (args.batch_size * 10) < args.batch_size:
            print(f'    rows {done}/{n}', flush=True)
    return acc, feats


# ============================================================================
# Latents, probes, pigmentation consistency
# ============================================================================

def pooled_vector(a):
    """channel mean, channel std and a 4x4 average pool of a latent map."""
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 1:
        return a
    flat = a.reshape(a.shape[0], -1)
    pooled = F.adaptive_avg_pool2d(torch.from_numpy(a)[None], 4)[0].reshape(-1).numpy()
    return np.concatenate([flat.mean(1), flat.std(1), pooled])


def latent_features(rows, inference_dir):
    """({name: spatial-mean features}, {name: pooled features}) per code."""
    mean_f, pool_f = defaultdict(list), defaultdict(list)
    for r in rows:
        with np.load(Path(inference_dir) / r['latent_output']) as npz:
            for name, key in (('texture', 'skin'), ('pig', 'pig'), ('disease', 'mu')):
                a = np.asarray(npz[key], dtype=np.float32)
                mean_f[name].append(a if a.ndim == 1 else a.reshape(a.shape[0], -1).mean(1))
                pool_f[name].append(pooled_vector(a))
    return ({k: np.stack(v) for k, v in mean_f.items()},
            {k: np.stack(v) for k, v in pool_f.items()})


def grouped_probe_auc(features, labels, groups, seed, folds=5):
    """Out-of-fold AUC of a logistic probe, grouped by patient (NaN if undefined)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    features, labels = np.asarray(features, dtype=np.float64), np.asarray(labels, dtype=int)
    if len(np.unique(labels)) < 2 or not np.isfinite(features).all():
        return NAN
    n_splits = min(folds, len(np.unique(groups)), int(np.bincount(labels).min()))
    if n_splits < 2:
        return NAN
    oof = np.full(len(labels), NAN)
    for fit, score in StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(
            features, labels, groups):
        if len(np.unique(labels[fit])) < 2:
            continue
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=3000, class_weight='balanced'))
        clf.fit(features[fit], labels[fit])
        oof[score] = clf.predict_proba(features[score])[:, 1]
    keep = np.isfinite(oof)
    if keep.sum() < 2 or len(np.unique(labels[keep])) < 2:
        return NAN
    return float(roc_auc_score(labels[keep], oof[keep]))


def pig_consistency(pig, set_ids, labels):
    """Cosine of each patch's pigmentation CODE with the mean code of the other
    healthy patches of its set (latent-space only). Returns (all, diseased, n)."""
    vals, vals_d = [], []
    for s in np.unique(set_ids):
        idx = np.where(set_ids == s)[0]
        healthy = idx[labels[idx] == 0]
        for i in idx:
            refs = healthy[healthy != i]
            if len(refs) == 0:
                continue
            a, b = pig[i], pig[refs].mean(0)
            c = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
            vals.append(c)
            if labels[i] == 1:
                vals_d.append(c)
    m = lambda v: float(np.mean(v)) if v else NAN
    return m(vals), m(vals_d), len(vals)


# ============================================================================
# Factor analysis 1: pigmentation and texture swaps (absolute errors)
# ============================================================================

def swap_pairs(rows, args, donor_label=None, offset=0):
    """(recipient, donor) index pairs; donor from a DIFFERENT patient, and of
    `donor_label` ('0' / '1') if given."""
    patients = np.array([r['patient_id'] for r in rows])
    labels = np.array([r['label'] for r in rows])
    pool = np.arange(len(rows)) if donor_label is None else np.where(labels == donor_label)[0]
    rng = np.random.default_rng(args.seed + offset)
    pairs = []
    for t in rng.permutation(len(rows))[:args.swap_pairs]:
        opts = pool[(patients[pool] != patients[t]) & (pool != t)]
        if len(opts):
            pairs.append((int(t), int(rng.choice(opts))))
    return pairs


@torch.no_grad()
def pigmentation_swap(rows, acc, inference_dir, data_root, size, device, model, args):
    """Tone of decode(T_r, P_donor, Z_r) vs the donor's real skin tone, over the
    recipient's non-lesion pixels. Donors: healthy patches of another patient.
    `_preswap` = the same error before swapping (how far apart the tones were)."""
    tone = acc['rgb_skin_input']
    pairs = [(t, d) for t, d in swap_pairs(rows, args, donor_label='0')
             if np.isfinite(tone[d]).all()]
    if not pairs:
        return {'pig_swap_n': 0}
    rgb_err, rgb_pre, de_err, de_pre, ita_err = [], [], [], [], []
    for start in range(0, len(pairs), args.batch_size):
        ti, di = zip(*pairs[start:start + args.batch_size])
        skin_t, pig_t, mu_t = load_latents(rows, ti, inference_dir, device)
        _, pig_d, _ = load_latents(rows, di, inference_dir, device)
        swapped, _ = decode_parts(model, skin_t, pig_d, mu_t)
        original, _ = decode_parts(model, skin_t, pig_t, mu_t)
        keep = skin_mask(rows, ti, data_root, size, device)
        s_rgb, o_rgb, d_rgb = (mk.masked_mean_rgb(swapped, keep),
                               mk.masked_mean_rgb(original, keep), tone[list(di)])
        s_lab, o_lab, d_lab = (mk.srgb_to_lab(v) for v in (s_rgb, o_rgb, d_rgb))
        rgb_err += np.abs(s_rgb - d_rgb).mean(1).tolist()
        rgb_pre += np.abs(o_rgb - d_rgb).mean(1).tolist()
        de_err += mk.delta_e_2000(s_lab, d_lab).tolist()
        de_pre += mk.delta_e_2000(o_lab, d_lab).tolist()
        ita_err += np.abs(mk.ita_degrees(s_lab) - mk.ita_degrees(d_lab)).tolist()
    m = lambda v: float(np.nanmean(v)) if v else NAN
    return {'pig_swap_rgb_error': m(rgb_err), 'pig_swap_rgb_error_preswap': m(rgb_pre),
            'pig_swap_lab_de2000': m(de_err), 'pig_swap_lab_de2000_preswap': m(de_pre),
            'pig_swap_ita_error_deg': m(ita_err), 'pig_swap_n': len(rgb_err)}


@torch.no_grad()
def texture_swap(rows, inference_dir, data_root, size, device, model, args, vgg, lpips):
    """decode(T_donor, P_r, Z_r) vs the donor's real patch: Gram distance and
    LPIPS (whole image). Donors: another patient."""
    pairs = swap_pairs(rows, args, offset=1)
    if not pairs:
        return {'tex_swap_n': 0}
    gram_err, lp_err = [], []
    for start in range(0, len(pairs), args.batch_size):
        ti, di = zip(*pairs[start:start + args.batch_size])
        _, pig_t, mu_t = load_latents(rows, ti, inference_dir, device)
        skin_d, _, _ = load_latents(rows, di, inference_dir, device)
        swapped, _ = decode_parts(model, skin_d, pig_t, mu_t)
        donor = torch.stack([load_rgb(Path(data_root) / rows[i]['image'], size)
                             for i in di]).to(device)
        gram_err += mk.gram_distance(vgg, swapped, donor, None).cpu().numpy().tolist()
        if lpips is not None:
            lp_err += lpips.maps(swapped, donor).flatten(1).mean(1).cpu().numpy().tolist()
    m = lambda v: float(np.nanmean(v)) if v else NAN
    return {'tex_swap_gram_error': m(gram_err), 'tex_swap_lpips_error': m(lp_err),
            'tex_swap_n': len(gram_err)}


# ============================================================================
# Factor analysis 2: swap-consistency matrix
# ============================================================================

def _toward_donor(e, r, d):
    """Per-sample position of `e` between recipient `r` (0) and donor `d` (1):
    |e-r| / (|e-r| + |e-d|). Scale-free, so codes of different size compare."""
    a = (e - r).flatten(1).norm(dim=1)
    b = (e - d).flatten(1).norm(dim=1)
    return (a / (a + b).clamp_min(1e-8)).cpu().numpy()


def _gray_gram(vgg, x):
    """VGG Gram matrices of the grayscale image: texture without colour."""
    g = x.mean(1, keepdim=True).expand(-1, 3, -1, -1)
    return [mk._gram(f, None) for f in vgg(g)]


def _gram_dist(ga, gb):
    return torch.stack([(a - b).pow(2).sum((1, 2)).sqrt() for a, b in zip(ga, gb)]).mean(0)


@torch.no_grad()
def factor_matrix(rows, inference_dir, data_root, size, device, model, args, vgg):
    """Swap one code at a time for a donor's (another patient), decode, and see
    where the output lands.

    latent matrix  M[f, k]: re-encode the swapped output with the model's own
        encoders; how close is re-encoded code k to the DONOR's (1) rather than
        the recipient's (0)? References are the re-encoded plain reconstructions
        of recipient and donor, so the encoder's own error on generated images
        cancels. Ideal: identity.
    image matrix  M_img[f, a]: the same question in image space, for a = tone
        (CIELAB of non-lesion pixels, CIEDE2000) and texture (grayscale VGG
        Gram); recipient / donor references are their reconstructions.
        Ideal: pig swap -> tone 1, texture 0; texture swap -> tone 0, texture 1.
    Disease donors are diseased patches (so the swap carries real disease).
    """
    lat = {f: {k: [] for k in FACTORS} for f in FACTORS}
    img = {f: {'tone': [], 'texture': []} for f in FACTORS}
    for fi, factor in enumerate(FACTORS):
        pairs = swap_pairs(rows, args, donor_label='1' if factor == 'disease' else None,
                           offset=10 + fi)
        for start in range(0, len(pairs), args.batch_size):
            ti, di = zip(*pairs[start:start + args.batch_size])
            lr = list(load_latents(rows, ti, inference_dir, device))
            ld = load_latents(rows, di, inference_dir, device)
            sw = list(lr)
            sw[fi] = ld[fi]
            y, _ = decode_parts(model, *sw)
            yr, _ = decode_parts(model, *lr)
            yd, _ = decode_parts(model, *ld)
            ey, er, ed = model.encode(y), model.encode(yr), model.encode(yd)
            for k, name in enumerate(FACTORS):
                lat[factor][name] += _toward_donor(ey[k], er[k], ed[k]).tolist()
            keep = skin_mask(rows, ti, data_root, size, device)
            lab = [mk.srgb_to_lab(mk.masked_mean_rgb(v, keep)) for v in (y, yr, yd)]
            a, b = mk.delta_e_2000(lab[0], lab[1]), mk.delta_e_2000(lab[0], lab[2])
            img[factor]['tone'] += (a / np.maximum(a + b, 1e-8)).tolist()
            gy, gr, gd = _gray_gram(vgg, y), _gray_gram(vgg, yr), _gray_gram(vgg, yd)
            a, b = _gram_dist(gy, gr), _gram_dist(gy, gd)
            img[factor]['texture'] += (a / (a + b).clamp_min(1e-8)).cpu().numpy().tolist()
    m = lambda v: float(np.nanmean(v)) if v else NAN
    out = {}
    for f in FACTORS:
        for k in FACTORS:
            out[f'factor_{f}_swap__{k}_code'] = m(lat[f][k])
        for a in ('tone', 'texture'):
            out[f'factor_{f}_swap__{a}_image'] = m(img[f][a])
    diag = [out[f'factor_{f}_swap__{f}_code'] for f in FACTORS]
    off = [out[f'factor_{f}_swap__{k}_code'] for f in FACTORS for k in FACTORS if k != f]
    out['factor_transfer'] = float(np.nanmean(diag))      # ideal 1
    out['factor_leakage'] = float(np.nanmean(off))        # ideal 0
    out['factor_score'] = out['factor_transfer'] - out['factor_leakage']   # ideal 1
    out['factor_image_score'] = float(np.nanmean([
        out['factor_pig_swap__tone_image'] - out['factor_pig_swap__texture_image'],
        out['factor_texture_swap__texture_image'] - out['factor_texture_swap__tone_image']]))
    out['factor_n'] = len(lat['pig']['pig'])
    return out


def plot_factor_matrix(row, path, name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lat = np.array([[row[f'factor_{f}_swap__{k}_code'] for k in FACTORS] for f in FACTORS])
    img = np.array([[row[f'factor_{f}_swap__{a}_image'] for a in ('tone', 'texture')]
                    for f in FACTORS])
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={'width_ratios': [3, 2]})
    for ax, mat, cols, title in ((axes[0], lat, [f'{k} code' for k in FACTORS],
                                  'Re-encoded codes (ideal: identity)'),
                                 (axes[1], img, ['tone', 'texture'], 'Image space')):
        ax.imshow(mat, cmap='viridis', vmin=0, vmax=1)
        ax.set_xticks(range(len(cols)), cols)
        ax.set_yticks(range(len(FACTORS)), [f'{f} swapped' for f in FACTORS])
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                    color='black' if v > .5 else 'white', fontsize=10)
        ax.set_title(title, fontsize=10)
    fig.suptitle(f'{name}: 0 = stays with recipient, 1 = follows donor '
                 f'(factor score {row["factor_score"]:.2f})', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ============================================================================
# Aggregation for one subset of rows
# ============================================================================

def realism(subset, feats, min_n, seed):
    a = np.array([feats['base_diseased'][i] for i in subset if i in feats['base_diseased']])
    h = np.array([feats['input_healthy'][i] for i in subset if i in feats['input_healthy']])
    if len(a) < min_n or len(h) < min_n:
        return NAN, NAN, len(a)
    return mk.frechet_distance(a, h), kernel_inception_distance(a, h, seed=seed), len(a)


def summarize(subset, rows, acc, feats, mean_f, pool_f, args):
    subset = np.asarray(subset, dtype=int)
    labels = np.array([int(rows[i]['label']) for i in subset])
    patients = np.array([rows[i]['patient_id'] for i in subset])
    set_ids = np.array([rows[i]['set_id'] for i in subset])
    h, d = labels == 0, labels == 1

    def nm(key, sel=None):
        v = acc[key][subset if sel is None else subset[sel]]
        return float(np.nanmean(v)) if np.isfinite(v).any() else NAN

    usage_h, usage_d = nm('usage', h), nm('usage', d)
    fid, kid, fid_n = realism(subset, feats, args.min_fid_n, args.seed)
    cons, cons_d, cons_n = pig_consistency(mean_f['pig'][subset], set_ids, labels)
    out = {
        'n': int(subset.size), 'n_healthy': int(h.sum()), 'n_diseased': int(d.sum()),
        'recon_l1_all': nm('recon_l1'),
        'recon_psnr_all': -10 * math.log10(max(nm('recon_mse'), 1e-12)),
        'recon_lpips_all': nm('recon_lpips'),
        'recon_l1_healthy': nm('recon_l1', h), 'recon_l1_diseased': nm('recon_l1', d),
        'base_l1_healthy': nm('base_l1', h),
        'healthy_residual_dependence': nm('base_l1', h) - nm('recon_l1', h),
        'healthy_residual_usage': usage_h, 'diseased_residual_usage': usage_d,
        'residual_selectivity_ratio': usage_d / max(usage_h, 1e-8),
        'healthy_red_shift': nm('red_shift', h), 'diseased_red_shift': nm('red_shift', d),
        'fid_base_vs_healthy': fid, 'kid_base_vs_healthy': kid, 'fid_n': fid_n,
        'pig_consistency_cosine': cons, 'pig_consistency_cosine_diseased': cons_d,
        'pig_consistency_n': cons_n,
    }
    for name in FACTORS:
        out[f'{name}_probe_auc'] = grouped_probe_auc(mean_f[name][subset], labels, patients,
                                                     args.seed)
        out[f'{name}_probe_auc_pooled'] = grouped_probe_auc(pool_f[name][subset], labels,
                                                            patients, args.seed)
    out['pig_leakage_distance'] = abs(out['pig_probe_auc'] - 0.5)
    out['texture_leakage_distance'] = abs(out['texture_probe_auc'] - 0.5)
    return out


# ============================================================================
# Figures (as inference_swap.py) and PCA (as inference_plot_latens.py)
# ============================================================================

def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def choose_targets(rows, n, seed):
    """~half healthy, half diseased targets. Deterministic per seed."""
    rng = random.Random(seed)
    hc = [i for i, r in enumerate(rows) if r['label'] == '0']
    dc = [i for i, r in enumerate(rows) if r['label'] == '1']
    rng.shuffle(hc), rng.shuffle(dc)
    nh = min(n // 2, len(hc))
    return hc[:nh] + dc[:min(n - nh, len(dc))]


def choose_donors(rows, targets, seed, kind):
    """disease donors: diseased, same set if possible (the swap then changes only
    the disease); pig donors: healthy, different patient if possible."""
    rng = random.Random(seed)
    label = '1' if kind == 'disease' else '0'
    pool = [i for i, r in enumerate(rows) if r['label'] == label]
    donors = []
    for t in targets:
        opts = [i for i in pool if i != t]
        if kind == 'disease':
            opts = [i for i in opts if rows[i]['set_id'] == rows[t]['set_id']] or opts
        else:
            opts = [i for i in opts if rows[i]['patient_id'] != rows[t]['patient_id']] or opts
        if not opts:
            raise ValueError(f'no {kind} donor for {rows[t]["image"]}')
        donors.append(rng.choice(opts))
    return donors


def rgb_np(t):
    return t.detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy()


def plot_grid(columns, rows, targets, donors, masks, path, title, separators=(), target_col=0):
    plt = _plt()
    n, ncols = len(targets), len(columns)
    fig, axes = plt.subplots(n, ncols, figsize=(2.8 * ncols, 3.25 * n + 1.5),
                             squeeze=False, facecolor='white')
    fig.subplots_adjust(left=.025, right=.985, top=.91, bottom=.06, wspace=.20, hspace=.48)
    vmax = max([float(np.max(v)) for _, v, typ in columns if typ == 'diff'] + [1e-6])
    last = None
    for i in range(n):
        for j, (heading, values, typ) in enumerate(columns):
            ax = axes[i, j]
            if typ == 'rgb':
                ax.imshow(rgb_np(values[i]))
            else:
                last = ax.imshow(values[i], cmap='inferno', vmin=0, vmax=vmax)
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor('#bbbbbb'), sp.set_linewidth(.6)
            if i == 0:
                ax.set_title(heading, fontsize=9, fontweight='bold', pad=32)
            if j == target_col:
                state = 'DISEASE' if rows[targets[i]]['label'] == '1' else 'HEALTHY'
                ax.annotate(f'#{i + 1} {state}', xy=(.5, 1.035), xycoords='axes fraction',
                            ha='center', va='bottom', fontsize=8, fontweight='bold',
                            color='#aa2525' if state == 'DISEASE' else '#20649c',
                            annotation_clip=False)
                if masks[i] is not None and masks[i].any():
                    ax.contour(masks[i].astype(float), levels=[.5], colors=['yellow'],
                               linewidths=1.2)
            if donors is not None and 'Donor original' in heading:
                state = 'DISEASE' if rows[donors[i]]['label'] == '1' else 'HEALTHY'
                ax.annotate(f'Donor: {state}', xy=(.5, 1.035), xycoords='axes fraction',
                            ha='center', va='bottom', fontsize=8, fontweight='bold',
                            annotation_clip=False)
    bottom = min(ax.get_position().y0 for ax in axes[-1])
    top = max(ax.get_position().y1 for ax in axes[0])
    for bnd in separators:
        xpos = (axes[0, bnd].get_position().x1 + axes[0, bnd + 1].get_position().x0) / 2
        fig.add_artist(plt.Line2D([xpos, xpos], [bottom, top], transform=fig.transFigure,
                                  linewidth=3, color='#222222'))
    fig.suptitle(title, fontsize=13, y=.99)
    if last is not None:
        cb = fig.colorbar(last, ax=axes.ravel().tolist(), orientation='horizontal',
                          fraction=.01, pad=.035)
        cb.set_label('Mean absolute RGB change [0,1]')
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print('    saved', path, flush=True)


@torch.no_grad()
def make_figures(rows, model, epoch, inference_dir, data_root, size, device, args, out):
    rows = [r for r in rows if r['split'] == args.fig_split]
    if not rows:
        print(f'    [figures] no rows in split {args.fig_split}; skipped', flush=True)
        return
    targets = choose_targets(rows, args.fig_n, args.seed)
    dd = choose_donors(rows, targets, args.seed + 1, 'disease')
    pd_ = choose_donors(rows, targets, args.seed + 2, 'pig')
    img = lambda idx: torch.stack([load_rgb(Path(data_root) / rows[i]['image'], size)
                                   for i in idx]).to(device)
    x, dx, px = img(targets), img(dd), img(pd_)
    masks = []
    for i in targets:
        m = load_mask(rows[i], data_root, size)
        masks.append(None if m is None else m[0].numpy() > 0)
    t, p, z = load_latents(rows, targets, inference_dir, device)
    dt, dp, dz = load_latents(rows, dd, inference_dir, device)
    pt, pp, _ = load_latents(rows, pd_, inference_dir, device)
    recon, base = decode_parts(model, t, p, z)
    d_recon, d_base = decode_parts(model, dt, dp, dz)
    sw_d, _ = decode_parts(model, t, p, dz)
    sw_p, _ = decode_parts(model, t, pp, z)
    sw_t, _ = decode_parts(model, pt, p, z)
    diff = lambda a, b: (a - b).abs().mean(1).cpu().numpy()
    sp = args.fig_split
    title = f'{sp.upper()} | epoch {epoch} | baseline = decode without disease residual'
    plot_grid([('Input patch', x, 'rgb'), ('Normal reconstruction', recon, 'rgb'),
               ('Baseline (no disease)', base, 'rgb'),
               ('|Disease effect|', diff(recon, base), 'diff')],
              rows, targets, None, masks, out / f'{sp}_disease_removal.png', title,
              separators=(2,))
    plot_grid([('Recipient original', x, 'rgb'), ('Recipient reconstruction', recon, 'rgb'),
               ('Donor original', dx, 'rgb'), ('Donor disease effect', diff(d_recon, d_base), 'diff'),
               ('Swapped disease', sw_d, 'rgb'), ('|Swap - baseline|', diff(sw_d, base), 'diff')],
              rows, targets, dd, masks, out / f'{sp}_disease_swap.png', title, separators=(1, 3))
    plot_grid([('Recipient original', x, 'rgb'), ('Recipient reconstruction', recon, 'rgb'),
               ('Donor original', px, 'rgb'), ('Swapped pigmentation', sw_p, 'rgb'),
               ('|Pig swap - recon|', diff(sw_p, recon), 'diff')],
              rows, targets, pd_, masks, out / f'{sp}_pigmentation_swap.png', title,
              separators=(1, 2))
    plot_grid([('Recipient original', x, 'rgb'), ('Recipient reconstruction', recon, 'rgb'),
               ('Donor original', px, 'rgb'), ('Swapped texture', sw_t, 'rgb'),
               ('|Tex swap - recon|', diff(sw_t, recon), 'diff')],
              rows, targets, pd_, masks, out / f'{sp}_texture_swap.png', title,
              separators=(1, 2))
    psnr = -10 * torch.log10((recon - x).square().flatten(1).mean(1).clamp_min(1e-10))
    with (out / f'{sp}_swaps_metrics.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['row', 'image', 'label', 'set_id', 'disease_donor',
                    'pigmentation_texture_donor', 'reconstruction_psnr', 'disease_effect_mae',
                    'pigmentation_swap_mae', 'texture_swap_mae'])
        for k, i in enumerate(targets):
            w.writerow([k + 1, rows[i]['image'], rows[i]['label'], rows[i]['set_id'],
                        rows[dd[k]]['image'], rows[pd_[k]]['image'], float(psnr[k]),
                        float(diff(recon, base)[k].mean()), float(diff(sw_p, recon)[k].mean()),
                        float(diff(sw_t, recon)[k].mean())])


def make_pca(rows, mean_f, data_root, size, out, args):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    plt = _plt()
    out.mkdir(parents=True, exist_ok=True)
    # ITA: manifest column if present and valid, else estimated from the image
    ita = np.full(len(rows), NAN)
    for i, r in enumerate(rows):
        if r.get('ita') not in (None, '') and str(r.get('ita_valid', '1')) == '1':
            ita[i] = float(r['ita'])
    missing = np.where(~np.isfinite(ita))[0]
    for start in range(0, len(missing), args.batch_size):
        idx = missing[start:start + args.batch_size]
        x = torch.stack([load_rgb(Path(data_root) / rows[i]['image'], size) for i in idx])
        ita[idx] = mk.ita_degrees(mk.srgb_to_lab(x.mean((2, 3)).numpy()))
    labels = np.array([int(r['label']) for r in rows])
    splits = np.array([r['split'] for r in rows])

    def pca(v):
        red = PCA(n_components=2)
        return red.fit_transform(StandardScaler().fit_transform(v)), red.explained_variance_ratio_

    def scatter(xy, var, path, title, lab=None, val=None):
        fig, ax = plt.subplots(figsize=(8, 6.5))
        if lab is not None:
            for lv, nm, c in ((0, 'Healthy', '#2878b5'), (1, 'Diseased', '#d64b4b')):
                t = lab == lv
                ax.scatter(xy[t, 0], xy[t, 1], s=17, alpha=.6, c=c, linewidths=0,
                           label=f'{nm} (n={t.sum()})')
            ax.legend()
        else:
            sc = ax.scatter(xy[:, 0], xy[:, 1], c=val, cmap='coolwarm', s=18, alpha=.75,
                            linewidths=0)
            fig.colorbar(sc, ax=ax).set_label('ITA (degrees)')
        ax.set_xlabel(f'PC1 ({var[0]*100:.1f}%)'), ax.set_ylabel(f'PC2 ({var[1]*100:.1f}%)')
        ax.set_title(title), ax.grid(alpha=.15)
        fig.tight_layout(), fig.savefig(path, dpi=200), plt.close(fig)

    d_xy, d_var = pca(mean_f['disease'])
    p_xy, p_var = pca(mean_f['pig'])
    t_xy, t_var = pca(mean_f['texture'])
    for s in sorted(set(splits)):
        t = splits == s
        scatter(d_xy[t], d_var, out / f'pca_disease_{s}.png', f'Disease latent PCA - {s}',
                lab=labels[t])
        scatter(p_xy[t], p_var, out / f'pca_pigmentation_{s}.png',
                f'Pigmentation latent PCA - {s}', val=ita[t])
        scatter(p_xy[t], p_var, out / f'pca_pigmentation_by_label_{s}.png',
                f'Pigmentation latent PCA by label (leakage) - {s}', lab=labels[t])
        scatter(t_xy[t], t_var, out / f'pca_texture_by_label_{s}.png',
                f'Texture latent PCA by label (leakage) - {s}', lab=labels[t])
    print(f'    saved PCA plots to {out}', flush=True)


# ============================================================================
# Ranking and reporting
# ============================================================================

CRITERIA = (
    ('Factor score (swap-consistency, transfer - leakage)', 'factor_score', 'max'),
    ('Factor score in image space (tone / texture)', 'factor_image_score', 'max'),
    ('Pigmentation swap RGB tone error', 'pig_swap_rgb_error', 'min'),
    ('Pigmentation swap CIELAB error', 'pig_swap_lab_de2000', 'min'),
    ('Texture swap Gram error', 'tex_swap_gram_error', 'min'),
    ('Texture swap LPIPS error', 'tex_swap_lpips_error', 'min'),
    ('Disease discrimination (disease code)', 'disease_probe_auc', 'max'),
    ('Pigmentation leakage (chance proximity)', 'pig_leakage_distance', 'min'),
    ('Texture leakage (chance proximity)', 'texture_leakage_distance', 'min'),
    ('Residual selectivity (diseased / healthy use)', 'residual_selectivity_ratio', 'max'),
    ('KID diseased baselines vs real healthy', 'kid_base_vs_healthy', 'min'),
    ('FID diseased baselines vs real healthy', 'fid_base_vs_healthy', 'min'),
    ('Reconstruction PSNR', 'recon_psnr_all', 'max'),
)
# computed once over all evaluated rows (no per-split variant)
POOLED_ONLY = {'factor_score', 'factor_image_score', 'pig_swap_rgb_error', 'pig_swap_lab_de2000',
               'tex_swap_gram_error', 'tex_swap_lpips_error'}


def choose(rows, field, direction):
    vals = [r for r in rows if isinstance(r.get(field), (int, float)) and np.isfinite(r[field])]
    if not vals:
        return [], None
    best = (min if direction == 'min' else max)(r[field] for r in vals)
    return [r['name'] for r in vals if abs(r[field] - best) < 1e-10], best


def fmt(v):
    if isinstance(v, float):
        return 'nan' if not np.isfinite(v) else f'{v:.6f}'
    return str(v)


def report(rows, splits, notes, report_split):
    prefix = '' if report_split == 'pooled' else f'{report_split}__'
    lines = ['RUN EVALUATION WITHOUT PAIRED GROUND TRUTH',
             f'Splits: {" + ".join(splits)}; category wins read off: '
             f'{"pooled" if not prefix else report_split.upper() + " only"} '
             '(swap / factor metrics are always pooled).',
             '',
             'Factor analysis: swap one code (texture / pig / disease) for another',
             'patient\'s, decode, re-encode. factor_<F>_swap__<K>_code = how far the',
             're-encoded code K moved to the donor (0 = stayed, 1 = followed). Ideal is',
             'the identity: factor_transfer (diagonal) 1, factor_leakage (off-diagonal) 0.',
             '*_image variants ask the same in image space (CIELAB tone, grayscale Gram).',
             'FID / KID: diseased baselines vs real healthy patches (unpaired, population).',
             'base/recon come from a float decode of the saved latents.', ''] + notes + ['']
    votes = defaultdict(int)
    for title, field, direction in CRITERIA:
        col = field if field in POOLED_ONLY else prefix + field
        winners, value = choose(rows, col, direction)
        lines.append(f'{title}: {", ".join(winners) or "N/A"}  '
                     f'({col}={fmt(value) if value is not None else "nan"})')
        for w in winners:
            votes[w] += 1
    lines += ['', 'CATEGORY WINS (descriptive; categories are correlated):']
    for r in rows:
        votes.setdefault(r['name'], 0)
    lines += [f'  {k}: {v} / {len(CRITERIA)}'
              for k, v in sorted(votes.items(), key=lambda kv: -kv[1])]
    lines += ['', 'ALL METRICS PER RUN:']
    for r in rows:
        lines.append(f'\n{r["name"]}  ({r["inference_dir"]})')
        lines += [f'  {k}: {fmt(v)}' for k, v in r.items() if k not in ('name', 'inference_dir')]
    return lines


def write_csv(path, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, restval='')
        w.writeheader()
        w.writerows(rows)


# ============================================================================
# Main
# ============================================================================

def evaluate_run(name, path, a, device, vgg, lpips, inception, outdir):
    rows, config = read_run(path, a.splits, a.limit)
    data_root = a.data_root or config['data_root']
    size = image_size(config)
    print(f'  {len(rows)} rows, size {size}, data_root {data_root}', flush=True)
    model, epoch = load_decoder(config, device)
    run_out = outdir / name
    run_out.mkdir(parents=True, exist_ok=True)

    print('  reconstruction pass', flush=True)
    acc, feats = main_pass(rows, model, path, data_root, size, device, a, lpips, inception)
    mean_f, pool_f = latent_features(rows, path)
    row = {'name': name, 'inference_dir': str(Path(path).resolve()),
           'checkpoint': config.get('ckpt', ''), 'epoch': epoch}
    row.update(summarize(np.arange(len(rows)), rows, acc, feats, mean_f, pool_f, a))
    for split in a.splits:
        idx = np.array([i for i, r in enumerate(rows) if r['split'] == split])
        if idx.size:
            row.update({f'{split}__{k}': v for k, v in
                        summarize(idx, rows, acc, feats, mean_f, pool_f, a).items()})
    print('  factor analysis (swaps)', flush=True)
    row.update(pigmentation_swap(rows, acc, path, data_root, size, device, model, a))
    row.update(texture_swap(rows, path, data_root, size, device, model, a, vgg, lpips))
    row.update(factor_matrix(rows, path, data_root, size, device, model, a, vgg))
    plot_factor_matrix(row, run_out / 'factor_matrix.png', name)
    if not a.no_figures:
        print('  figures', flush=True)
        make_figures(rows, model, epoch, path, data_root, size, device, a, run_out / 'figures')
    if not a.no_pca:
        print('  pca', flush=True)
        make_pca(rows, mean_f, data_root, size, run_out / 'pca', a)
    (run_out / 'metrics.json').write_text(json.dumps(row, indent=2, default=float))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', action='append', required=True,
                    help='NAME=/path/to/vae_inference_output_dir (repeat to compare runs)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--path_map', action='append', default=[], metavar='OLD=NEW',
                    help='extra prefix rewrite for paths recorded in config.json that no '
                         'longer exist (tried before the built-in /workspace* -> '
                         '/XXXX-31/XXXX-11/XXXX-1/workspace* maps); repeatable')
    ap.add_argument('--data_root', default=None, help='override config.json data_root')
    ap.add_argument('--splits', nargs='+', default=list(SPLITS), choices=['train', 'val', 'test'])
    ap.add_argument('--report_split', default='pooled', choices=['pooled', 'val', 'test'])
    ap.add_argument('--fig_split', default='test', choices=['train', 'val', 'test'])
    ap.add_argument('--fig_n', type=int, default=10, help='rows per swap figure')
    ap.add_argument('--no_figures', action='store_true')
    ap.add_argument('--no_pca', action='store_true')
    ap.add_argument('--lpips_net', default='alex', choices=['alex', 'vgg', 'squeeze'])
    ap.add_argument('--no_lpips', action='store_true')
    ap.add_argument('--no_fid', action='store_true', help='skip FID/KID (no Inception)')
    ap.add_argument('--min_fid_n', type=int, default=50,
                    help='below this many images per population FID/KID are nan')
    ap.add_argument('--swap_pairs', type=int, default=512, help='pairs per swap analysis')
    ap.add_argument('--limit', type=int, default=0, help='rows per split (smoke test); 0 = all')
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--resume', action='store_true',
                    help='reuse <out>/<NAME>/metrics.json for runs already evaluated')
    a = ap.parse_args()
    add_path_maps(a.path_map)

    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    vgg = mk.VGGFeatures(device)
    lpips = None if a.no_lpips else mk.LPIPS(device, a.lpips_net)
    inception = None if a.no_fid else mk.InceptionFeatures(device)
    notes = [f'LPIPS: {lpips.name}' if lpips else 'LPIPS skipped (--no_lpips).',
             f'FID/KID Inception backend: {inception.backend}' if inception
             else 'FID/KID skipped (--no_fid).']
    if inception is not None and inception.backend != 'pytorch_fid':
        notes.append('  [warn] torchvision Inception: FID/KID comparable between these runs only.')

    results = []
    for entry in a.run:
        if '=' not in entry:
            ap.error('--run must be NAME=/path/to/inference_output_dir')
        name, path = entry.split('=', 1)
        cached = outdir / name / 'metrics.json'
        if a.resume and cached.exists():
            print(f'[SKIP] {name}: {cached}', flush=True)
            results.append(json.loads(cached.read_text()))
            continue
        print(f'[EVAL] {name}: {path}', flush=True)
        results.append(evaluate_run(name, path, a, device, vgg, lpips, inception, outdir))

    write_csv(outdir / 'comparison.csv', results)
    lines = report(results, a.splits, notes, a.report_split)
    (outdir / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:lines.index('ALL METRICS PER RUN:')]))
    print(f'Saved {outdir / "comparison.csv"} and {outdir / "summary.txt"}')


if __name__ == '__main__':
    main()
