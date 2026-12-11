"""Shared pieces of the quality-controlled augmentation experiment (see README.md).

Image measures (all on 256 x 256 sRGB patches in [0, 1], CIELAB via aug_pipeline/generate.lab):
  healthy region  pixels outside the lesion mask (the whole patch if the mask is empty, absent
                  or covers the whole patch)
  hita            ITA (deg) of the healthy region's mean L*, b*
  ssim_s          SSIM structure term s = (cov + C3) / (sd_x sd_y + C3) on L*/100, 11 x 11
                  Gaussian window (sigma 1.5), C3 = (0.03)^2 / 2, mean over the healthy region
                  (luminance- and contrast-free, so a pigmentation change alone keeps it high)
  texture         mean Sobel gradient magnitude of L*/100 over the healthy region
  coverage        mask fraction of the patch
  contrast        mean CIELAB Delta E76 inside the mask between the image and its
                  pseudo-healthy reconstruction (try9 decoder's base B, before the residual)
  vis_dice        Dice between try9's lesion gate on the image, sigmoid(gate_logit) > 0.5,
                  and the mask
  resid           mean |residual| of try9's decoder on the image (gated disease residual)
try9 measures re-encode the image: E(x) -> D(..., return_parts=True). The same function
measures real patches, no-swap reconstructions and candidates.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / 'aug_pipeline'))
from generate import lab, load, load_model                    # noqa: E402,F401
from plan import CUT, allocate, patient_groups                # noqa: E402,F401

MODES = {'1': ('pig', 'tex', 'dis'), '0': ('pig', 'tex')}     # eligible swap types per label


def load_mask(path, size=256):
    """Bool (H, W) mask, or None for no mask."""
    return None if not path else load(path, size)[0] > 0.5


def healthy(mask, shape):
    if mask is None or mask.all() or not mask.any():
        return torch.ones(shape, dtype=torch.bool)
    return ~mask


def _gauss(n=11, s=1.5):
    g = torch.exp(-(torch.arange(n) - n // 2).float() ** 2 / (2 * s * s))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


_G = _gauss()
_SX = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])[None, None] / 8
_SY = _SX.transpose(2, 3)


def ssim_map(a, b):
    """SSIM structure term map of two (H, W) maps in [0, 1]."""
    a, b = a[None, None], b[None, None]
    f = lambda z: F.conv2d(z, _G, padding=5)
    ma, mb = f(a), f(b)
    va, vb = (f(a * a) - ma ** 2).clamp(min=0), (f(b * b) - mb ** 2).clamp(min=0)
    cov = f(a * b) - ma * mb
    c3 = 0.03 ** 2 / 2
    return ((cov + c3) / (va.sqrt() * vb.sqrt() + c3))[0, 0]


def measures(x, mask, base=None, gate=None, resid=None, ref=None):
    """Dict of measures of image x (3, H, W, CPU). base / gate / resid: try9 parts of x
    (from analyse); ref: the image whose texture / pigmentation should be preserved."""
    L, A, B = lab(x)
    h = healthy(mask, L.shape)
    out = {'hita': math.degrees(math.atan2(float(L[h].mean()) - 50, float(B[h].mean())))}
    l1 = (L / 100)[None, None]
    gm = (F.conv2d(l1, _SX, padding=1) ** 2 + F.conv2d(l1, _SY, padding=1) ** 2).sqrt()[0, 0]
    out['texture'] = float(gm[h].mean())
    has = mask is not None and bool(mask.any())
    out['coverage'] = float(mask.float().mean()) if has else 0.0
    if base is not None and has:
        Lb, Ab, Bb = lab(base)
        out['contrast'] = float(((L - Lb) ** 2 + (A - Ab) ** 2 + (B - Bb) ** 2).sqrt()[mask].mean())
    if gate is not None and has:
        g = gate > 0.5
        out['vis_dice'] = float(2 * (g & mask).sum() / (g.sum() + mask.sum()))
    if resid is not None:
        out['resid'] = float(resid.abs().mean())
    if ref is not None:
        Lr, _, Br = lab(ref)
        out['ssim_s'] = float(ssim_map(L / 100, Lr / 100)[h].mean())
        out['ita_diff'] = abs(out['hita'] - math.degrees(math.atan2(float(Lr[h].mean()) - 50,
                                                                    float(Br[h].mean()))))
    return out


@torch.no_grad()
def analyse(model, x, device):
    """try9 parts of a batch x (N, 3, H, W): pseudo-healthy base, gate prob, residual (CPU)."""
    t, p, z = model.encode(x.to(device))
    _, base, gate_logit, _, resid = model.decode(t, p, z, return_parts=True)
    return base.clamp(0, 1).cpu(), torch.sigmoid(gate_logit)[:, 0].cpu(), resid.cpu()


@torch.no_grad()
def reconstruct(model, x, device):
    t, p, z = model.encode(x.to(device))
    return model.decode(t, p, z).clamp(0, 1).cpu()


def train_cells(metadata, frac):
    """Training rows with 'group', the cells {(g, y): rows} and balanced_anylabel's additions."""
    import csv
    train = [r for r in csv.DictReader(open(metadata, newline='')) if r['split'] == 'train']
    group = patient_groups(train)
    cells = {}
    for r in train:
        r['group'] = group[r['patient_id']]
        cells.setdefault((r['group'], r['label']), []).append(r)
    counts = {k: len(v) for k, v in cells.items()}
    extra, _ = allocate(counts, round(frac * len(train)))
    return train, cells, extra


def latent_filter(latent_names):
    """plan.py's donor restriction: only images with an SCCI latent (all methods alike)."""
    if not latent_names:
        return lambda r: True
    lines = open(latent_names).read().splitlines()
    last = max((i for i, l in enumerate(lines) if l.startswith('#')), default=-1)
    have = {l.split('.')[0] for l in lines[last + 1:] if l.strip()}
    return lambda r: r['image'].split('.')[0] in have


def quintile_edges(values):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    return np.quantile(v, [0.2, 0.4, 0.6, 0.8])


def bin_of(edges, v):
    return int(np.searchsorted(edges, v, side='right'))
