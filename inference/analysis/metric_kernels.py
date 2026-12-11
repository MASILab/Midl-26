#!/usr/bin/env python3
"""Metric primitives for compare_runs.py.

Everything here operates on decoded 8-bit PNG tensors in [0, 1], shape (N, 3, H, W),
and on binary lesion masks of shape (N, 1, H, W). Nothing in this module touches a
model: the only model use in the comparison is the decode-only pigmentation swap,
which lives in compare_runs.py.

Note on quantisation: inputs come from saved PNGs, so all pixel metrics are computed
on 8-bit quantised images, not on the float tensors the model produced in-graph.
Differences against in-graph values are on the order of 1/255.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# Masked reductions
# ----------------------------------------------------------------------------

def masked_mean(values, mask, eps=1e-8):
    """Mean of `values` (N,1,H,W) or (N,C,H,W) weighted by `mask` (N,1,H,W).

    Returns (N,) with NaN where the mask selects no pixel at all, so that an
    empty mask is never silently reported as zero error.
    """
    if values.ndim == 4 and values.shape[1] > 1:
        values = values.mean(dim=1, keepdim=True)
    weight = mask.sum(dim=(1, 2, 3))
    total = (values * mask).sum(dim=(1, 2, 3))
    out = total / weight.clamp_min(eps)
    return torch.where(weight > 0, out, torch.full_like(out, float('nan')))


def l1_maps(a, b):
    """Per-pixel mean-over-channels |a - b|, shape (N,1,H,W)."""
    return (a - b).abs().mean(dim=1, keepdim=True)


# ----------------------------------------------------------------------------
# VGG16 features: shared by the Gram-matrix distance
# ----------------------------------------------------------------------------

# relu1_2, relu2_2, relu3_3 of torchvision's vgg16 features.
VGG16_SLICES = ((0, 4), (4, 9), (9, 16))
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class VGGFeatures(torch.nn.Module):
    """Frozen VGG16 relu1_2 / relu2_2 / relu3_3 feature extractor."""

    def __init__(self, device):
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16
        features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features.eval()
        self.blocks = torch.nn.ModuleList(
            torch.nn.Sequential(*[features[i] for i in range(lo, hi)])
            for lo, hi in VGG16_SLICES)
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer('mean', torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1))
        self.to(device)

    @torch.no_grad()
    def forward(self, x):
        h = (x - self.mean) / self.std
        out = []
        for block in self.blocks:
            h = block(h)
            out.append(h)
        return out


def _gram(features, mask):
    """Mask-weighted Gram matrix.

    features: (N, C, h, w); mask: (N, 1, h, w) with values in [0, 1], or None for
    the whole image. Normalised by C and by the number of selected positions so
    that Gram entries are comparable between the inside-lesion and whole-image
    variants and across lesion sizes.
    """
    n, c, h, w = features.shape
    if mask is None:
        weight = torch.full((n, 1, 1), float(h * w), device=features.device)
        flat = features.reshape(n, c, h * w)
    else:
        weight = mask.sum(dim=(1, 2, 3)).view(n, 1, 1)
        flat = (features * mask).reshape(n, c, h * w)
    gram = flat @ flat.transpose(1, 2)
    return gram / (c * weight.clamp_min(1e-8))


@torch.no_grad()
def gram_distance(vgg, a, b, mask=None):
    """Mean over layers of the Frobenius distance between mask-weighted Grams.

    Returns (N,). NaN for rows whose mask selects no pixel.
    """
    fa, fb = vgg(a), vgg(b)
    per_layer = []
    for xa, xb in zip(fa, fb):
        if mask is None:
            m = None
        else:
            m = F.interpolate(mask, size=xa.shape[-2:], mode='area')
        ga, gb = _gram(xa, m), _gram(xb, m)
        per_layer.append((ga - gb).pow(2).sum(dim=(1, 2)).sqrt())
    out = torch.stack(per_layer, dim=0).mean(dim=0)
    if mask is not None:
        empty = mask.sum(dim=(1, 2, 3)) <= 0
        out = torch.where(empty, torch.full_like(out, float('nan')), out)
    return out


# ----------------------------------------------------------------------------
# LPIPS
# ----------------------------------------------------------------------------

class LPIPS:
    """Canonical LPIPS with a spatial output map, so it can be masked.

    `lpips` must be installed. The spatial map is bilinearly resized to the input
    resolution before masking, which is what lpips(spatial=True) already does for
    its own output, so inside-lesion LPIPS is a mask-weighted mean of the same
    per-pixel distances the scalar LPIPS averages uniformly.
    """

    def __init__(self, device, net='alex'):
        import lpips as lpips_lib
        self.net = lpips_lib.LPIPS(net=net, spatial=True).to(device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.name = net

    @torch.no_grad()
    def maps(self, a, b):
        """Per-pixel LPIPS, shape (N,1,H,W). Inputs in [0,1], rescaled to [-1,1]."""
        d = self.net(a * 2 - 1, b * 2 - 1)
        if d.shape[-2:] != a.shape[-2:]:
            d = F.interpolate(d, size=a.shape[-2:], mode='bilinear', align_corners=False)
        return d


# ----------------------------------------------------------------------------
# DICE on the input/output difference
# ----------------------------------------------------------------------------

def otsu_threshold(values):
    """Otsu threshold of a 1-D float array, via a 256-bin histogram.

    Returns NaN for a degenerate (constant or empty) input, so the caller can
    report an undefined DICE rather than an arbitrary one.
    """
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float('nan')
    lo, hi = float(values.min()), float(values.max())
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return float('nan')
    hist, edges = np.histogram(values, bins=256, range=(lo, hi))
    hist = hist.astype(np.float64)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    s0 = np.cumsum(hist * centers)
    s1 = s0[-1] - s0
    valid = (w0 > 0) & (w1 > 0)
    if not valid.any():
        return float('nan')
    m0 = np.where(valid, s0 / np.maximum(w0, 1e-12), 0.0)
    m1 = np.where(valid, s1 / np.maximum(w1, 1e-12), 0.0)
    between = np.where(valid, w0 * w1 * (m0 - m1) ** 2, -np.inf)
    return float(centers[int(np.argmax(between))])


def dice_per_image(diff_maps, masks):
    """Per-image DICE between Otsu-thresholded |input - base| and the lesion mask.

    diff_maps: (N,1,H,W) float; masks: (N,1,H,W) binary. Returns (threshold, dice)
    as numpy arrays of shape (N,); both NaN where the mask is empty or the
    difference map is degenerate.
    """
    diff = diff_maps.squeeze(1).detach().cpu().numpy()
    gt = masks.squeeze(1).detach().cpu().numpy() > 0.5
    thresholds = np.full(len(diff), np.nan, dtype=np.float64)
    scores = np.full(len(diff), np.nan, dtype=np.float64)
    for i in range(len(diff)):
        if not gt[i].any():
            continue
        t = otsu_threshold(diff[i].ravel())
        if not np.isfinite(t):
            continue
        pred = diff[i] > t
        denom = pred.sum() + gt[i].sum()
        thresholds[i] = t
        scores[i] = (2.0 * np.logical_and(pred, gt[i]).sum() / denom) if denom else np.nan
    return thresholds, scores


# ----------------------------------------------------------------------------
# CIELAB and tone
# ----------------------------------------------------------------------------

_SRGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                         [0.2126729, 0.7151522, 0.0721750],
                         [0.0193339, 0.1191920, 0.9503041]])
_D65 = np.array([0.95047, 1.00000, 1.08883])


def srgb_to_lab(rgb):
    """sRGB in [0,1] -> CIELAB (D65). Accepts (..., 3), returns (..., 3)."""
    rgb = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = linear @ _SRGB_TO_XYZ.T / _D65
    eps, kappa = 216.0 / 24389.0, 24389.0 / 27.0
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16.0) / 116.0)
    fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]
    return np.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], axis=-1)


def delta_e_2000(lab1, lab2):
    """CIEDE2000 colour difference between two (..., 3) CIELAB arrays."""
    lab1 = np.asarray(lab1, dtype=np.float64)
    lab2 = np.asarray(lab2, dtype=np.float64)
    l1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    l2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    cbar = (c1 + c2) / 2
    g = 0.5 * (1 - np.sqrt(cbar ** 7 / (cbar ** 7 + 25.0 ** 7 + 1e-30)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    dlp = l2 - l1
    dcp = c2p - c1p
    prod = c1p * c2p
    dhp = h2p - h1p
    dhp = np.where(dhp > 180, dhp - 360, np.where(dhp < -180, dhp + 360, dhp))
    dhp = np.where(prod == 0, 0.0, dhp)
    dHp = 2 * np.sqrt(prod) * np.sin(np.radians(dhp) / 2)
    lbar = (l1 + l2) / 2
    cbarp = (c1p + c2p) / 2
    hsum = h1p + h2p
    hbarp = np.where(prod == 0, hsum,
                     np.where(np.abs(h1p - h2p) <= 180, hsum / 2,
                              np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2)))
    t = (1 - 0.17 * np.cos(np.radians(hbarp - 30))
         + 0.24 * np.cos(np.radians(2 * hbarp))
         + 0.32 * np.cos(np.radians(3 * hbarp + 6))
         - 0.20 * np.cos(np.radians(4 * hbarp - 63)))
    dtheta = 30 * np.exp(-(((hbarp - 275) / 25) ** 2))
    rc = 2 * np.sqrt(cbarp ** 7 / (cbarp ** 7 + 25.0 ** 7 + 1e-30))
    sl = 1 + (0.015 * (lbar - 50) ** 2) / np.sqrt(20 + (lbar - 50) ** 2)
    sc = 1 + 0.045 * cbarp
    sh = 1 + 0.015 * cbarp * t
    rt = -np.sin(np.radians(2 * dtheta)) * rc
    return np.sqrt((dlp / sl) ** 2 + (dcp / sc) ** 2 + (dHp / sh) ** 2
                   + rt * (dcp / sc) * (dHp / sh))


def ita_degrees(lab):
    """Individual Typology Angle in degrees from a (..., 3) CIELAB array."""
    lab = np.asarray(lab, dtype=np.float64)
    return np.degrees(np.arctan2(lab[..., 0] - 50.0, lab[..., 2] + 1e-12))


def masked_mean_rgb(images, mask):
    """Mask-weighted mean RGB per image. images (N,3,H,W), mask (N,1,H,W) or None.

    Returns (N,3) numpy; rows with an empty mask are NaN.
    """
    if mask is None:
        return images.mean(dim=(2, 3)).detach().cpu().numpy().astype(np.float64)
    weight = mask.sum(dim=(1, 2, 3))
    total = (images * mask).sum(dim=(2, 3))
    out = total / weight.clamp_min(1e-8).unsqueeze(1)
    out = torch.where((weight > 0).unsqueeze(1), out, torch.full_like(out, float('nan')))
    return out.detach().cpu().numpy().astype(np.float64)


# ----------------------------------------------------------------------------
# FID
# ----------------------------------------------------------------------------

class InceptionFeatures:
    """2048-d pool3 Inception features for FID.

    Prefers pytorch_fid's InceptionV3 (the canonical FID weights, so numbers are
    comparable to published FIDs). Falls back to torchvision's inception_v3 with a
    loud note, in which case values are only comparable between runs scored here.
    """

    def __init__(self, device):
        self.device = device
        self.backend = 'pytorch_fid'
        try:
            from pytorch_fid.inception import InceptionV3
            self.model = InceptionV3([3]).to(device).eval()
            self._mode = 'fid'
        except Exception:
            from torchvision.models import Inception_V3_Weights, inception_v3
            net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1,
                               aux_logits=True, init_weights=False)
            net.fc = torch.nn.Identity()
            self.model = net.to(device).eval()
            self._mode = 'torchvision'
            self.backend = 'torchvision'
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, images):
        """images (N,3,H,W) in [0,1] -> (N,2048) numpy float64."""
        x = F.interpolate(images, size=(299, 299), mode='bilinear', align_corners=False)
        if self._mode == 'fid':
            feats = self.model(x)[0].squeeze(-1).squeeze(-1)
        else:
            x = (x - torch.tensor(_IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)) / \
                torch.tensor(_IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
            feats = self.model(x)
        return feats.detach().cpu().numpy().astype(np.float64)


def frechet_distance(feats_a, feats_b):
    """Frechet distance between two feature sets, each (N, D).

    Returns NaN when either set has fewer than two samples, since the covariance
    is then undefined. FID is biased upward at small N; the caller reports N.
    """
    if len(feats_a) < 2 or len(feats_b) < 2:
        return float('nan')
    from scipy import linalg
    mu_a, mu_b = feats_a.mean(0), feats_b.mean(0)
    sigma_a = np.cov(feats_a, rowvar=False)
    sigma_b = np.cov(feats_b, rowvar=False)
    def sqrtm(matrix):
        # scipy >= 1.18 dropped the `disp` keyword and always returns the matrix.
        try:
            out = linalg.sqrtm(matrix, disp=False)
        except TypeError:
            out = linalg.sqrtm(matrix)
        return out[0] if isinstance(out, tuple) else out

    covmean = sqrtm(sigma_a.dot(sigma_b))
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma_a.shape[0]) * 1e-6
        covmean = sqrtm((sigma_a + offset).dot(sigma_b + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu_a - mu_b
    return float(diff.dot(diff) + np.trace(sigma_a) + np.trace(sigma_b) - 2 * np.trace(covmean))


# ----------------------------------------------------------------------------
# GMSD (Gradient Magnitude Similarity Deviation, Xue et al. 2014)
# ----------------------------------------------------------------------------

# Prewitt 3x3, as in the reference MATLAB implementation (dx = [1 0 -1]/3 rows).
_PREWITT_X = torch.tensor([[1.0, 0.0, -1.0],
                           [1.0, 0.0, -1.0],
                           [1.0, 0.0, -1.0]]) / 3.0
_RGB_TO_Y = (0.299, 0.587, 0.114)
# c = 170 on the authors' [0, 255] scale, carried to [0, 1] (170 / 255^2).
GMSD_C = 170.0 / (255.0 ** 2)


def _luminance(x):
    w = torch.tensor(_RGB_TO_Y, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x * w).sum(dim=1, keepdim=True) if x.shape[1] == 3 else x


def _gradient_magnitude(y):
    kx = _PREWITT_X.to(device=y.device, dtype=y.dtype).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(y, kx, padding=1)
    gy = F.conv2d(y, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-12)


@torch.no_grad()
def gmsd(a, b, mask=None):
    """Gradient Magnitude Similarity Deviation between a and b, shape (N,).

    Follows Xue et al. 2014: luminance, a 2x2 average prefilter with stride 2,
    Prewitt gradient magnitudes, the gradient magnitude similarity map
    GMS = (2 g_a g_b + c) / (g_a^2 + g_b^2 + c), and finally the standard
    deviation of that map. Lower is better (0 = identical gradient structure).

    With `mask` (N,1,H,W) the deviation is taken over the masked region only:
    the mask is area-downsampled with the images, used as a weight, and rows
    whose mask selects nothing come back NaN. The whole-image variant (mask=None)
    is the canonical GMSD.
    """
    ya = F.avg_pool2d(_luminance(a), 2, 2)
    yb = F.avg_pool2d(_luminance(b), 2, 2)
    ga, gb = _gradient_magnitude(ya), _gradient_magnitude(yb)
    gms = (2 * ga * gb + GMSD_C) / (ga * ga + gb * gb + GMSD_C)
    if mask is None:
        return gms.flatten(1).std(dim=1, unbiased=False)
    w = F.avg_pool2d(mask, 2, 2)
    total = w.sum(dim=(1, 2, 3))
    mu = (gms * w).sum(dim=(1, 2, 3)) / total.clamp_min(1e-8)
    var = ((gms - mu.view(-1, 1, 1, 1)) ** 2 * w).sum(dim=(1, 2, 3)) / total.clamp_min(1e-8)
    out = var.clamp_min(0).sqrt()
    return torch.where(total > 0, out, torch.full_like(out, float('nan')))


# ----------------------------------------------------------------------------
# Modified Hausdorff Distance on Otsu-thresholded edge maps
# ----------------------------------------------------------------------------

@torch.no_grad()
def otsu_edge_maps(images):
    """Binary edge maps, shape (N,H,W) bool numpy.

    Prewitt gradient magnitude of the luminance (the same operator GMSD uses, at
    full resolution), thresholded per image with Otsu. A degenerate image (flat
    gradient) yields an all-False map, which the MHD below reports as NaN rather
    than as a distance.
    """
    grad = _gradient_magnitude(_luminance(images)).squeeze(1).detach().cpu().numpy()
    out = np.zeros(grad.shape, dtype=bool)
    for i in range(len(grad)):
        t = otsu_threshold(grad[i].ravel())
        if np.isfinite(t):
            out[i] = grad[i] > t
    return out


def modified_hausdorff(pred, gt):
    """Modified Hausdorff Distance (Dubuisson & Jain 1994) between two point sets.

    pred, gt: (H,W) boolean masks of the two point sets. Returns
        max( mean_{p in pred} min_{g in gt} d(p,g),
             mean_{g in gt} min_{p in pred} d(g,p) )
    in pixels, using an exact Euclidean distance transform. NaN when either set
    is empty, since the distance is then undefined.
    """
    if not pred.any() or not gt.any():
        return float('nan')
    from scipy import ndimage
    d_to_gt = ndimage.distance_transform_edt(~gt)
    d_to_pred = ndimage.distance_transform_edt(~pred)
    return float(max(d_to_gt[pred].mean(), d_to_pred[gt].mean()))


def mhd_per_image(a, b, masks):
    """MHD between the Otsu edge maps of `a` and `b`, inside and outside the mask.

    a, b: (N,3,H,W) in [0,1]; masks: (N,1,H,W) binary. The edge maps are extracted
    on the whole image and then restricted to each region, so the inside score
    compares lesion-region edge structure and the outside score compares the
    surrounding skin. Returns (inside, outside) numpy arrays of shape (N,), NaN
    where a region holds no edge pixel in one of the two images.
    """
    ea, eb = otsu_edge_maps(a), otsu_edge_maps(b)
    inside_mask = masks.squeeze(1).detach().cpu().numpy() > 0.5
    inside = np.full(len(ea), np.nan, dtype=np.float64)
    outside = np.full(len(ea), np.nan, dtype=np.float64)
    for i in range(len(ea)):
        region = inside_mask[i]
        inside[i] = modified_hausdorff(ea[i] & region, eb[i] & region)
        outside[i] = modified_hausdorff(ea[i] & ~region, eb[i] & ~region)
    return inside, outside
