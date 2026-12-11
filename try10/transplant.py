"""Lesion transplantation for try10.

A real lesion is moved from a diseased donor onto a healthy recipient of the SAME set
(same patient and body part), both already in the training batch.

Transfer (per pixel and colour channel, relative to the donor's own skin bg):

    bg  = smooth estimate of the donor's skin, filled in under the lesion from the skin
          around it (push-pull over an image pyramid; the lesion and a thin ring around
          it are excluded)
    darkening   (donor <= bg, e.g. erythema, pigment):   r = donor / bg
                x' = x * r^alpha                          (multiply, like absorption)
    brightening (donor >  bg, e.g. white scale):         q = (1 - donor) / (1 - bg)
                x' = 1 - (1 - x) * q^alpha                (screen toward white, like an
                                                           opaque scattering layer)

alpha is the donor mask, flipped/rotated like the transfer maps, with feathered edges.
Both rules are ratios <= 1, so x' stays in [0, 1] without clipping: white scale turns
the recipient's skin whitish in proportion to how much it whitened the donor's skin,
instead of multiplying it 2-3x and saturating red and green first (flat yellow).
Darkening keeps the recipient's own pigment underneath; outside alpha the recipient is
untouched. The maps also carry some of the donor's own skin texture from inside the
lesion: blending does not isolate disease texture perfectly (see preview_transplant.py).

Donors and pairs are filtered (transplant_batch):
  - mask coverage in TRANSPLANT_COVERAGE (enough of the donor's own skin to estimate bg)
  - bg must fit the donor's own skin: mean |log donor - log bg| over that skin
    <= MAX_BG_RESID (else the surround is shadow, hair, background or unannotated lesion,
    and every lesion pixel would carry the same error)
  - at most MAX_SAT_FRAC of lesion pixels blown out (a channel >= SAT_LEVEL: no
    information, usually specular glare)
  - donor skin and recipient skin of similar COLOUR: log-chromaticity (log R/G, log B/G
    of the mean skin colour) within MAX_CHROMA_DIFF, which ignores exposure; and
    brightness within a factor MAX_BRIGHT_RATIO. Exposure alone is not a reason to
    reject: the transfer is a ratio, so it adapts the lesion to the recipient's light
    (ITA is not used: within one patient and body part its gaps are mostly exposure,
    10% brighter shifts ITA by 5-13 degrees)
"""
import math

import torch
from torch.nn import functional as F

TRANSPLANT_COVERAGE = (0.05, 0.6)   # donor mask fraction allowed (inclusive)
BG_CELL = 16          # bg is smooth at the scale of BG_CELL px (at 256 px; scaled)
RING = 4              # lesion dilation (px at 256) excluded from the bg estimate
FEATHER = 2.5         # Gaussian sigma (px at 256) of the alpha edge
MAX_CHROMA_DIFF = 0.15   # L2 distance of (log R/G, log B/G), donor skin vs recipient
MAX_BRIGHT_RATIO = 2.0   # brighter / darker mean skin luminance
MAX_BG_RESID = 0.15   # mean |log donor - log bg| on the donor's own skin
MAX_SAT_FRAC = 0.05   # fraction of lesion pixels with a blown channel
SAT_LEVEL = 0.985
EPS = 1e-3


def dihedral(t, k):
    """One of the 8 flips/90-degree rotations of the last two dims (k in 0..7)."""
    t = t.flip(-1) if k >= 4 else t
    return torch.rot90(t, k % 4, dims=(-2, -1))


def _gaussian_blur(t, sigma):
    if sigma <= 0:
        return t
    r = max(1, int(math.ceil(3 * sigma)))
    g = torch.exp(-torch.arange(-r, r + 1, device=t.device, dtype=t.dtype) ** 2
                  / (2 * sigma ** 2))
    g = g / g.sum()
    c = t.shape[1]
    t = F.conv2d(F.pad(t, (r, r, 0, 0), mode='replicate'),
                 g.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(t, (0, 0, r, r), mode='replicate'),
                    g.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def skin_background(lx, keep, cell):
    """Smooth fill of lx (B,C,H,W) from the pixels where keep (B,1,H,W) is 1.

    Push-pull: average the kept pixels over an image pyramid down to 1x1, then go back
    up to the level whose blocks are `cell` px, at each level trusting the local mean
    as much as that block is covered by kept pixels. Holes (the lesion) are filled from
    coarser levels. The result is upsampled bilinearly, so it has no texture finer
    than `cell`."""
    num, den = lx * keep, keep
    pyr = [(num, den)]
    while min(num.shape[-2:]) > 1:
        num, den = F.avg_pool2d(num, 2, ceil_mode=True), F.avg_pool2d(den, 2, ceil_mode=True)
        pyr.append((num, den))
    stop = max(0, min(len(pyr) - 1, int(round(math.log2(max(cell, 1))))))
    est = pyr[-1][0] / pyr[-1][1].clamp(min=1e-6)
    for num, den in reversed(pyr[stop:-1]):
        up = F.interpolate(est, size=num.shape[-2:], mode='bilinear', align_corners=False)
        local = num / den.clamp(min=1e-6)
        w = den.clamp(0, 1)
        est = w * local + (1 - w) * up
    return F.interpolate(est, size=lx.shape[-2:], mode='bilinear', align_corners=False)


def donor_skin(mask):
    """Donor pixels used as its own skin: outside the lesion dilated by RING, (B,1,H,W)."""
    ring = max(1, int(round(RING * mask.shape[-1] / 256)))
    return 1 - F.max_pool2d(mask, 2 * ring + 1, stride=1, padding=ring)


def skin_ita(img, weight):
    """ITA (degrees) of the weighted mean sRGB colour of each image, [B]."""
    w = weight.expand_as(img)
    rgb = (img * w).sum((2, 3)) / w.sum((2, 3)).clamp(min=1e-6)
    lin = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                      [0.2126729, 0.7151522, 0.0721750],
                      [0.0193339, 0.1191920, 0.9503041]], device=img.device, dtype=img.dtype)
    xyz = (lin @ m.T) / torch.tensor([0.95047, 1.0, 1.08883], device=img.device,
                                     dtype=img.dtype)
    f = torch.where(xyz > 0.008856, xyz.clamp(min=1e-12) ** (1 / 3), 7.787 * xyz + 16 / 116)
    lum, b = 116 * f[:, 1] - 16, 200 * (f[:, 1] - f[:, 2])
    return torch.rad2deg(torch.atan2(lum - 50, b))


def skin_colour(img, weight):
    """Weighted mean skin colour of each image as (log R/G, log B/G) [B,2] and log
    luminance [B]. Exposure scales all channels alike, so the first is unaffected."""
    w = weight.expand_as(img)
    rgb = ((img * w).sum((2, 3)) / w.sum((2, 3)).clamp(min=1e-6)).clamp(min=EPS)
    chroma = torch.stack([(rgb[:, 0] / rgb[:, 1]).log(), (rgb[:, 2] / rgb[:, 1]).log()], 1)
    loglum = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]).log()
    return chroma, loglum


def tone_ok(chroma_a, loglum_a, chroma_b, loglum_b):
    """[A,B] bool: skin colours close enough to transplant between."""
    d_chroma = (chroma_a[:, None, :] - chroma_b[None, :, :]).norm(dim=-1)
    d_bright = (loglum_a[:, None] - loglum_b[None, :]).abs()
    return (d_chroma <= MAX_CHROMA_DIFF) & (d_bright <= math.log(MAX_BRIGHT_RATIO))


def lesion_transfer(donor, mask):
    """Lesion change relative to the donor's own skin, split by direction:
    log r (darkening) and log q (brightening), both (B,3,H,W) and <= 0, each zero where
    the other applies. Also returns the donor checks (bg_resid, sat_frac) and the
    colour of the donor's skin (chroma [B,2], loglum, ita)."""
    keep = donor_skin(mask)
    lx = donor.clamp(EPS, 1).log()
    lbg = skin_background(lx, keep, max(1, int(round(BG_CELL * donor.shape[-1] / 256))))
    bg = lbg.exp().clamp(EPS, 1 - EPS)
    d = donor.clamp(EPS, 1 - EPS)
    log_r = (d / bg).log().clamp(max=0)
    log_q = ((1 - d) / (1 - bg)).log().clamp(max=0)
    kp = keep.expand_as(lx)
    resid = ((lx - lbg).abs() * kp).sum((1, 2, 3)) / kp.sum((1, 2, 3)).clamp(min=1)
    blown = (donor >= SAT_LEVEL).any(1, keepdim=True).float()
    sat = (blown * mask).sum((1, 2, 3)) / mask.sum((1, 2, 3)).clamp(min=1)
    chroma, loglum = skin_colour(donor, keep)
    return log_r, log_q, {'bg_resid': resid, 'sat_frac': sat, 'chroma': chroma,
                          'loglum': loglum, 'ita': skin_ita(donor, keep)}


def apply_transfer(x, log_r, log_q, alpha):
    out = x * (alpha * log_r).exp()                  # darkening: multiply
    return 1 - (1 - out) * (alpha * log_q).exp()     # brightening: screen toward white


def blend(recipient, donor, mask, k, transfer=None):
    """Transplant donor's lesion (mask, B,1,H,W in {0,1}) onto recipient, both (B,3,H,W)
    in [0,1], after flip/rotation k (one int per sample). `transfer` = (log_r, log_q)
    from lesion_transfer, if already computed. Returns the blended image, the
    transplanted binary mask and the feathered alpha."""
    if transfer is None:
        log_r, log_q, _ = lesion_transfer(donor, mask)
    else:
        log_r, log_q = transfer
    rot = lambda t: torch.stack([dihedral(t[i], int(k[i])) for i in range(len(k))])
    log_r, log_q, m = rot(log_r), rot(log_q), rot(mask)
    alpha = _gaussian_blur(m, FEATHER * recipient.shape[-1] / 256).clamp(0, 1)
    out = apply_transfer(recipient, log_r, log_q, alpha).clamp(0, 1)
    # pixels the lesion never reaches stay exactly the recipient's
    out = torch.where(alpha > 1e-3, out, recipient)
    return out, m, alpha


def donor_ok(info):
    """Donor checks from lesion_transfer -> bool [B]."""
    return (info['bg_resid'] <= MAX_BG_RESID) & (info['sat_frac'] <= MAX_SAT_FRAC)


def mask_fraction(masks):
    """Per-sample mask coverage; NaN masks (no annotation) give NaN."""
    return masks.flatten(1).mean(1)


@torch.no_grad()
def transplant_batch(x, y, masks, set_ids, ratio, generator=None,
                     coverage=TRANSPLANT_COVERAGE):
    """Pick recipients and same-set donors in one batch and blend.

    Donors: diseased, masked, coverage in `coverage`, passing donor_ok. Recipients:
    healthy patches with at least one such donor of the same set_id in the batch whose
    skin colour passes tone_ok against theirs. round(ratio * number of healthy patches
    in the batch) recipients are drawn from them (fewer if not enough are eligible), so
    the realised rate tracks ratio as closely as the batch allows. Each recipient gets
    a donor drawn uniformly from its eligible donors (a donor may serve several
    recipients) and its own random flip/rotation.

    Returns None if nothing can be transplanted, else a dict with recipient / donor
    indices, the blended images, the transplanted masks, alpha and the realised rate.
    """
    yc, sc = y.detach().cpu(), set_ids.detach().cpu()
    frac = mask_fraction(masks).detach().cpu()
    lo, hi = coverage
    healthy = yc <= 0.5
    same = sc[:, None] == sc[None, :]
    by_cov = (yc > 0.5) & torch.isfinite(frac) & (frac >= lo) & (frac <= hi)
    useful = by_cov & (same & healthy[:, None]).any(0)      # has a healthy set-mate
    n_healthy = int(healthy.sum())
    n_target = int(round(ratio * n_healthy))
    if n_target == 0 or not useful.any():
        return None
    dev = x.device
    di = useful.nonzero(as_tuple=True)[0]
    hi_ = healthy.nonzero(as_tuple=True)[0]
    mk = torch.nan_to_num(masks[di.to(dev)], nan=0.0)
    log_r, log_q, info = lesion_transfer(x[di.to(dev)], mk)
    good = donor_ok(info).cpu()
    xh = x[hi_.to(dev)]
    ch_h, ll_h = skin_colour(xh, torch.ones_like(xh[:, :1]))
    tone = tone_ok(ch_h, ll_h, info['chroma'], info['loglum']).cpu()
    cand = same[hi_][:, di] & good[None, :] & tone                  # [healthy, donor]
    rows = cand.any(1).nonzero(as_tuple=True)[0]
    n = min(n_target, len(rows))
    if n == 0:
        return None
    pick = rows[torch.randperm(len(rows), generator=generator)[:n]]
    dj = torch.multinomial(cand[pick].float(), 1, generator=generator).squeeze(1)
    k = torch.randint(8, (n,), generator=generator)
    rec_d, dj_d = hi_[pick].to(dev), dj.to(dev)
    image, m, alpha = blend(x[rec_d], None, mk[dj_d], k,
                            transfer=(log_r[dj_d], log_q[dj_d]))
    return {'recipient': rec_d, 'donor': di[dj].to(dev), 'k': k, 'image': image,
            'mask': m, 'alpha': alpha, 'rate': n / max(n_healthy, 1),
            'n_eligible': len(rows), 'n_donors': int(useful.sum()),
            'n_donors_ok': int(good.sum())}
