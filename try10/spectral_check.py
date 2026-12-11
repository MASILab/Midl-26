"""Spectral check: which spatial frequencies the disease code carries, on a few patches.

Sample data: pixel-aligned (lesion, healthy reference) pairs cropped from the removal
figures in inference/figures/removal_examples*/ (hands patches with a pasted lesion;
panel 1 = input, panel 2 = clean reference). The cyan contour is filled in and each
panel is resampled to 256 x 256.

Everything is measured on the LESION SIGNAL as a log ratio, D = log(x) - log(x_ref)
(a lesion multiplies the skin under it, as transplant.py models it), split into
  luminance  mean of the three log channels  -> lesion texture lives here
  colour     log R - log G and (log R + log G)/2 - log B   -> redness lives here
Bands are radial spatial frequency in cycles per 256-px patch. 16 is the finest a
32 x 32 disease map can hold after bilinear upsampling (--dis_up bilinear).

Part A (data)       share of the lesion signal per band, luminance vs colour.
Part B (capacity)   can the disease path draw it? A free code z per image (an ideal
                    encoder) is fitted with try10's disease head on h = features of the
                    healthy reference, for --dis_up bilinear (2 and 8 channels) and
                    learned (8 channels). Reported per band: share of D reproduced, and
                    for a SWAP (image A's z on image B's skin) the correlation between
                    the lesion that appears on B and A's own lesion: 1 = A's lesion came
                    along in that band, 0 = it did not.
Part C (--ckpt)     the same questions for trained checkpoints: what the base removes,
                    what the residual carries, what a disease swap carries.

python spectral_check.py --out DIR [--ckpt NAME=PATH ...] [--skip_capacity]
"""
import argparse
import importlib.util
import inspect
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REPO = Path(__file__).resolve().parent.parent
BANDS = [(0, 4), (4, 16), (16, 32), (32, 64), (64, 129)]
BAND_NAMES = [f'{lo}-{min(hi, 128)}' for lo, hi in BANDS]
FINE = [i for i, (lo, _) in enumerate(BANDS) if lo >= 16]     # >= 16 cycles/patch
COARSE = [i for i, (lo, _) in enumerate(BANDS) if lo < 16]
EPS = 1.0 / 255


# ------------------------------------------------------------------------- data
def _runs(v, min_len):
    out, start = [], None
    for i, on in enumerate(list(v) + [False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    return out


def _fill(img, hole, sigma=4.0, iters=6):
    """Fill `hole` pixels from the valid ones around them (normalized Gaussian blur)."""
    k = int(3 * sigma) * 2 + 1
    g = torch.exp(-((torch.arange(k) - k // 2) ** 2) / (2 * sigma ** 2))
    g = (g / g.sum())
    def blur(t):                                   # separable, replicate-padded
        c = t.shape[1]
        t = F.conv2d(F.pad(t, (k // 2, k // 2, 0, 0), mode='replicate'),
                     g.view(1, 1, 1, k).repeat(c, 1, 1, 1), groups=c)
        return F.conv2d(F.pad(t, (0, 0, k // 2, k // 2), mode='replicate'),
                        g.view(1, 1, k, 1).repeat(c, 1, 1, 1), groups=c)
    valid = (~hole).float()
    out = img.clone()
    for _ in range(iters):
        num, den = blur(out * valid), blur(valid)
        out = torch.where(hole, num / den.clamp(min=1e-6), img)
        valid = torch.maximum(valid, (den > 0.3).float())
    return out


def load_dataset(root, n, split, seed, size=256):
    """n lesion patches (label 1, mask covering 3-70%) from <root>/XXXX-34:
    (images, masks, references or None, healthy patches of the same split or None)."""
    import csv
    from PIL import Image
    root = Path(root)
    with (root / 'XXXX-34').open(newline='', encoding='utf-8-sig') as f:
        allrows = [r for r in csv.DictReader(f) if r.get('split') == split]
    rows = [r for r in allrows if r.get('label') == '1' and r.get('mask')]
    healthy = [r for r in allrows if r.get('label') == '0']
    rng = np.random.default_rng(seed)
    rng.shuffle(rows)
    rng.shuffle(healthy)
    def rgb(p):
        with Image.open(p) as im:
            return torch.from_numpy(np.asarray(im.convert('RGB').resize(
                (size, size), Image.Resampling.BICUBIC)).astype(np.float32) / 255).permute(2, 0, 1)
    xs, ms, refs = [], [], []
    for r in rows:
        mp = root / r['mask']
        if not mp.is_file():
            continue
        with Image.open(mp) as im:
            m = torch.from_numpy(np.asarray(im.convert('L').resize(
                (size, size), Image.Resampling.NEAREST)) > 127).float()[None]
        if not 0.03 <= m.mean() <= 0.7:
            continue
        ref = root / r.get('healthy_reference', '') if r.get('healthy_reference') else None
        xs.append(rgb(root / r['image']))
        ms.append(m)
        refs.append(rgb(ref) if ref is not None and ref.is_file() else None)
        if len(xs) == n:
            break
    if not xs:
        raise SystemExit(f'{root}: no {split} lesion patches with a mask covering 3-70%')
    ref = torch.stack(refs) if all(r is not None for r in refs) else None
    hx = [rgb(root / r['image']) for r in healthy[:len(xs)] if (root / r['image']).is_file()]
    hx = torch.stack(hx) if len(hx) == len(xs) else None
    return torch.stack(xs), torch.stack(ms), ref, hx


def mask_from_signal(D):
    """Lesion masks for the figure pairs (no mask files): where |D| is large."""
    s = D.abs().sum(1, keepdim=True)
    s = F.avg_pool2d(s, 9, 1, 4, count_include_pad=False)
    return (s > 0.35 * s.amax((2, 3), keepdim=True)).float()


def load_pairs(dirs, size=256):
    """(input, reference, ours or None, name) panels from the removal-example figures."""
    from PIL import Image
    pairs = []
    for d in dirs:
        for png in sorted(Path(d).glob('*.png')):
            a = np.asarray(Image.open(png).convert('RGB')).astype(np.float32) / 255
            H, W = a.shape[:2]
            nonwhite = (a < 0.94).any(-1)
            cols = _runs(nonwhite[H // 4: 3 * H // 4].mean(0) > 0.5, int(0.12 * W))
            if len(cols) < 2:
                continue
            c0, c1 = cols[0]
            rows = _runs(nonwhite[:, c0:c1].mean(1) > 0.9, int(0.3 * H))
            if not rows:
                continue
            r0, r1 = max(rows, key=lambda r: r[1] - r[0])
            w = min(c1 - c0 for c0, c1 in cols[:3])
            panels = [torch.from_numpy(a[r0:r1, c0:c0 + w]).permute(2, 0, 1)[None]
                      for c0, _ in cols[:3]]
            cyan = [((p[:, 2] - p[:, 0] > 0.2) & (p[:, 1] - p[:, 0] > 0.2))[:, None]
                    for p in panels]
            hole = torch.zeros_like(cyan[0])
            for c in cyan:
                hole |= c
            hole = F.max_pool2d(hole.float(), 7, 1, 3) > 0
            panels = [_fill(p, hole.expand_as(p)) for p in panels]
            panels = [F.interpolate(p, size=(size, size), mode='bilinear', antialias=True,
                                    align_corners=False).clamp(0, 1)[0] for p in panels]
            pairs.append((panels[0], panels[1], panels[2] if len(panels) > 2 else None,
                          f'{Path(d).name}/{png.stem}'))
    return pairs


# --------------------------------------------------------------------- spectra
def log_opp(x):
    """[B,3,H,W] in [0,1] -> [B,3,H,W] log-opponent: luminance, red-green, yellow-blue."""
    l = torch.log(x.clamp(min=EPS))
    lum = l.mean(1, keepdim=True)
    rg = l[:, :1] - l[:, 1:2]
    yb = 0.5 * (l[:, :1] + l[:, 1:2]) - l[:, 2:3]
    return torch.cat([lum, rg, yb], 1)


def _fft_sym(s):
    """FFT of the even (mirror) extension: no wrap-around edge at the patch border."""
    s = torch.cat([s, s.flip(-1)], -1)
    s = torch.cat([s, s.flip(-2)], -2)
    return torch.fft.fft2(s)


def _band_masks(n, device):
    f = torch.fft.fftfreq(2 * n, device=device) * n            # cycles per n-px patch
    r = torch.sqrt(f[:, None] ** 2 + f[None, :] ** 2)
    return torch.stack([(r >= lo) & (r < hi) for lo, hi in BANDS]).float()


def band_energy(s):
    """[B,C,H,W] -> [B,C,nb] energy per band."""
    F_ = _fft_sym(s)
    m = _band_masks(s.shape[-1], s.device)
    return torch.einsum('bchw,khw->bck', F_.abs() ** 2, m)


def band_cross(s, t):
    """[B,C,nb] Re<S,T> per band (for correlations)."""
    m = _band_masks(s.shape[-1], s.device)
    return torch.einsum('bchw,khw->bck', (_fft_sym(s) * _fft_sym(t).conj()).real, m)


def channels(e):
    """[B,3,nb] -> luminance [B,nb], colour [B,nb] (sum of the two chroma axes)."""
    return e[:, 0], e[:, 1] + e[:, 2]


def corr(s, t):
    """Band-limited correlation of s with t, luminance and colour: ([B,nb], [B,nb])."""
    c, es, et = band_cross(s, t), band_energy(s), band_energy(t)
    lum = c[:, 0] / (es[:, 0] * et[:, 0]).sqrt().clamp(min=1e-12)
    col = (c[:, 1] + c[:, 2]) / ((es[:, 1] + es[:, 2]) * (et[:, 1] + et[:, 2])).sqrt().clamp(min=1e-12)
    return lum, col


def fmt(v):
    return '  '.join(f'{x:6.2f}' for x in v)


def band_filter(s, lo, hi):
    """Keep radial frequencies lo <= r < hi (cycles per patch) of s [B,C,H,W]."""
    n = s.shape[-1]
    f = torch.fft.fftfreq(2 * n, device=s.device) * n
    r = torch.sqrt(f[:, None] ** 2 + f[None, :] ** 2)
    out = torch.fft.ifft2(_fft_sym(s) * ((r >= lo) & (r < hi)).float()).real
    return out[..., :n, :n]


def _erode(m, px):
    return 1 - F.max_pool2d(1 - m, 2 * px + 1, 1, px)


def lesion_stats(img, mask, src=None):
    """Per patch, with no healthy reference needed:
      tex   fine luminance texture (>= 16 c/p, log) inside the lesion / in the skin
            ring 8-40 px around it.
            1 = the lesion has the same fine texture as the skin around it (a colour or
            darkness change only); > 1 = the lesion adds texture (scale, papules ...).
      red   log(R/G) inside - outside: redness the lesion adds.
      dark  log luminance inside - outside (negative = darker).
      kept  fine luminance texture OUTSIDE the lesion, relative to the real image `src`
            there (1 = as sharp as the real skin, < 1 = blurred)."""
    lo = log_opp(img)
    hp = band_filter(lo[:, :1], 16, 129) ** 2
    # inside: the lesion minus a 4-px rim; outside: a ring of skin 8-40 px around it
    # (nearby skin, so the comparison is local)
    m_in = _erode(mask, 4)
    m_out = (1 - _erode(1 - mask, 40)) * _erode(1 - mask, 8)
    def mean(v, m):
        return (v * m).sum((1, 2, 3)) / m.sum((1, 2, 3)).clamp(min=1)
    ok = (m_in.sum((1, 2, 3)) > 50) & (m_out.sum((1, 2, 3)) > 50)
    src = img if src is None else src
    hs = band_filter(log_opp(src)[:, :1], 16, 129) ** 2
    return dict(kept=mean(hp, m_out) / mean(hs, m_out).clamp(min=1e-12),
                tex=(mean(hp, m_in) / mean(hp, m_out).clamp(min=1e-12)),
                red=mean(lo[:, 1:2], m_in) - mean(lo[:, 1:2], m_out),
                dark=mean(lo[:, :1], m_in) - mean(lo[:, :1], m_out), ok=ok)


def stats_line(label, st, ok):
    t, r, d, k = (st[k][ok] for k in ('tex', 'red', 'dark', 'kept'))
    return (f'  {label:44s} {t.median():6.2f} [{t.quantile(.25):.2f}, {t.quantile(.75):.2f}]'
            f'   {r.median():+7.3f}   {d.median():+7.3f}   {k.median():6.2f}')


STATS_HEAD = ('  {:44s} {:>21s}   {:>7s}   {:>7s}   {:>6s}'.format(
    '', 'fine texture in/out', 'redness', 'lum', 'kept'))


# --------------------------------------------------------------------- part A
def part_a(x, ref, say):
    D = log_opp(x) - log_opp(ref)
    e = band_energy(D)
    lum, col = channels(e)
    tot = (lum + col).sum(1, keepdim=True)
    say('PART A  where the lesion signal D = log(lesion) - log(reference) lives')
    say(f'  bands (cycles/patch):            {"  ".join(f"{b:>6}" for b in BAND_NAMES)}')
    say(f'  luminance share of D, per band:  {fmt((lum / tot).mean(0))}')
    say(f'  colour share of D, per band:     {fmt((col / tot).mean(0))}')
    lum_fine = (lum[:, FINE].sum(1) / tot[:, 0])
    col_coarse = (col[:, COARSE].sum(1) / tot[:, 0])
    say(f'  -> colour below 16 c/p (redness, what a 32x32 map can paint): '
        f'{col_coarse.mean():.2f} of D (images: {col_coarse.min():.2f}-{col_coarse.max():.2f})')
    say(f'  -> luminance at >= 16 c/p (lesion texture finer than 8 px):    '
        f'{lum_fine.mean():.2f} of D (images: {lum_fine.min():.2f}-{lum_fine.max():.2f})')
    hl, _ = channels(band_energy(log_opp(ref) - log_opp(ref).mean((2, 3), keepdim=True)))
    say(f'  healthy skin texture (reference luminance), share per band: '
        f'{fmt((hl / hl.sum(1, keepdim=True)).mean(0))}')
    say(f'  lesion luminance energy at >= 16 c/p relative to the healthy texture there: '
        f'{(lum[:, FINE].sum(1) / hl[:, FINE].sum(1)).median():.2f} (median)')
    return D


# --------------------------------------------------------------------- part B
def load_model_module(script):
    spec = importlib.util.spec_from_file_location('try_model', str(script))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fit_disease_path(mod, x, ref, dis_up, dim, steps, device, seed, bs=8, log=None):
    """Free per-image codes + try10's disease head, fitted to put each lesion back on
    its own healthy reference. Returns a function (h_index, z_index) -> image."""
    torch.manual_seed(seed)
    m = mod.Model(size=256, skin_dim=2, skin_hw=64, pig_dim=32, disease_dim=dim,
                  disease_hw=32, decolour='rmmd', upsample='resize', dis_up=dis_up).to(device)
    fc = m.to_rgb.in_channels
    hnet = nn.Sequential(mod.Block(3, fc, pad='replicate'),
                         mod.Block(fc, fc, pad='replicate')).to(device)
    n = x.shape[0]
    z = nn.Parameter(0.01 * torch.randn(n, dim, 32, 32, device=device))
    head = [p for k, p in m.named_parameters() if k.startswith(('dis_', 'res_head'))]
    opt = torch.optim.Adam([{'params': head + list(hnet.parameters()), 'lr': 1e-3},
                            {'params': [z], 'lr': 1e-2}])
    x, ref = x.to(device), ref.to(device)

    def render(hi, zi):
        g, delta = m._disease_head(hnet(ref[hi]), z[zi])
        return (ref[hi] + torch.sigmoid(g) * delta).clamp(0, 1)

    g = torch.Generator().manual_seed(seed)
    for step in range(steps):
        idx = torch.randperm(n, generator=g)[:bs].to(device)
        out = render(idx, idx)
        loss = (out - x[idx]).abs().mean() + 10 * ((out - x[idx]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if log and (step + 1) % max(1, steps // 4) == 0:
            log(f'    [{dis_up} dim {dim}] step {step + 1}/{steps} loss {loss.item():.4f}')
    m.eval(); hnet.eval()

    @torch.no_grad()
    def apply(hi, zi):
        return torch.cat([render(hi[i:i + bs], zi[i:i + bs]) for i in range(0, len(hi), bs)]).cpu()
    return apply


def part_b(mod, x, ref, D, steps, device, seed, say, variants):
    say('')
    say('PART B  what each disease path can draw (free codes = an ideal encoder)')
    n = x.shape[0]
    own = torch.arange(n)
    other = torch.roll(own, 1)                     # A = i gets B = i-1's skin
    results = {}
    for dis_up, dim in variants:
        apply = fit_disease_path(mod, x, ref, dis_up, dim, steps, device, seed, log=say)
        rec = apply(own, own)
        Dh = log_opp(rec) - log_opp(ref)
        e_err = band_energy(D - Dh)
        e_D = band_energy(D)
        l_err, c_err = channels(e_err)
        l_D, c_D = channels(e_D)
        swap = apply(other, own)                       # B's skin, A's code
        Ds = log_opp(swap) - log_opp(ref[other])
        l_corr, c_corr = corr(Ds, D)
        name = f'{dis_up} z{dim}'
        results[name] = dict(swap=swap, rec=rec)
        say(f'  {name:14s} own lesion reproduced, luminance per band: {fmt((1 - l_err / l_D.clamp(min=1e-12)).mean(0))}')
        say(f'  {"":14s} own lesion reproduced, colour per band:    {fmt((1 - c_err / c_D.clamp(min=1e-12)).mean(0))}')
        say(f'  {"":14s} SWAP carries A\'s lesion, luminance corr:   {fmt(l_corr.mean(0))}')
        say(f'  {"":14s} SWAP carries A\'s lesion, colour corr:      {fmt(c_corr.mean(0))}')
    return results


# --------------------------------------------------------------------- part C
def load_ckpt(path, script, device):
    """Model with the checkpoint's own args; tries `script`, then every <repo>/*/model.py
    (try9, minimal_from_original, ...) until the weights fit exactly."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = ck.get('args', {}) if isinstance(ck, dict) else {}
    cfg = dict(cfg) if isinstance(cfg, dict) else dict(vars(cfg))
    sd = ck.get('model', ck.get('state_dict', ck))
    others = sorted(set(REPO.glob('try*/model.py')) | set(REPO.glob('minimal*/model.py')))
    for cand in [Path(script)] + [p for p in others if p.resolve() != Path(script).resolve()]:
        try:
            mod = load_model_module(cand)
            params = inspect.signature(mod.Model.__init__).parameters
            kw = {k: cfg[k] for k in params if k != 'self' and k in cfg}
            m = mod.Model(**kw)
            m.load_state_dict(sd, strict=True)
        except Exception:
            continue
        return m.to(device).eval(), ck.get('epoch'), kw, cand, cfg
    raise RuntimeError(f'{path}: weights fit no model.py in {REPO}')


@torch.no_grad()
def run_model(m, x, device, bs=8):
    """recon, base, and a disease swap: image i's code on image i-1's skin
    (encode/decode directly, so z = mu: deterministic for VAE models too)."""
    n = x.shape[0]
    other = torch.roll(torch.arange(n), 1)
    outs = {'recon': [], 'base': [], 'swap': [], 'swap_base': []}
    for i in range(0, n, bs):
        enc = m.encode(x[i:i + bs].to(device))
        t, p, mu = enc[:3]                          # VAE models also return logvar
        rec, base = m.decode(t, p, mu, return_parts=True)[:2]
        eo = m.encode(x[other[i:i + bs]].to(device))
        sw, sb = m.decode(eo[0], eo[1], mu, return_parts=True)[:2]
        for k, v in zip(outs, (rec, base, sw, sb)):
            outs[k].append(v.float().cpu())
    return {k: torch.cat(v) for k, v in outs.items()}


def part_c(name, path, script, x, mask, ref, D, device, say, control=None):
    m, epoch, kw, src, cfg = load_ckpt(path, script, device)
    # try10: --no_detach_mu; try9: always detached; minimal (VAE, has logvar): never detached
    z_from_recon = (True if hasattr(m, 'logvar') else bool(cfg.get('no_detach_mu', False)))
    say('')
    say(f'PART C  {name}  ({Path(path).name}, epoch {epoch}, {src.parent.name}/model.py; '
        f'dis_up {kw.get("dis_up", "bilinear")}, disease_dim {kw.get("disease_dim")}, '
        f'recon trains Z_d: {z_from_recon}, gate_recon_grad {cfg.get("gate_recon_grad", 1.0)})')
    o = run_model(m, x, device)
    other = torch.roll(torch.arange(x.shape[0]), 1)
    st_x = lesion_stats(x, mask)
    xb = x[other]
    rows = [('input (lesion A)', st_x), ('recon', lesion_stats(o['recon'], mask, x)),
            ('base  (ideal: like the control row, kept 1)', lesion_stats(o['base'], mask, x)),
            ("swap: A's code on B (ideal = input)", lesion_stats(o['swap'], mask, xb)),
            ("B's own base, same place", lesion_stats(o['swap_base'], mask, xb))]
    if control is not None:
        rows.insert(1, ('control: healthy skin, same masks', lesion_stats(control, mask)))
    ok = st_x['ok']
    for _, st in rows[1:]:
        ok = ok & st['ok']
    say(f'  on {int(ok.sum())} lesion patches; median [IQR]')
    say(STATS_HEAD)
    for label, st in rows:
        say(stats_line(label, st, ok))
    if ref is not None:
        lD, cD = channels(band_energy(D))
        lL, cL = channels(band_energy(log_opp(o['base']) - log_opp(ref)))
        lB, _ = channels(band_energy(log_opp(o['base'])))
        lR, _ = channels(band_energy(log_opp(ref)))
        say(f'  bands (cycles/patch):                                  {"  ".join(f"{b:>6}" for b in BAND_NAMES)}')
        say(f'  lesion left in base (error / lesion), luminance, <16:  {fmt((lL / lD.clamp(min=1e-12)).median(0).values[COARSE])}')
        say(f'  lesion left in base (error / lesion), colour, <16:     {fmt((cL / cD.clamp(min=1e-12)).median(0).values[COARSE])}')
        say(f'  base sharpness vs clean reference (energy), >=16:      {"":>14}{fmt((lB / lR.clamp(min=1e-12)).median(0).values[FINE])}')
        S = log_opp(o['swap']) - log_opp(o['swap_base'])
        l_t, c_t = corr(S, D)
        say(f"  swap: lesion on B vs A's true lesion, luminance corr: {fmt(l_t.mean(0))}")
        say(f"  swap: lesion on B vs A's true lesion, colour corr:    {fmt(c_t.mean(0))}")
    return o


# --------------------------------------------------------------------- figure
def save_figure(path, x, skin_b, results, skin_title='skin B (reference)', n_show=4):
    """Rows: lesion A | B's skin (skin_b[i], aligned with row i) | A's code on B, per model."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = x.shape[0]
    pick = np.linspace(0, n - 1, min(n_show, n)).round().astype(int)
    cols = [('lesion A', lambda i: x[i]), (skin_title, lambda i: skin_b[i])]
    cols += [(f'{k}: A\'s code on B', (lambda k: lambda i: v['swap'][i])(k))
             for k, v in results.items()]
    fig, axes = plt.subplots(len(pick), len(cols), figsize=(2.6 * len(cols), 2.6 * len(pick)))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(pick):
        for c, (title, get) in enumerate(cols):
            axes[r, c].imshow(get(i).permute(1, 2, 0).numpy().clip(0, 1))
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--figures', nargs='+', default=[
        str(REPO / 'inference/figures/removal_examples'),
        str(REPO / 'inference/figures/removal_examples_nooverlap')])
    ap.add_argument('--data_root', default=None,
                    help='use n lesion patches of this dataset (XXXX-34 with image, '
                         'mask, optional healthy_reference) instead of the figures')
    ap.add_argument('--n', type=int, default=64)
    ap.add_argument('--split', default='test')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--ckpt', action='append', default=[], metavar='NAME=PATH')
    ap.add_argument('--model_script', default=str(Path(__file__).resolve().parent / 'model.py'))
    ap.add_argument('--skip_capacity', action='store_true', help='skip part B')
    ap.add_argument('--steps', type=int, default=1500, help='part B fitting steps')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else
                    ('mps' if torch.backends.mps.is_available() else 'cpu'))
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    lines = []
    def say(s):
        print(s, flush=True)
        lines.append(s)

    if a.data_root:
        x, mask, ref, healthy = load_dataset(a.data_root, a.n, a.split, a.seed)
        say(f'{x.shape[0]} {a.split} lesion patches from {a.data_root} '
            f'({"with" if ref is not None else "no"} clean references; 256 px)')
    else:
        pairs = load_pairs(a.figures)
        x = torch.stack([p[0] for p in pairs])
        ref = torch.stack([p[1] for p in pairs])
        mask = mask_from_signal(log_opp(x) - log_opp(ref))
        healthy = None
        say(f'{len(pairs)} lesion / reference pairs from {", ".join(Path(f).name for f in a.figures)} '
            f'(256 px; bands in cycles per patch)')
    D = None
    if ref is not None:
        same = (log_opp(x) - log_opp(ref))[:, 0].abs()
        say(f'  alignment check: {(same < 0.02).float().mean():.0%} of pixels have '
            f'|D| luminance < 0.02 (off-lesion pixels should)')
        D = part_a(x, ref, say)
    say('')
    say("PART A' the lesions themselves, inside vs outside the mask (no reference needed)")
    # Skin differs from place to place, so "fine texture in/out" is only meaningful
    # against a control: the same masks on the clean references (paired) or, without
    # references, on healthy patches of the same split.
    control = ref if ref is not None else healthy
    ctl_name = ('clean references, same masks' if ref is not None
                else 'healthy patches, same masks (control)')
    st = lesion_stats(x, mask)
    say(STATS_HEAD)
    say(stats_line('input lesions', st, st['ok']))
    if control is not None:
        sc_ = lesion_stats(control, mask)
        ok = st['ok'] & sc_['ok']
        say(stats_line(ctl_name, sc_, ok))
        if ref is not None:
            r = (st['tex'] / sc_['tex'])[ok]
            say(f'  lesion fine texture / its own clean skin, paired: median {r.median():.2f} '
                f'[{r.quantile(.25):.2f}, {r.quantile(.75):.2f}]; > 1.5x in {(r > 1.5).float().mean():.0%}')
        else:
            say('  (unpaired control: a rough guide only. On hands pairs this comparison '
                'overstates lesion texture; trust the paired number where references exist)')
    mod = load_model_module(a.model_script)
    if not a.skip_capacity and ref is not None:
        res = part_b(mod, x, ref, D, a.steps, a.device, a.seed, say,
                     [('bilinear', 2), ('bilinear', 8), ('learned', 8)])
        save_figure(a.out / 'capacity_swaps.png', x, ref[torch.roll(torch.arange(len(x)), 1)], res)
        say(f'  figure: {a.out / "capacity_swaps.png"}')
    for spec in a.ckpt:
        name, path = spec.split('=', 1)
        if not Path(path).is_file():
            say(f'\nPART C  {name}: {path} not found, skipped')
            continue
        o = part_c(name, path, a.model_script, x, mask, ref, D, a.device, say, control)
        save_figure(a.out / f'ckpt_{name}_swaps.png', x, o['swap_base'],
                    {name: {'swap': o['swap']}}, skin_title="B's base (model)")
    (a.out / 'spectral_summary.txt').write_text('\n'.join(lines) + '\n')
    print(f'wrote {a.out / "spectral_summary.txt"}')


if __name__ == '__main__':
    main()
