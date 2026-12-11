#!/usr/bin/env python3
"""Factor swaps for the paper: replace ONE of a patch's three codes (pigmentation
P, texture T, disease Z) with a donor's and check that it moves while the rest
stays. Plain-language definitions of every number are in READ_ME below; they are
also written to the top of summary.txt.

INPUT: --run NAME=DIR, each an output of inference/vae_inference.py (its
config.json names the checkpoint and model.py).

OUTPUT (--out): summary.txt (how to read + two tables per run), summary.csv (every
number with its 95% CI), and per run <NAME>/:
  pairs_pig.csv, pairs_texture.csv, pairs_disease.csv   every pair, every number
  factor_swaps.png/.pdf   main figure: --fig_rows diseased recipients with a
                          healthy donor, chosen by skin tone only (not by score):
                          pigmentation + texture swap of the same pair, with the
                          disease (residual) maps
  figure_rows.csv         the numbers under each main-figure row
  gallery_<swap>_swap/    --gallery_n examples from each band in --bands (default:
                          average only). Pairs are ranked (highest first) by
                          --rank_by: 'ratio' = the swap's own follow ratio
                          (pigmentation: F_pig, texture: F_tex; disease, which has
                          no ratio: visible-lesion Dice), or 'success' = the
                          combined success score. Bands: best = --best_band
                          (10-20th percentile from the top), average =
                          --average_band (40-60th), worst = --worst_band (80-90th);
                          a seeded random draw within each band. One image each
                          (average_01.png, ...; also .pdf), and gallery.csv with
                          their numbers, rank value and percentile
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import eval_unpaired as eu
import metric_kernels as mk

READ_ME = """\
FACTOR SWAPS: HOW TO READ THIS FILE
===================================
Each patch is encoded into three codes: pigmentation (skin tone), texture (the
fine skin pattern: creases, pores) and disease (where and how the lesion looks).
A swap takes a RECIPIENT patch, replaces ONE code with a DONOR's, and decodes.
The goal: the swapped factor changes to the donor's, the other two stay.

  Pigmentation swap  recipient takes the donor's skin tone. Donor is always
                     HEALTHY (the pigmentation code describes healthy skin).
  Texture swap       recipient takes the donor's texture. Donor healthy or diseased.
  Disease swap       recipient takes the donor's lesion. Donor is always DISEASED.
                     The disease code is a map, so the lesion lands where it was
                     on the donor.
Recipients are healthy or diseased; donor and recipient are different patients
whose skin tones differ by at least 10 deg ITA (on the real images).

THE TABLE: one row per swap, one column per factor. The swapped factor is marked
with *. Every cell shows its ideal value after "->".

  Pigmentation, Texture columns: FOLLOW SCORE, 0 = the property stayed with the
  recipient, 1 = it became the donor's. Measured on skin outside every lesion,
  and only on pairs whose recipient and donor really differ in that property
  (tone >= 5 deg ITA apart; texture SSIM structure <= 0.95), since otherwise
  there is nothing to follow. Every pair set requires a 10 deg tone gap.
    pigmentation = skin tone as ITA (Individual Typology Angle, the standard
                   dermatology skin-tone angle from CIELAB lightness/yellowness)
    texture      = fine skin pattern as the SSIM structure term (Wang et al.
                   2004) on brightness: ignores colour, brightness and contrast,
                   so a pure tone change counts as no texture change.

  Dice columns: does the LESION end up where it should, as well as without the
  swap? Each is a direct overlap (0 to 1, higher is better) with a ground-truth
  lesion mask L, shown next to the same value WITHOUT the swap ("no swap"):

    Swap           Lesion mask L        No-swap reference      Ideal
    Pigmentation   recipient's lesion   the recipient itself   as high as no swap
    Texture        recipient's lesion   the recipient itself   as high as no swap
    Disease        donor's lesion       the donor itself       as high as no swap
  Pigmentation / texture rows use diseased recipients only (healthy ones have no
  lesion); donors may be healthy or diseased. The disease row uses every pair;
  recipients may be healthy or diseased (a diseased recipient's own lesion is
  replaced, and if it lingers outside the donor's lesion the Dice drops).

  Soft lesion Dice = 2 * sum(g * L) / (sum(g) + sum(L)), with g the model's own
  lesion map (its gate: a 0-1 "this is lesion" probability per pixel, NOT
  thresholded). It is the Dice the gate is trained with, not the thresholded
  `dice` in the training log.
  Visible-lesion Dice = the same question without the gate: the lesion region is
  the set of pixels where the image VISIBLY differs from its own disease-free
  version (CIELAB colour difference Delta E > 2.3, the smallest difference people
  can see, between the decoded image and its pseudo-healthy base). Ordinary Dice
  of that region with L.

  No-swap lesion Dice (first line of each run): the soft and visible-lesion Dice
  of every lesion image in the chosen split(s) (diseased patches with a mask) as
  it is, with no swap at all: the model's own reconstruction against the patch's
  own ground-truth mask. This is the model's plain lesion localisation, the
  baseline every swap's Dice should be read against. Per-image values are in
  <run>/removal.csv.

  Disease removal (one line under the table): on the same lesion images, how much
  removing the disease shifts tone (deg ITA) and texture (SSIM structure) on the
  skin outside the lesion (ideal 0 deg and 1).

STATISTICS. Every number is a mean over pairs (or lesion images) with a 95%
confidence interval [low, high]: a bootstrap over recipient PATIENTS (1000
resamples), because pairs of one patient are not independent.
Two kinds of statement compare two numbers measured on the SAME pairs, so they are
tested as paired differences (after - before, or swap - no swap, per pair):
  * swap vs no-swap lesion Dice (soft and visible), per swap: does the swap cost
    lesion localisation?
  * size of the swap: pigmentation swap, ITA gap to the donor after - before;
    texture swap, SSIM structure match to the donor after - before.
Each difference gets its mean, a 95% CI (paired patient bootstrap) and a two-sided
p-value from a patient-level sign-flip permutation test: under "no difference"
each patient's differences are as likely to be negated as not, so the sign of every
patient's summed difference is flipped at random (all 2^patients flips when that is
at most 2^16, else --n_perm random ones, smallest possible p then 1/(n_perm+1)).
p-values are NOT corrected for multiple comparisons.
Images are compared with the model's own decodings, so its reconstruction error
cancels. Notes under each table give the size of each swap in natural units.

CAVEAT: a diseased donor's texture code may carry some lesion texture. Follow
scores ignore lesion pixels, so the table is unaffected.
"""

SWAPS = ('pig', 'texture', 'disease')
NAME = {'pig': 'Pigmentation swap', 'texture': 'Texture swap', 'disease': 'Disease swap'}
MASK = {'pig': "recipient's", 'texture': "recipient's", 'disease': "donor's"}


# ============================================================================
# Measurers
# ============================================================================

def ita_of(images, keep):
    """ITA (degrees) of the mean CIELAB colour over the mask, per image."""
    return mk.ita_degrees(mk.srgb_to_lab(mk.masked_mean_rgb(images, keep)))


def _gauss(sigma=1.5, size=11):
    x = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, size, size)


def structure_similarity(a, b, keep):
    """Mean over the mask of the SSIM structure term on luminance (Wang 2004):
    s = (sigma_ab + C3) / (sigma_a sigma_b + C3), Gaussian windows sigma 1.5,
    C3 = 0.03^2 / 2."""
    w = _gauss().to(a.device, a.dtype)
    ya, yb = mk._luminance(a), mk._luminance(b)
    blur = lambda t: F.conv2d(t, w, padding=w.shape[-1] // 2)
    ma, mb = blur(ya), blur(yb)
    va = (blur(ya * ya) - ma ** 2).clamp_min(0)
    vb = (blur(yb * yb) - mb ** 2).clamp_min(0)
    cov = blur(ya * yb) - ma * mb
    c3 = (0.03 ** 2) / 2
    s = (cov + c3) / (va.sqrt() * vb.sqrt() + c3)
    return mk.masked_mean(s, keep).cpu().numpy()


def residual_map(rho):
    """|rho| averaged over RGB, (N, H, W) numpy."""
    return rho.abs().mean(1).cpu().numpy()


def soft_dice(g, lesion):
    """Soft Dice 2 sum(g * L) / (sum(g) + sum(L)), g in [0, 1], L binary. NaN if L
    is empty (no lesion to compare with)."""
    if not lesion.any():
        return np.nan
    return float(2.0 * (g * lesion).sum() / (g.sum() + lesion.sum()))


VISIBLE_DE = 2.3   # CIELAB Delta E (1976) just-noticeable colour difference


def delta_e_map(a, b):
    """Per-pixel CIELAB Delta E (1976) between two image batches, (N, H, W)."""
    la = mk.srgb_to_lab(a.permute(0, 2, 3, 1).cpu().numpy())
    lb = mk.srgb_to_lab(b.permute(0, 2, 3, 1).cpu().numpy())
    return np.sqrt(((la - lb) ** 2).sum(-1))


def binary_dice(a, b):
    """Dice 2|A & B| / (|A| + |B|) of two binary maps; NaN if both are empty."""
    den = a.sum() + b.sum()
    return float(2.0 * np.logical_and(a, b).sum() / den) if den else np.nan


def corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


ITA_FLOOR = 5.0    # deg: below this recipient and donor tones count as the same
TEX_FLOOR = 0.05   # 1 - SSIM structure: below this their textures count as the same


def follow(to_recipient, to_donor):
    """d(y, R) / (d(y, R) + d(y, Dn)): 0 = stayed with the recipient, 1 = took the
    donor's value. NaN when the output equals both (nothing to decide)."""
    to_recipient, to_donor = np.asarray(to_recipient, float), np.asarray(to_donor, float)
    total = to_recipient + to_donor
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(total > 1e-12, to_recipient / total, np.nan)


# ============================================================================
# Pairs
# ============================================================================

def input_ita(rows, data_root, size, batch=64):
    """ITA of every row's real input over its non-lesion pixels."""
    out = np.full(len(rows), np.nan)
    for s in range(0, len(rows), batch):
        idx = list(range(s, min(s + batch, len(rows))))
        x = torch.stack([eu.load_rgb(Path(data_root) / rows[i]['image'], size) for i in idx])
        out[idx] = ita_of(x, eu.skin_mask(rows, idx, data_root, size, 'cpu'))
    return out


def make_pairs(rows, ita, n, min_gap, seed, recipient, donor):
    """[(recipient_image, donor_image)], one pair per recipient, donor from another
    patient with |ITA gap| >= min_gap. recipient / donor: 'healthy', 'diseased'
    (with a lesion mask) or 'any' (either)."""
    rng = np.random.default_rng(seed)
    labels = np.array([r['label'] for r in rows])
    patients = np.array([r['patient_id'] for r in rows])
    has_mask = np.array([bool((r.get('mask') or '').strip()) for r in rows])
    healthy, diseased = labels == '0', (labels == '1') & has_mask
    kind = {'healthy': healthy, 'diseased': diseased, 'any': healthy | diseased}
    rec = np.where(kind[recipient] & np.isfinite(ita))[0]
    don = np.where(kind[donor] & np.isfinite(ita))[0]
    pairs = []
    for t in rng.permutation(rec):
        opts = don[(patients[don] != patients[t]) & (np.abs(ita[don] - ita[t]) >= min_gap)]
        if len(opts):
            pairs.append((rows[t]['image'], rows[int(rng.choice(opts))]['image']))
        if len(pairs) >= n:
            break
    return pairs


# ============================================================================
# Swaps and measurements
# ============================================================================

@torch.no_grad()
def swap_batch(model, rows, ti, di, inference_dir, data_root, size, device):
    """Decoded images, residuals and gates for recipients ti / donors di:
    R = D(T_r, P_r, Z_r), Dn = D(T_d, P_d, Z_d), pig = D(T_r, P_d, Z_r),
    texture = D(T_d, P_r, Z_r), disease = D(T_r, P_r, Z_d)."""
    T_r, P_r, Z_r = eu.load_latents(rows, ti, inference_dir, device)
    T_d, P_d, Z_d = eu.load_latents(rows, di, inference_dir, device)
    out = {}
    for name, codes in (('R', (T_r, P_r, Z_r)), ('Dn', (T_d, P_d, Z_d)),
                        ('pig', (T_r, P_d, Z_r)), ('texture', (T_d, P_r, Z_r)),
                        ('disease', (T_r, P_r, Z_d))):
        parts = model.decode(*codes, return_parts=True)
        recon, base = parts[0].clamp(0, 1), parts[1].clamp(0, 1)
        out[name] = recon
        out[f'rho_{name}'] = recon - base
        if len(parts) < 3 or parts[2].shape[1] != 1:
            raise RuntimeError('model.decode(..., return_parts=True) returned no gate; '
                               'soft lesion Dice needs it.')
        out[f'gate_{name}'] = torch.sigmoid(parts[2])[:, 0].cpu().numpy()
    out['keep_r'] = eu.skin_mask(rows, ti, data_root, size, device)
    out['keep_d'] = eu.skin_mask(rows, di, data_root, size, device)
    return out


def measure(o, swap):
    """Every statistic of one swap, per pair in the batch."""
    keep = o['keep_r'] * o['keep_d']                       # skin outside every lesion
    y = o[swap]
    ita = {k: ita_of(o[k], keep) for k in ('R', 'Dn', swap)}
    s_y_r = structure_similarity(y, o['R'], keep)
    s_y_d = structure_similarity(y, o['Dn'], keep)
    s_r_d = structure_similarity(o['R'], o['Dn'], keep)
    # A follow score is only defined when recipient and donor really differ in
    # that property; otherwise its denominator is ~0 and it is noise.
    tone_differs = np.abs(ita['R'] - ita['Dn']) >= ITA_FLOOR
    tex_differs = (1 - s_r_d) >= TEX_FLOOR
    res = {'ita_recipient': ita['R'], 'ita_donor': ita['Dn'], 'ita_swap': ita[swap],
           'F_pig': np.where(tone_differs, follow(np.abs(ita[swap] - ita['R']),
                                                  np.abs(ita[swap] - ita['Dn'])), np.nan),
           'F_tex': np.where(tex_differs, follow(1 - s_y_r, 1 - s_y_d), np.nan),
           'ita_gap_after': np.abs(ita[swap] - ita['Dn']),
           'ita_gap_before': np.abs(ita['R'] - ita['Dn']),
           'ssim_s_to_donor': s_y_d,
           'ssim_s_to_donor_before': s_r_d}
    # Disease: lesion mask L and no-swap reference image `ref`:
    #   pig./tex. swap -> recipient's lesion, reference = recipient itself (R)
    #   disease swap   -> donor's lesion,     reference = donor itself (Dn)
    ref = 'Dn' if swap == 'disease' else 'R'
    lesion = (1 - o['keep_d' if swap == 'disease' else 'keep_r'][:, 0]).cpu().numpy() > 0.5
    has = lesion.reshape(len(lesion), -1).any(1)
    sd = lambda name: np.array([soft_dice(g, l) for g, l in zip(o[f'gate_{name}'], lesion)])
    res['dice'], res['dice_ref'] = sd(swap), sd(ref)
    # visible lesion = pixels that visibly differ from the image's own disease-free
    # base (Delta E > 2.3 between recon and base); no gate involved
    vis = lambda name: delta_e_map(o[name], o[name] - o[f'rho_{name}']) > VISIBLE_DE
    vd = lambda name: np.array([binary_dice(v, l) if h else np.nan
                                for v, l, h in zip(vis(name), lesion, has)])
    res['vis_dice'], res['vis_dice_ref'] = vd(swap), vd(ref)
    rho_y, rho_ref = residual_map(o[f'rho_{swap}']), residual_map(o[f'rho_{ref}'])
    res['pattern_corr'] = np.array([corr(a, b) if h else np.nan
                                    for a, b, h in zip(rho_y, rho_ref, has)])
    return res


@torch.no_grad()
def measure_removal(model, rows, idx, inf, data_root, size, device, batch):
    """Every lesion patch as it is (no swap): soft / visible-lesion Dice of its
    reconstruction R against its own mask L, and the tone / texture shift of
    removal, R vs its pseudo-healthy base B = R - rho, outside L."""
    out = {k: [] for k in ('noswap_soft_dice', 'noswap_vis_dice', 'removal_ita_shift',
                           'removal_ssim_s')}
    for s in range(0, len(idx), batch):
        b = idx[s:s + batch]
        o = swap_batch(model, rows, b, b, inf, data_root, size, device)
        keep = o['keep_r']
        lesion = (1 - keep[:, 0]).cpu().numpy() > 0.5
        base = o['R'] - o['rho_R']
        visible = delta_e_map(o['R'], base) > VISIBLE_DE
        out['noswap_soft_dice'] += [soft_dice(g, l) for g, l in zip(o['gate_R'], lesion)]
        out['noswap_vis_dice'] += [binary_dice(v, l) for v, l in zip(visible, lesion)]
        out['removal_ita_shift'] += np.abs(ita_of(base, keep) - ita_of(o['R'], keep)).tolist()
        out['removal_ssim_s'] += structure_similarity(base, o['R'], keep).tolist()
    return {k: np.array(v, float) for k, v in out.items()}


def run_pairs(model, rows, pair_idx, swap, inf, data_root, size, device, batch):
    chunks = []
    for s in range(0, len(pair_idx), batch):
        ti, di = zip(*pair_idx[s:s + batch])
        chunks.append(measure(swap_batch(model, rows, list(ti), list(di), inf,
                                         data_root, size, device), swap))
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


# ============================================================================
# Statistics and tables
# ============================================================================

def boot_ci(values, groups, n_boot=1000, seed=0):
    """Mean and 95% CI, resampling groups (recipient patients). NaNs skipped.
    Applied to per-pair differences it is a paired bootstrap."""
    values, groups = np.asarray(values, float), np.asarray(groups)
    ok = np.isfinite(values)
    values, groups = values[ok], groups[ok]
    if not len(values):
        return np.nan, np.nan, np.nan
    uniq = np.unique(groups)
    by = [values[groups == g] for g in uniq]
    rng = np.random.default_rng(seed)
    means = [np.concatenate([by[i] for i in rng.integers(len(uniq), size=len(uniq))]).mean()
             for _ in range(n_boot)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def sign_flip_p(values, groups, n_perm=10000, seed=0):
    """Two-sided p-value for "mean of values = 0", clustered by groups: a sign-flip
    permutation test on per-patient sums (the statistic is the pair-weighted mean,
    the same one reported). Exact when 2^patients <= 2^16, else Monte Carlo."""
    values, groups = np.asarray(values, float), np.asarray(groups)
    ok = np.isfinite(values)
    values, groups = values[ok], groups[ok]
    if not len(values):
        return np.nan
    sums = np.array([values[groups == g].sum() for g in np.unique(groups)])
    obs = abs(sums.sum())
    tol = 1e-12 * max(1.0, np.abs(sums).sum())
    if len(sums) <= 16:
        signs = 1 - 2 * ((np.arange(2 ** len(sums))[:, None] >> np.arange(len(sums))) & 1)
        return float(np.mean(np.abs(signs @ sums) >= obs - tol))
    rng = np.random.default_rng(seed)
    hits = 0
    for s in range(0, n_perm, 2000):
        signs = rng.choice((-1.0, 1.0), size=(min(2000, n_perm - s), len(sums)))
        hits += int((np.abs(signs @ sums) >= obs - tol).sum())
    return (hits + 1) / (n_perm + 1)


# Paired statements: (swap, after/with-swap key, before/no-swap key, short name)
PAIRED = [(sw, k, f'{k}_ref', f'{k} swap - no swap') for sw in SWAPS for k in ('dice', 'vis_dice')] \
    + [('pig', 'ita_gap_after', 'ita_gap_before', 'ITA gap to donor, after - before'),
       ('texture', 'ssim_s_to_donor', 'ssim_s_to_donor_before',
        'SSIM structure to donor, after - before')]


KEYS = ['F_pig', 'F_tex', 'ita_gap_after', 'ita_gap_before', 'ssim_s_to_donor',
        'ssim_s_to_donor_before', 'dice', 'dice_ref', 'vis_dice', 'vis_dice_ref',
        'pattern_corr']


def summarize(per, groups, labels, removal, removal_groups, n_perm=10000):
    out = {'noswap__n': len(removal_groups),
           'noswap__n_patients': len(set(removal_groups)),
           'noswap__n_dice': int(np.isfinite(removal['noswap_soft_dice']).sum())}
    for k, v in removal.items():
        m, lo, hi = boot_ci(v, removal_groups)
        out[k], out[f'{k}__ci_lo'], out[f'{k}__ci_hi'] = m, lo, hi
    for sw in SWAPS:
        out[f'{sw}__n_pairs'] = len(groups[sw])
        out[f'{sw}__n_patients'] = len(set(groups[sw]))
        out[f'{sw}__n_diseased_recipients'] = int(sum(l == '1' for l in labels[sw]))
        out[f'{sw}__n_dice'] = int(np.isfinite(per[sw]['dice']).sum())
        for k in KEYS:
            m, lo, hi = boot_ci(per[sw][k], groups[sw])
            out[f'{sw}__{k}'], out[f'{sw}__{k}__ci_lo'], out[f'{sw}__{k}__ci_hi'] = m, lo, hi
    for sw, after, before, _ in PAIRED:
        d = per[sw][after] - per[sw][before]
        key = f'{sw}__diff__{after}'
        out[key], out[f'{key}__ci_lo'], out[f'{key}__ci_hi'] = boot_ci(d, groups[sw])
        out[f'{key}__p'] = sign_flip_p(d, groups[sw], n_perm)
        ok = np.isfinite(d)
        out[f'{key}__n'] = int(ok.sum())
        out[f'{key}__n_patients'] = len(set(groups[sw][ok]))
    return out


def table_text(name, epoch, s, splits):
    def ci(k, d=2):
        if not np.isfinite(s[k]):
            return 'n/a'
        return f'{s[k]:.{d}f} [{s[k + "__ci_lo"]:.{d}f}, {s[k + "__ci_hi"]:.{d}f}]'
    m = lambda k, d=2: f'{s[k]:.{d}f}' if np.isfinite(s[k]) else 'n/a'

    def pval(p):
        return 'p n/a' if not np.isfinite(p) else ('p < 0.001' if p < 0.001 else f'p = {p:.3f}')

    def diff(sw, after, d=2):
        k = f'{sw}__diff__{after}'
        return (f'difference {ci(k, d)}, {pval(s[k + "__p"])} '
                f'(n = {s[k + "__n"]} pairs, {s[k + "__n_patients"]} patients)')
    dice = lambda k: f'{m(k)} (no swap {m(k + "_ref")})'
    w, lw = 26, 20
    head = ['Pigmentation follow', 'Texture follow', 'Soft lesion Dice', 'Visible-lesion Dice']
    L = [f'{name}  (checkpoint epoch {epoch})',
         f'  No-swap lesion Dice ({"+".join(splits)} images as they are, every lesion patch: '
         f'n = {s["noswap__n_dice"]}, {s["noswap__n_patients"]} patients): soft '
         f'{ci("noswap_soft_dice")}, visible-lesion {ci("noswap_vis_dice")}',
         '  Follow: 0 = stayed with the recipient, 1 = took the donor\'s (swapped factor *).',
         '  Dice: overlap with the lesion mask (recipient\'s for pig./tex., donor\'s for '
         'disease); ideal = as high as the no-swap value in brackets.',
         f'  {"":{lw}s}' + ''.join(f'{h:>{w}s}' for h in head)]
    for sw in SWAPS:
        f_pig = ('*' if sw == 'pig' else '') + ci(f'{sw}__F_pig') + (' ->1' if sw == 'pig' else ' ->0')
        f_tex = (('*' if sw == 'texture' else '') + ci(f'{sw}__F_tex')
                 + (' ->1' if sw == 'texture' else ' ->0'))
        cells = [f_pig, f_tex, dice(f'{sw}__dice'), dice(f'{sw}__vis_dice')]
        L.append(f'  {NAME[sw]:{lw}s}' + ''.join(f'{c:>{w}s}' for c in cells))
    L += ['', '  Swap vs no swap, mean [95% CI]; difference = swap - no swap on the same pairs, '
          'two-sided patient sign-flip p (uncorrected):']
    for k, label in (('dice', 'Soft lesion Dice'), ('vis_dice', 'Visible-lesion Dice')):
        for sw in SWAPS:
            L.append(f'    {label}, {NAME[sw].lower()}: swap {ci(f"{sw}__{k}")} vs no swap '
                     f'{ci(f"{sw}__{k}_ref")}; {diff(sw, k)}')
    L += [f'  Dice pairs: pigmentation {s["pig__n_dice"]}, texture {s["texture__n_dice"]} '
          f'(diseased recipients); disease {s["disease__n_dice"]} (all pairs, donor\'s lesion)',
          '  Size of each swap (same pairs, after - before):',
          f'    Pigmentation: ITA gap to the donor {ci("pig__ita_gap_after", 1)} deg after vs '
          f'{ci("pig__ita_gap_before", 1)} before; {diff("pig", "ita_gap_after", 1)}',
          f'    Texture: SSIM structure match to the donor {ci("texture__ssim_s_to_donor")} after '
          f'vs {ci("texture__ssim_s_to_donor_before")} before; '
          f'{diff("texture", "ssim_s_to_donor")}',
          f'  Disease removal (same lesion patches): outside the lesion the tone shifts '
          f'{ci("removal_ita_shift", 1)} deg ITA and texture SSIM structure is '
          f'{ci("removal_ssim_s")} (ideal 0 deg and 1).',
          '  Pairs: ' + ';  '.join(
              f'{NAME[sw].split()[0].lower()} {s[f"{sw}__n_pairs"]} '
              f'({s[f"{sw}__n_patients"]} recipient patients, '
              f'{s[f"{sw}__n_diseased_recipients"]} diseased recipients)' for sw in SWAPS)]
    return '\n'.join(L)


# ============================================================================
# Figures
# ============================================================================

def rgb(t):
    return t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _ita_tag(ax, value):
    ax.text(0.03, 0.04, f'ITA {value:.0f}°', transform=ax.transAxes, fontsize=9, color='black',
            bbox=dict(facecolor='white', alpha=0.75, pad=1.5, linewidth=0))


def _outline(ax, lesion):
    if lesion is not None and lesion.any():
        ax.contour(lesion.astype(float), levels=[0.5], colors='cyan', linewidths=0.6)


def _save(fig, path):
    fig.savefig(path.with_suffix('.png'), dpi=200, bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight')


def pick_by_tone(per_pair, n):
    """n DISEASED-recipient pairs spanning recipient tone (ITA quantile bins, light
    to dark); in each bin the pair with the largest tone gap. Chosen by ITA only,
    never by score."""
    ita_r = per_pair['ita_recipient']
    gap = np.abs(per_pair['ita_recipient'] - per_pair['ita_donor'])
    ok = np.where(np.isfinite(ita_r) & np.isfinite(gap)
                  & np.isfinite(per_pair['dice']))[0]
    order = ok[np.argsort(-ita_r[ok])]                  # light (high ITA) -> dark
    return [int(b[np.argmax(gap[b])]) for b in np.array_split(order, n) if len(b)]


@torch.no_grad()
def make_main_figure(model, rows, pair_idx, per_pig, chosen, inf, data_root, size, device,
                     path, title):
    """Diseased recipients with a healthy donor: pigmentation and texture swap of
    the same pair, plus disease (residual) maps and each row's Dice before / after."""
    plt = _plt()
    cols = ['Recipient', 'Donor', 'Pigmentation swap', 'Texture swap',
            '|residual| recipient', '|residual| pig. swap', '|residual| tex. swap']
    n = len(chosen)
    fig = plt.figure(figsize=(2.0 * len(cols), 2.6 * n))
    grid = fig.add_gridspec(2 * n, len(cols), height_ratios=[2.0, 0.6] * n,
                            hspace=0.08, wspace=0.04)
    printed = []
    for r, p in enumerate(chosen):
        ti, di = pair_idx[p]
        o = swap_batch(model, rows, [ti], [di], inf, data_root, size, device)
        tex = measure(o, 'texture')
        x_r = eu.load_rgb(Path(data_root) / rows[ti]['image'], size)
        x_d = eu.load_rgb(Path(data_root) / rows[di]['image'], size)
        lesion = (1 - o['keep_r'][0, 0].cpu().numpy()) > 0.5
        res = [residual_map(o[k])[0] for k in ('rho_R', 'rho_pig', 'rho_texture')]
        vmax = max(float(np.percentile(res[0], 99.5)), 1e-6)
        panels = [rgb(x_r), rgb(x_d), rgb(o['pig'][0]), rgb(o['texture'][0])] + res
        itas = {0: per_pig['ita_recipient'][p], 1: per_pig['ita_donor'][p],
                2: per_pig['ita_swap'][p]}
        for c, img in enumerate(panels):
            ax = fig.add_subplot(grid[2 * r, c])
            if c < 4:
                ax.imshow(img)
            else:
                ax.imshow(img, cmap='magma', vmin=0, vmax=vmax)
            if c != 1:
                _outline(ax, lesion)
            if c in itas:
                _ita_tag(ax, itas[c])
            if r == 0:
                ax.set_title(cols[c], fontsize=11)
            ax.set_xticks([]); ax.set_yticks([])
        before = per_pig['dice_ref'][p]
        cells = [[f'{before:.2f}', f'{per_pig["vis_dice_ref"][p]:.2f}'],
                 [f'{per_pig["dice"][p]:.2f}', f'{per_pig["vis_dice"][p]:.2f}'],
                 [f'{tex["dice"][0]:.2f}', f'{tex["vis_dice"][0]:.2f}']]
        tab_ax = fig.add_subplot(grid[2 * r + 1, 4:7])
        tab_ax.axis('off')
        tab = tab_ax.table(cellText=cells, rowLabels=['No swap', 'Pig. swap', 'Tex. swap'],
                           colLabels=['Soft lesion Dice', 'Visible-lesion Dice'],
                           loc='center', cellLoc='center')
        tab.auto_set_font_size(False)
        tab.set_fontsize(7)
        printed.append({'row': r + 1, 'recipient': rows[ti]['image'], 'donor': rows[di]['image'],
                        'ita_recipient': float(itas[0]), 'ita_donor': float(itas[1]),
                        'ita_pig_swap': float(itas[2]), 'dice_no_swap': float(before),
                        'dice_pig_swap': float(per_pig['dice'][p]),
                        'pattern_corr_pig_swap': float(per_pig['pattern_corr'][p]),
                        'dice_tex_swap': float(tex['dice'][0]),
                        'pattern_corr_tex_swap': float(tex['pattern_corr'][0])})
    fig.suptitle(f'{title}: diseased recipients, healthy donors (rows chosen by skin tone). '
                 f'Cyan: annotated lesion. Soft lesion Dice = 2·Σ(g·L)/(Σg+ΣL), '
                 f'g = gate probability, L = lesion; ideal = the no-swap value', fontsize=9)
    _save(fig, path)
    plt.close(fig)
    return printed


def success_score(per_pair, swap):
    """Only to rank gallery examples; 1 = ideal. Pigmentation / texture: mean of
    [follow of the swapped property, 1 - follow of the other]. Disease: mean of
    [after / donor's own soft Dice (capped at 1), max(pattern corr., 0)]."""
    if swap == 'disease':
        with np.errstate(invalid='ignore', divide='ignore'):
            kept = np.clip(per_pair['dice'] / per_pair['dice_ref'], 0, 1)
        return (kept + np.clip(per_pair['pattern_corr'], 0, None)) / 2
    moved, other = ('F_pig', 'F_tex') if swap == 'pig' else ('F_tex', 'F_pig')
    return (per_pair[moved] + 1 - per_pair[other]) / 2


RANK_BY = {'pig': 'F_pig', 'texture': 'F_tex', 'disease': 'vis_dice'}
RANK_LABEL = {'ratio': {'pig': 'pigmentation follow ratio', 'texture': 'texture follow ratio',
                        'disease': 'visible-lesion Dice'},
              'success': {sw: 'success score' for sw in ('pig', 'texture', 'disease')}}


def rank_score(per_pair, swap, rank_by):
    """What the gallery's percentile bands are taken over. 'ratio' (default): the
    swap's own follow ratio (pigmentation: F_pig, texture: F_tex; 1 = fully took
    the donor's). The disease swap has no ratio, so it uses its own metric, the
    visible-lesion Dice on the donor's lesion. 'success': success_score()."""
    if rank_by == 'success':
        return success_score(per_pair, swap)
    return np.asarray(per_pair[RANK_BY[swap]], dtype=float)


def pick_cases(score, rows, pair_idx, n, bands, seed):
    """n pairs from each percentile band of the score.

    Pairs are ranked best first; a pair's percentile is its rank / n_pairs * 100,
    so 0 = the best pair and 100 = the worst. bands: [(label, lo, hi), ...], each
    the pairs with lo <= percentile < hi. Within a band the order is a seeded
    random permutation, with distinct recipient patients first; no pair shown twice.
    Returns (pair, stem, label, percentile) tuples."""
    ok = np.where(np.isfinite(score))[0]
    if not len(ok):
        return []
    ranked = ok[np.argsort(-score[ok], kind='stable')]
    pct = {int(p): 100.0 * r / len(ranked) for r, p in enumerate(ranked)}
    rng = np.random.default_rng(seed)
    used = set()

    def take(order, n):
        first, rest = [], []
        seen = set()
        for p in order:
            p = int(p)
            if p in used:
                continue
            patient = rows[pair_idx[p][0]]['patient_id']
            (rest if patient in seen else first).append(p)
            seen.add(patient)
        picked = (first + rest)[:n]
        used.update(picked)
        return picked

    out = []
    for label, lo, hi in bands:
        band = ranked[int(round(lo / 100 * len(ranked))):int(round(hi / 100 * len(ranked)))]
        picked = take(rng.permutation(band), n)
        out += [(p, f'{label}_{i + 1:02d}', label, pct[p]) for i, p in enumerate(picked)]
    return out


# Gallery layout: every swap's panels are the same size, with the same gap between them.
# These are the numbers the 3-panel pigmentation / texture images always had (7.5 x 3.6 in
# canvas, matplotlib's default 0.125 / 0.1 side margins, wspace 0.04), so those images are
# unchanged; the 4-panel disease image gets a wider canvas instead of smaller panels.
GAL_H = 3.6                                            # canvas height, inches
GAL_LEFT, GAL_RIGHT = 0.125 * 7.5, 0.1 * 7.5           # side margins, inches
GAL_WSPACE = 0.04                                      # gap between panels / panel width
GAL_PANEL = 0.775 * 7.5 / (3 + 2 * GAL_WSPACE)         # panel width, inches (~1.89)
# per-pair numbers a gallery image prints (gallery.csv has them all)
GAL_KEYS = ('ita_recipient', 'ita_donor', 'ita_swap', 'ita_gap_after', 'ita_gap_before',
            'ssim_s_to_donor', 'ssim_s_to_donor_before', 'dice', 'dice_ref', 'vis_dice',
            'vis_dice_ref', 'F_pig', 'F_tex')


def gallery_figure(plt, n):
    """(fig, axes) with n panels GAL_PANEL inches wide, GAL_WSPACE apart, whatever n is."""
    w = GAL_LEFT + GAL_PANEL * (n + (n - 1) * GAL_WSPACE) + GAL_RIGHT
    fig, axes = plt.subplots(1, n, figsize=(w, GAL_H), squeeze=False)
    fig.subplots_adjust(left=GAL_LEFT / w, right=1 - GAL_RIGHT / w, wspace=GAL_WSPACE)
    return fig, axes


@torch.no_grad()
def draw_gallery_case(model, rows, ti, di, vals, swap, stem, group, lo, hi, pct, rank_label,
                      inf, data_root, size, device, out_dir, title):
    """One gallery image (stem.png / .pdf) for recipient ti and donor di. vals = this pair's
    numbers (GAL_KEYS); group, lo, hi, pct, rank_label = its band, as printed in the title."""
    plt = _plt()
    o = swap_batch(model, rows, [ti], [di], inf, data_root, size, device)
    v = lambda key: float(vals[key])
    les_r = (1 - o['keep_r'][0, 0].cpu().numpy()) > 0.5
    les_d = (1 - o['keep_d'][0, 0].cpu().numpy()) > 0.5
    x_r = eu.load_rgb(Path(data_root) / rows[ti]['image'], size)
    x_d = eu.load_rgb(Path(data_root) / rows[di]['image'], size)
    kind = lambda i: 'diseased' if rows[i]['label'] == '1' else 'healthy'
    cols = [f'Recipient ({kind(ti)})', f'Donor ({kind(di)})', NAME[swap]]
    panels = [rgb(x_r), rgb(x_d), rgb(o[swap][0])]
    outlines = [les_r, les_d, les_d if swap == 'disease' else les_r]
    lines = []
    if swap == 'pig':
        lines.append(f'Skin tone gap to donor: {v("ita_gap_after"):.1f}° ITA '
                     f'(was {v("ita_gap_before"):.1f}°)')
    elif swap == 'texture':
        lines.append(f'Texture match to donor (SSIM structure term): '
                     f'{v("ssim_s_to_donor"):.2f} (was {v("ssim_s_to_donor_before"):.2f})')
    else:
        cols += ["Visible change\nvs recipient's base"]
        # swap vs its disease-free base; the base depends only on (T, P), so it is
        # the recipient's own baseline - the same map the visible-lesion Dice uses
        panels += [delta_e_map(o['disease'], o['disease'] - o['rho_disease'])[0]]
        outlines += [les_d]
    if np.isfinite(v('dice')):
        mask = 'donor\'s' if swap == 'disease' else 'recipient\'s'
        lines.append(f'On the {mask} lesion: soft lesion Dice {v("dice"):.2f} (no swap '
                     f'{v("dice_ref"):.2f})    visible-lesion Dice {v("vis_dice"):.2f} '
                     f'(no swap {v("vis_dice_ref"):.2f})')
    fig, axes = gallery_figure(plt, len(cols))
    vmax = max(float(np.percentile(panels[3], 99.5)), 1e-6) if len(panels) > 3 else None
    for c, img in enumerate(panels):
        ax = axes[0, c]
        if c < 3:
            ax.imshow(img)
        elif c == 3:          # visible change only: dark -> bright green, rest black
            from matplotlib.colors import LinearSegmentedColormap
            greens = LinearSegmentedColormap.from_list('greens', ['#0b4a1a', '#3ddc5a'])
            greens.set_bad('black')
            shown = np.ma.masked_where(img <= VISIBLE_DE, img)
            im = ax.imshow(shown, cmap=greens, vmin=VISIBLE_DE,
                           vmax=max(float(np.percentile(img, 99)), 2 * VISIBLE_DE))
            # colorbar in an inset just outside the panel, so this panel stays
            # the same size as the others (bbox_inches='tight' keeps it in view)
            cb = fig.colorbar(im, cax=ax.inset_axes([1.04, 0.0, 0.06, 1.0]))
            cb.ax.tick_params(labelsize=9)
            cb.set_label('ΔE', fontsize=11)
        else:
            ax.imshow(img, cmap='magma', vmin=0, vmax=vmax)
        _outline(ax, outlines[c])
        if swap == 'pig':
            _ita_tag(ax, [v('ita_recipient'), v('ita_donor'), v('ita_swap')][c])
        ax.set_title(cols[c], fontsize=13)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f'{title}: {NAME[swap].lower()}, {group} example '
                 f'{stem.split("_")[1].lstrip("0")}\n{lo:g}-{hi:g}th percentile band of '
                 f'{rank_label} (this pair: {pct:.1f}; 0 = highest)',
                 fontsize=10, y=0.97)
    y = 0.06 + 0.05 * (len(lines) - 1)
    for t in lines:
        fig.text(0.5, y, t, ha='center', fontsize=9)
        y -= 0.05
    fv = lambda k: f'{v(k):.2f}' if np.isfinite(v(k)) else 'n/a'
    fig.text(0.5, y, f'Pig. follow {fv("F_pig")}    Tex. follow {fv("F_tex")}'
                     f'    (0 = stayed with recipient, 1 = took donor\'s)',
             ha='center', fontsize=9, color='0.35')
    fig.subplots_adjust(bottom=0.12 + 0.05 * len(lines), top=0.78)
    _save(fig, out_dir / stem)
    plt.close(fig)


def make_gallery(model, rows, pair_idx, per_pair, swap, n, bands, seed, inf, data_root, size,
                 device, out_dir, title, rank_by='ratio'):
    """One image per example. Each image prints only what can be checked by eye
    for that swap; the follow scores go on the last line."""
    score = rank_score(per_pair, swap, rank_by)
    out_dir.mkdir(parents=True, exist_ok=True)
    printed = []
    band_of = {label: (lo, hi) for label, lo, hi in bands}
    for p, stem, group, pct in pick_cases(score, rows, pair_idx, n, bands, seed):
        ti, di = pair_idx[p]
        vals = {k: float(per_pair[k][p]) for k in per_pair}
        lo, hi = band_of[group]
        draw_gallery_case(model, rows, ti, di, vals, swap, stem, group, lo, hi, pct,
                          RANK_LABEL[rank_by][swap], inf, data_root, size, device, out_dir,
                          title)
        printed.append({'image': f'{stem}.png', 'band': group, 'band_lo': lo, 'band_hi': hi,
                        'percentile_from_best': pct,
                        'recipient': rows[ti]['image'],
                        'recipient_label': rows[ti]['label'], 'donor': rows[di]['image'],
                        'donor_label': rows[di]['label'], 'rank_by': RANK_LABEL[rank_by][swap],
                        'rank_value': float(score[p]),
                        'success': float(success_score(per_pair, swap)[p]),
                        **vals})
    return printed


def redraw_galleries(model, rows, inf, data_root, size, device, run_out, title):
    """Redraw every image listed in run_out/gallery_<swap>_swap/gallery.csv: the same pairs,
    bands, percentiles and printed numbers as the run that wrote it (all read from the
    CSV); only the swapped images are decoded again. No other file is written."""
    where = {r['image']: i for i, r in enumerate(rows)}
    for sw in SWAPS:
        gdir = run_out / f'gallery_{sw}_swap'
        path = gdir / 'gallery.csv'
        if not path.exists():
            print(f'[{title}] no {path}; {sw} gallery not redrawn', flush=True)
            continue
        with path.open(newline='') as f:
            recs = list(csv.DictReader(f))
        need = {'image', 'band', 'band_lo', 'band_hi', 'percentile_from_best', 'recipient',
                'donor', 'rank_by', *GAL_KEYS}
        if recs and need - set(recs[0]):
            raise SystemExit(f'{path}: missing columns {sorted(need - set(recs[0]))}')
        for r in recs:
            for k in ('recipient', 'donor'):
                if r[k] not in where:
                    raise SystemExit(f'{path}: {k} {r[k]} is not in this run\'s split(s)')
            draw_gallery_case(model, rows, where[r['recipient']], where[r['donor']],
                              {k: float(r[k]) for k in GAL_KEYS}, sw, Path(r['image']).stem,
                              r['band'], float(r['band_lo']), float(r['band_hi']),
                              float(r['percentile_from_best']), r['rank_by'], inf, data_root,
                              size, device, gdir, title)
        print(f'[{title}] redrew {len(recs)} {sw} gallery images in {gdir}', flush=True)


# ============================================================================
# Main
# ============================================================================

def write_csv(path, records):
    cols = list(dict.fromkeys(k for r in records for k in r))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(records)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', action='append', required=True, help='NAME=vae_inference output dir')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--splits', nargs='+', default=['test'])
    ap.add_argument('--pairs', type=int, default=512, help='pairs per swap')
    ap.add_argument('--min_ita_gap', type=float, default=10.0,
                    help='minimum tone gap (deg ITA, real inputs) between recipient and donor')
    ap.add_argument('--fig_rows', type=int, default=3)
    ap.add_argument('--gallery_n', type=int, default=10,
                    help='examples per percentile band in each swap gallery')
    ap.add_argument('--best_band', type=float, nargs=2, default=[10, 20], metavar=('LO', 'HI'),
                    help='success-score percentile band (0 = best pair) for "best" examples')
    ap.add_argument('--average_band', type=float, nargs=2, default=[40, 60],
                    metavar=('LO', 'HI'), help='percentile band for "average" examples')
    ap.add_argument('--worst_band', type=float, nargs=2, default=[80, 90], metavar=('LO', 'HI'),
                    help='percentile band for "worst" examples')
    ap.add_argument('--bands', nargs='+', choices=['best', 'average', 'worst'],
                    default=['average'],
                    help='which percentile bands get gallery images (default: average only)')
    ap.add_argument('--rank_by', choices=['ratio', 'success'], default='ratio',
                    help='ratio: each swap\'s own follow ratio (disease: visible-lesion '
                         'Dice); success: the combined success score')
    ap.add_argument('--n_perm', type=int, default=10000,
                    help='sign flips per permutation test (exact when 2^patients is fewer)')
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--path_map', action='append', default=[], metavar='OLD=NEW')
    ap.add_argument('--redraw_galleries', action='store_true',
                    help='only redraw the gallery images listed in each run\'s '
                         'gallery_<swap>_swap/gallery.csv (same pairs and numbers); '
                         'nothing is recomputed and no table or CSV is rewritten')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    bands = [('best', *a.best_band), ('average', *a.average_band), ('worst', *a.worst_band)]
    bands = [b for b in bands if b[0] in a.bands]
    for label, lo, hi in bands:
        if not 0 <= lo < hi <= 100:
            ap.error(f'--{label}_band needs 0 <= LO < HI <= 100, got {lo:g} {hi:g}')
    eu.add_path_maps(a.path_map)
    device = torch.device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)

    pairs, summaries, texts = None, [], []
    for entry in a.run:
        name, path = entry.split('=', 1)
        inf = Path(path)
        rows, config = eu.read_run(inf, a.splits)
        rows.sort(key=lambda r: (r['split'], r['image']))
        data_root, size = config['data_root'], eu.image_size(config)
        model, epoch = eu.load_decoder(config, device)
        if a.redraw_galleries:
            print(f'[{name}] epoch {epoch}: redrawing galleries only', flush=True)
            redraw_galleries(model, rows, inf, data_root, size, device, a.out / name, name)
            continue
        if pairs is None:          # sampled once, from the first run: same pairs for all
            ita = input_ita(rows, data_root, size)
            # every set needs a tone gap, so tone leakage is measurable in every row
            pairs = {'pig': make_pairs(rows, ita, a.pairs, a.min_ita_gap, a.seed, 'any', 'healthy'),
                     'texture': make_pairs(rows, ita, a.pairs, a.min_ita_gap, a.seed + 1,
                                           'any', 'any'),
                     'disease': make_pairs(rows, ita, a.pairs, a.min_ita_gap, a.seed + 2,
                                           'any', 'diseased')}
            print(', '.join(f'{len(v)} {k} pairs' for k, v in pairs.items()), flush=True)
        where = {r['image']: i for i, r in enumerate(rows)}
        idx = {k: [(where[t], where[d]) for t, d in v if t in where and d in where]
               for k, v in pairs.items()}
        print(f'[{name}] epoch {epoch}', flush=True)

        per = {sw: run_pairs(model, rows, idx[sw], sw, inf, data_root, size, device,
                             a.batch_size) for sw in SWAPS}
        groups = {sw: np.array([rows[t]['patient_id'] for t, _ in idx[sw]]) for sw in SWAPS}
        labels = {sw: [rows[t]['label'] for t, _ in idx[sw]] for sw in SWAPS}

        run_out = a.out / name
        run_out.mkdir(parents=True, exist_ok=True)
        for sw in SWAPS:
            write_csv(run_out / f'pairs_{sw}.csv', [
                {'recipient': rows[t]['image'], 'recipient_label': rows[t]['label'],
                 'donor': rows[d]['image'], 'donor_label': rows[d]['label'],
                 'recipient_patient': g, **{m: float(v[i]) for m, v in per[sw].items()}}
                for i, ((t, d), g) in enumerate(zip(idx[sw], groups[sw]))])
        dis_idx = [i for i, r in enumerate(rows)
                   if r['label'] == '1' and (r.get('mask') or '').strip()]
        removal = measure_removal(model, rows, dis_idx, inf, data_root, size, device,
                                  a.batch_size)
        rem_groups = np.array([rows[i]['patient_id'] for i in dis_idx])
        write_csv(run_out / 'removal.csv', [
            {'image': rows[i]['image'], 'patient': rows[i]['patient_id'],
             **{k: float(v[j]) for k, v in removal.items()}} for j, i in enumerate(dis_idx)])
        s = summarize(per, groups, labels, removal, rem_groups, a.n_perm)
        summaries.append({'run': name, 'epoch': epoch, **s})
        texts.append(table_text(name, epoch, s, a.splits))
        print(texts[-1], flush=True)

        chosen = pick_by_tone(per['pig'], a.fig_rows)
        if chosen:
            printed = make_main_figure(model, rows, idx['pig'], per['pig'], chosen, inf,
                                       data_root, size, device, run_out / 'factor_swaps', name)
            write_csv(run_out / 'figure_rows.csv', printed)
        for k, sw in enumerate(SWAPS):
            gdir = run_out / f'gallery_{sw}_swap'
            shown = make_gallery(model, rows, idx[sw], per[sw], sw, a.gallery_n, bands,
                                 a.seed + k, inf, data_root, size, device, gdir, name,
                                 a.rank_by)
            write_csv(gdir / 'gallery.csv', shown)

    if a.redraw_galleries:
        return
    write_csv(a.out / 'summary.csv', summaries)
    (a.out / 'summary.txt').write_text(READ_ME + '\n\n' + '\n\n\n'.join(texts) + '\n',
                                       encoding='utf-8')
    print(f'Saved {a.out / "summary.csv"}, {a.out / "summary.txt"} and per-run figures.')


if __name__ == '__main__':
    main()
