import contextlib
import csv
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF
from torchvision.utils import save_image
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA

from transplant import transplant_batch


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class Sets(Dataset):
    """Patches grouped by set_id = (patient, body region)."""
    def __init__(self, root, split, k, size, seed):
        self.root = Path(root)
        self.split = split
        self.k = k
        self.size = size
        self.seed = seed
        groups = defaultdict(list)
        with (self.root / 'XXXX-34').open(newline='') as f:
            for r in csv.DictReader(f):
                if r['split'] == split:
                    groups[r['set_id']].append(r)
        self.groups = groups
        self.keys = sorted(groups)
        self.set_ids = {key: i for i, key in enumerate(self.keys)}
        self.patient_ids = {
            patient: i for i, patient in enumerate(sorted({
                row['patient_id'] for rows in groups.values() for row in rows
            }))
        }
        for key, rows in groups.items():
            assert len({(r['patient_id'], r['body_region']) for r in rows}) == 1, key
        if not self.keys:
            raise ValueError(f'No {split} sets in metadata')
        if split != 'train':
            self.items = [(key, r) for key in self.keys for r in groups[key]]
        else:
            self.set_epoch(0)

    def set_epoch(self, epoch):
        if self.split != 'train':
            return
        rng = random.Random(self.seed + epoch)
        self.train_groups = []
        for key in self.keys:
            rows = self.groups[key]
            pos = [r for r in rows if int(r['label'])]
            neg = [r for r in rows if not int(r['label'])]
            rng.shuffle(pos); rng.shuffle(neg)
            ordered = []
            while pos or neg:
                if pos: ordered.append(pos.pop())
                if neg: ordered.append(neg.pop())
            self.train_groups.extend(
                (key, ordered[i:i + self.k]) for i in range(0, len(ordered), self.k))
        rng.shuffle(self.train_groups)

    def __len__(self):
        return len(self.train_groups) if self.split == 'train' else len(self.items)

    def _read(self, r):
        with Image.open(self.root / r['image']) as im:
            im = im.convert('RGB')
            im = TF.resize(im, [self.size, self.size])
            x = TF.to_tensor(im)
        # Explicit None/empty check: `0.0 or r['label']` would wrongly map a
        # zero-erythema diseased crop to coverage 1.0 (0.0 is falsy).
        ef = r.get('erythema_fraction')
        coverage = float(ef) if ef not in (None, '') else float(r['label'])
        mask = torch.full((1, self.size, self.size), float('nan'))
        if r.get('mask'):
            with Image.open(self.root / r['mask']) as mk:
                mk = TF.resize(mk.convert('L'), [self.size, self.size],
                               interpolation=TF.InterpolationMode.NEAREST)
                mask = (TF.to_tensor(mk) > 0.5).float()
        ita = float(r['ita']) if r.get('ita') else float('nan')
        return x, float(r['label']), coverage, mask, ita

    def __getitem__(self, i):
        if self.split != 'train':
            key, row = self.items[i]
            x, y, cov, m, ita = self._read(row)
            return (x, torch.tensor(y), torch.tensor(cov), m,
                    self.set_ids[key], self.patient_ids[row['patient_id']],
                    torch.tensor(ita))
        key, selected = self.train_groups[i]
        samples = [self._read(row) for row in selected]
        return (
            torch.stack([s[0] for s in samples]),
            torch.tensor([s[1] for s in samples]),
            torch.tensor([s[2] for s in samples]),
            torch.stack([s[3] for s in samples]),
            self.set_ids[key],
            self.patient_ids[selected[0]['patient_id']],
            torch.tensor([s[4] for s in samples]))


def collate_groups(batch):
    xs, ys, covs, ms, set_ids, patient_ids, itas = zip(*batch)
    return (
        torch.cat(xs), torch.cat(ys), torch.cat(covs), torch.cat(ms),
        torch.cat([torch.full((len(xs[i]),), set_ids[i], dtype=torch.long)
                   for i in range(len(batch))]),
        torch.cat([torch.full((len(xs[i]),), patient_ids[i], dtype=torch.long)
                   for i in range(len(batch))]),
        torch.cat(itas),
    )


def make_flat_eval_dataset(data_root, split, set_size, size, seed):
    ds = Sets(data_root, split, set_size, size, seed)
    ds.split = 'val'
    ds.items = [(k, r) for k in ds.keys for r in ds.groups[k]]
    return ds


class UnlabeledPatches(Dataset):
    """Unknown disease status; never assign healthy labels."""
    def __init__(self, root, split, size, min_skin=0.8,
                 exclude_patients=frozenset(), exclude_photos=frozenset()):
        self.root = Path(root)
        self.size = size
        rows, dropped = [], 0
        with (self.root / 'XXXX-34').open(newline='') as f:
            for r in csv.DictReader(f):
                if r['split'] != split:
                    continue
                if r['patient_id'] in exclude_patients or (r.get('source_photo') or '') in exclude_photos:
                    dropped += 1
                    continue
                if float(r.get('skin_fraction') or 1.0) < min_skin:
                    continue
                rows.append(r)
        if not rows:
            raise ValueError(f'No unlabeled {split} rows after filtering')
        self.items = rows
        self.patient_ids = {v: i for i, v in enumerate(sorted({r['patient_id'] for r in rows}))}
        self.set_ids = {v: i for i, v in enumerate(sorted({r['set_id'] for r in rows}))}
        print(f'[unlabeled {split}] kept {len(rows)} patches; dropped {dropped} for leakage')

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r = self.items[i]
        with Image.open(self.root / r['image']) as im:
            x = TF.to_tensor(TF.resize(im.convert('RGB'), [self.size, self.size]))
        nan = float('nan')
        return (x, torch.tensor(nan), torch.tensor(nan),
                torch.full((1, self.size, self.size), nan),
                self.set_ids[r['set_id']], self.patient_ids[r['patient_id']])


def split_index(root):
    idx = defaultdict(lambda: {'patients': set(), 'photos': set()})
    with (Path(root) / 'XXXX-34').open(newline='') as f:
        for r in csv.DictReader(f):
            idx[r['split']]['patients'].add(r['patient_id'])
            if r.get('source_photo'):
                idx[r['split']]['photos'].add(r['source_photo'])
    return idx


# --------------------------------------------------------------------------- #
# LPIPS (frozen, held OUTSIDE the model: never in the optimizer / checkpoints)
# --------------------------------------------------------------------------- #
_LPIPS_NETS = {}


def lpips_dist(a, b):
    """Per-sample LPIPS(alex) distance, [B]. Inputs in [0,1]; gradients flow
    through the inputs, the network itself is frozen. Lazily built per device."""
    key = str(a.device)
    if key not in _LPIPS_NETS:
        try:
            import lpips
        except ImportError as e:
            raise RuntimeError(
                'The unified reconstruction loss needs the `lpips` package: '
                'pip install lpips') from e
        net = lpips.LPIPS(net='alex', verbose=False).to(a.device).eval()
        for p in net.parameters():
            p.requires_grad_(False)
        _LPIPS_NETS[key] = net
    return _LPIPS_NETS[key](a * 2 - 1, b * 2 - 1).flatten()


# --------------------------------------------------------------------------- #
# Unified reconstruction loss (ONE knob: w_rec)
# --------------------------------------------------------------------------- #
def unified_recon_loss(recon, base, gate, x, y):
    """Single reconstruction objective, entirely MASK-FREE:

      1. full recon:  0.5*(L1 + LPIPS)(recon, x).
      2. baseline tone anchor:
         - healthy patches (label only, no mask): 0.5*(L1 + LPIPS)(base, x)
           -- B must reproduce the patient's true healthy tone, perceptually.
         - diseased patches: (1 - gate.detach())-weighted L1(base, x)
           -- B tracks x where the model itself sees no lesion; where the gate
           is open, B is free to inpaint pseudo-healthy skin.

    gate is detached in the base weighting above. The gate is still inside recon
    (= B + G*delta), so term 1 does train it unless the model is built with
    gate_recon_grad=0 (--gate_recon_grad 0); only then does gate_loss alone own it.
    """
    g = gate.detach()
    C = x.shape[1]
    l1_full = F.l1_loss(recon, x)
    lp_full = lpips_dist(recon, x).mean()
    total = 0.5 * (l1_full + lp_full)
    sub = {'rec_l1': l1_full, 'rec_lpips': lp_full}

    healthy = y <= 0.5
    if healthy.any():
        b_l1 = F.l1_loss(base[healthy], x[healthy])
        b_lp = lpips_dist(base[healthy], x[healthy]).mean()
        sub['rec_base_h'] = 0.5 * (b_l1 + b_lp)
        total = total + sub['rec_base_h']
    dis = ~healthy
    if dis.any():
        keep = 1 - g[dis]
        b_l1_d = ((base[dis] - x[dis]).abs() * keep).sum() \
            / (keep.sum() * C).clamp(min=1)
        sub['rec_base_d'] = 0.5 * b_l1_d
        total = total + sub['rec_base_d']
    return total, sub


def unified_recon_loss_unlabeled(recon, x):
    """Unlabeled branch of the same objective: plain 0.5*(L1 + LPIPS) on the
    full reconstruction (no label/gate assumptions)."""
    l1 = F.l1_loss(recon, x)
    lp = lpips_dist(recon, x).mean()
    return 0.5 * (l1 + lp), {'u_rec_l1': l1, 'u_rec_lpips': lp}


# --------------------------------------------------------------------------- #
# Contrastive losses
# --------------------------------------------------------------------------- #
def pig_contrastive(pig, y, set_ids, patient_ids, temp=0.2):
    """Pigmentation SupCon. Anchors: every labeled patch. Positives: HEALTHY
    patches of the same set (same patient and body region), so a diseased
    anchor is pulled toward its own healthy tone. Negatives: other patients."""
    emb = F.normalize(pig, dim=1)
    sim = emb @ emb.T / temp
    eye = torch.eye(len(emb), dtype=torch.bool, device=emb.device)
    pos = (set_ids[:, None] == set_ids[None, :]) & ~eye & (y[None, :] <= 0.5)
    neg = patient_ids[:, None] != patient_ids[None, :]
    allowed = pos | neg
    valid = pos.any(1) & neg.any(1)
    if not valid.any():
        return pig.sum() * 0
    sim = sim.masked_fill(~allowed, -1e4)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -(logp * pos).sum(1)[valid].div(pos.sum(1)[valid]).mean()


def disease_contrastive(mu, y, coverage, temp=0.2, coverage_tol=0.20,
                        min_coverage=0.0):
    """Disease SupCon on the pooled disease vector (see _supcon_core)."""
    z = F.normalize(mu, dim=1)
    return _supcon_core(z, y, coverage, temp, coverage_tol, min_coverage, mu)


def _supcon_core(z, y, coverage, temp, coverage_tol, min_coverage, zero_ref):
    sim = z @ z.T / temp
    pos_label = y > 0.5
    confident = pos_label & (coverage >= min_coverage)
    similar = (coverage[:, None] - coverage[None, :]).abs() <= coverage_tol
    eye = torch.eye(len(y), device=y.device, dtype=torch.bool)
    positives = confident[:, None] & confident[None, :] & similar & ~eye
    negatives = confident[:, None] & (~pos_label[None, :])
    allowed = positives | negatives
    valid = positives.any(1) & negatives.any(1)
    if not valid.any():
        return zero_ref.sum() * 0
    sim = sim.masked_fill(~allowed, -1e4)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -((logp * positives).sum(1)[valid] / positives.sum(1)[valid]).mean()


def disease_map_descriptor(mu, masks, desc='meanstd', eps=1e-6):
    """Region-pooled descriptor of the raw disease map (see try8 notes)."""
    B, C, h, w = mu.shape
    has_mask = ~masks.flatten(1).isnan().any(1)
    mk = torch.nan_to_num(masks, nan=0.0)
    reg = (F.adaptive_max_pool2d(mk, h) > 0).float()
    use_global = (~has_mask) | (reg.flatten(1).sum(1) < 1)
    reg = torch.where(use_global[:, None, None, None],
                      torch.ones_like(reg), reg)
    wsum = reg.sum((2, 3)).clamp(min=1)
    mean = (mu * reg).sum((2, 3)) / wsum
    if desc == 'mean':
        return mean
    var = (mu.pow(2) * reg).sum((2, 3)) / wsum - mean.pow(2)
    std = var.clamp(min=0).add(eps).sqrt()
    return torch.cat([mean, std], dim=1)


def disease_contrastive_map(mu_map, masks, y, coverage, temp=0.2,
                            coverage_tol=0.20, min_coverage=0.0,
                            desc='meanstd'):
    d = disease_map_descriptor(mu_map, masks, desc=desc)
    z = F.normalize(d, dim=1)
    return _supcon_core(z, y, coverage, temp, coverage_tol, min_coverage, mu_map)


def disease_contrastive_dense(mu_map, masks, y, coverage, temp=0.2,
                              coverage_tol=0.20, min_coverage=0.0,
                              tokens_per_patch=16):
    """Patch-wise dense disease SupCon (see try8 notes)."""
    B, C, h, w = mu_map.shape
    device = mu_map.device
    has_mask = ~masks.flatten(1).isnan().any(1)
    mk = torch.nan_to_num(masks, nan=0.0)
    reg = (F.adaptive_max_pool2d(mk, h) > 0).float().flatten(2)[:, 0]
    flat = mu_map.flatten(2)
    feats, tok_y, tok_cov, tok_patch = [], [], [], []
    for b in range(B):
        pool = (reg[b] > 0).nonzero(as_tuple=True)[0] \
            if (has_mask[b] and reg[b].sum() >= 1) \
            else torch.arange(h * w, device=device)
        k = min(tokens_per_patch, pool.numel())
        sel = pool[torch.randint(pool.numel(), (k,), device=device)]
        feats.append(flat[b, :, sel].T)
        tok_y.append(y[b].expand(k))
        tok_cov.append(coverage[b].expand(k))
        tok_patch.append(torch.full((k,), b, device=device))
    z = F.normalize(torch.cat(feats, 0), dim=1)
    ty, tc, tp = torch.cat(tok_y), torch.cat(tok_cov), torch.cat(tok_patch)
    sim = z @ z.T / temp
    pos_label = ty > 0.5
    confident = pos_label & (tc >= min_coverage)
    similar = (tc[:, None] - tc[None, :]).abs() <= coverage_tol
    same_patch = tp[:, None] == tp[None, :]
    positives = confident[:, None] & confident[None, :] & similar & ~same_patch
    negatives = confident[:, None] & (~pos_label[None, :])
    allowed = positives | negatives
    valid = positives.any(1) & negatives.any(1)
    if not valid.any():
        return mu_map.sum() * 0
    sim = sim.masked_fill(~allowed, -1e4)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -((logp * positives).sum(1)[valid] / positives.sum(1)[valid]).mean()


# --------------------------------------------------------------------------- #
# Gate / tone losses (mask-tolerant; no-op without masks)
# --------------------------------------------------------------------------- #
def soft_dice_loss(logits, mask, fn_weight=0.5, smooth=1.0):
    p = torch.sigmoid(logits)
    dims = tuple(range(1, p.dim()))
    tp = (p * mask).sum(dims)
    fp = (p * (1 - mask)).sum(dims)
    fn = ((1 - p) * mask).sum(dims)
    a, b = 1.0 - fn_weight, fn_weight
    ti = (tp + smooth) / (tp + a * fp + b * fn + smooth)
    return (1 - ti).mean()


def gate_loss(gate_logits, masks, y, sparse_w=0.05, dice_mix=0.0, fn_weight=0.5):
    """Gate supervision: healthy -> 0 (labels only); masked diseased ->
    BCE/Dice blend inside mask + sparsity outside; unmasked diseased ->
    sparsity only. Degrades gracefully when no masks exist."""
    has_mask = ~masks.flatten(1).isnan().any(1)
    mk = torch.nan_to_num(masks, nan=0.0)
    healthy = y <= 0.5
    dis = ~healthy
    terms = []
    if healthy.any():
        lg = gate_logits[healthy]
        terms.append(F.binary_cross_entropy_with_logits(lg, torch.zeros_like(lg)))
    dm = dis & has_mask
    if dm.any():
        lg, m = gate_logits[dm], mk[dm]
        bce_in = F.binary_cross_entropy_with_logits(lg, torch.ones_like(lg),
                                                    reduction='none')
        bce_in = (bce_in * m).sum() / m.sum().clamp(min=1)
        if dice_mix > 0:
            dice_in = soft_dice_loss(lg, m, fn_weight=fn_weight)
            inside = (1 - dice_mix) * bce_in + dice_mix * dice_in
        else:
            inside = bce_in
        terms.append(inside)
        terms.append(sparse_w * (torch.sigmoid(lg) * (1 - m)).mean())
    dn = dis & ~has_mask
    if dn.any():
        terms.append(sparse_w * torch.sigmoid(gate_logits[dn]).mean())
    return sum(terms) if terms else gate_logits.sum() * 0


def tone_prior(base, x, masks, y):
    """Mean colour of B inside the lesion should match the patch's OWN
    surrounding skin -- cheap pseudo-healthy fill prior. No-op without masks."""
    has_mask = ~masks.flatten(1).isnan().any(1)
    dm = (y > 0.5) & has_mask
    zero = base.sum() * 0
    if not dm.any():
        return zero
    mk = torch.nan_to_num(masks, nan=0.0)[dm]
    npx_in = mk.sum((1, 2, 3))
    npx_out = (1 - mk).sum((1, 2, 3))
    use = (npx_in > 16) & (npx_out > 16)
    if not use.any():
        return zero
    b_in = (base[dm] * mk).sum((2, 3)) / mk.sum((2, 3)).clamp(min=1)
    x_out = (x[dm] * (1 - mk)).sum((2, 3)) / (1 - mk).sum((2, 3)).clamp(min=1)
    return (b_in[use] - x_out[use]).abs().mean()


def loss_terms(o, x, y, coverage, masks, set_ids, patient_ids, args):
    # ---- ONE unified reconstruction term (single knob: w_rec) ------------- #
    rec, rec_sub = unified_recon_loss(o['recon'], o['base'], o['gate'], x, y)

    cls = F.binary_cross_entropy_with_logits(o['logit'], y)
    _dtgt = getattr(args, 'dcon_target', 'pooled')
    if _dtgt == 'dense' and o.get('mu') is not None and o['mu'].dim() == 4:
        dcon = disease_contrastive_dense(
            o['mu'], masks, y, coverage,
            coverage_tol=getattr(args, 'dcon_coverage_tol', 0.20),
            min_coverage=getattr(args, 'dcon_min_coverage', 0.0),
            tokens_per_patch=getattr(args, 'dcon_tokens', 16))
    elif _dtgt == 'map' and o.get('mu') is not None and o['mu'].dim() == 4:
        dcon = disease_contrastive_map(
            o['mu'], masks, y, coverage,
            coverage_tol=getattr(args, 'dcon_coverage_tol', 0.20),
            min_coverage=getattr(args, 'dcon_min_coverage', 0.0),
            desc=getattr(args, 'dcon_desc', 'meanstd'))
    else:
        dcon = disease_contrastive(
            o['disease_vec'], y, coverage,
            coverage_tol=getattr(args, 'dcon_coverage_tol', 0.20),
            min_coverage=getattr(args, 'dcon_min_coverage', 0.0))
    disease = cls + args.w_dcon * dcon
    pigc = pig_contrastive(o['pig'], y, set_ids, patient_ids)

    # 'seg_gate' (training with --zd_gate_grad > 0): same logits, but on masked
    # diseased patches the gate loss also reaches z (scaled); see Model.forward
    gate_l = gate_loss(o.get('seg_gate', o['seg']), masks, y,
                       dice_mix=getattr(args, 'gate_dice_mix', 0.0),
                       fn_weight=getattr(args, 'gate_fn_weight', 0.5))
    tone_l = tone_prior(o['base'], x, masks, y)

    terms = {'rec': rec, **rec_sub, 'cls': cls, 'disease': disease,
             'dcon': dcon, 'pig_con': pigc, 'gate': gate_l, 'tone': tone_l}

    weighted = [(args.w_rec, rec), (1.0, cls), (args.w_dcon, dcon),
                (args.w_pig, pigc), (args.w_gate, gate_l), (args.w_tone, tone_l)]
    total = sum(w * t for w, t in weighted if w != 0)

    w_tc = getattr(args, 'w_tcons', 0.0)
    if w_tc > 0 and 'skin_alt' in o:
        tc = texture_consistency(o['skin_raw'], o['skin_alt'])
        terms['tcons'] = tc
        total = total + w_tc * tc
    return total, terms


def texture_consistency(t1, t2, eps=1e-6):
    """Pi-model-style consistency between texture maps of two views."""
    num = (t1 - t2).pow(2).flatten(1).sum(1)
    den = (t1.pow(2) + t2.pow(2)).flatten(1).sum(1) + eps
    return (num / den).mean()


# --------------------------------------------------------------------------- #
# try10: lesion transplantation (real same-set lesions onto healthy patches)
# --------------------------------------------------------------------------- #
_INJ_KEYS = ('inj', 'inj_base_l1', 'inj_base_lpips', 'inj_rec_l1', 'inj_rec_lpips',
             'inj_dice', 'inj_lat')
_SWAP_KEYS = ('inj_swap_l1', 'inj_swap_lpips', 'inj_swap_dice')


def _supervised_swap(model, x_h, t_h, p_h, mu_inj, x_inj):
    """The transplant as a ground-truth DISEASE SWAP. A swap decodes the
    recipient's own healthy features with another image's disease code,
    D(T_r, P_r, Z_d) (as factor_swaps does); here the code comes from the
    transplanted image x' and the exact result is x' itself:

        x_swap = compose(x_h, head(h(T_h, P_h), Z_d(x')))   vs   x'

    h(T_h, P_h) is computed without gradient from the healthy recipient, so it holds
    no lesion: everything the residual adds, texture included, has to come through
    Z_d(x'). The target change x' - x_h is zero outside the lesion and only the lesion
    inside, so nothing here rewards Z_d for carrying the recipient's tone or healthy
    texture. Gradient: disease encoder (mu_inj is the raw, attached code) + disease
    head (dis_film, res_head). Not T, P, the decoder trunk or the baseline."""
    with torch.no_grad():
        h_h = model.features(t_h, p_h)
    g_logit, delta = model._disease_head(h_h, mu_inj)
    x_swap, _ = model.compose(x_h, g_logit, delta)
    return x_swap, g_logit


def transplant_loss(model, o, x, y, masks, set_ids, ratio, fn_weight=0.5,
                    generator=None, zd_grad_scale=0.0, swap='off'):
    """Transplant real lesions from diseased donors onto healthy recipients of the
    same set (same patient and body part) in this batch (see transplant.py), then
    run the model on the transplanted images x':

        loss = 0.5 * (L1 + LPIPS)(B(x'), x_h)          baseline removes the lesion
             + 0.5 * (L1 + LPIPS)(X_hat(x'), x')        full recon keeps it
             + soft Dice(sigma(G(x')), transplanted mask)
             + 0.5 * [tcons(T(x'), T_h) + tcons(P(x'), P_h)]   factors ignore it

    x_h is the real recipient, so B(x') has an exact pixel-aligned target.

    Disease encoder: z is detached in the model, so by default no term here trains
    it. With zd_grad_scale > 0 (training only) the mask Dice ALONE reaches it,
    scaled: the gate is recomputed with z = mu (same value, gradient x scale; see
    Model.forward 'seg_gate'). The mask is a tone-free target, so Dis learns where
    the lesion is without being rewarded for correcting the baseline's tone; the
    two reconstruction terms stay detached from Dis.

    ratio: target fraction of the batch's healthy patches that get a transplant
    (capped by how many have an eligible same-set donor in the batch).
    Always returns every key, zeros when nothing could be transplanted, so the
    epoch averages are per batch.

    swap ('off' | 'metric' | 'loss', see _supervised_swap):
      'off'     as above (every run before --inj_swap).
      'metric'  also report inj_swap_* (no gradient): how well a disease swap
                reproduces the transplant. Validation uses it for every run.
      'loss'    --inj_swap: the swap term REPLACES the full-recon term, so the
                number of terms is unchanged:
                  0.5 * (L1 + LPIPS)(x_swap, x')   instead of   0.5 * (L1 + LPIPS)(X_hat(x'), x')
                It is the only term that trains Z_d on appearance (keep Z_d detached
                elsewhere, i.e. no --no_detach_mu). inj_rec_* and inj_swap_dice are
                still reported, without gradient.
    """
    assert swap in ('off', 'metric', 'loss')
    keys = _INJ_KEYS + (_SWAP_KEYS if swap != 'off' else ())
    tp = transplant_batch(x, y, masks, set_ids, ratio, generator=generator)
    zero = x.sum() * 0
    if tp is None:
        return zero, {**{k: zero.detach() for k in keys},
                      'inj_rate': zero.detach()}
    h, x_inj, m = tp['recipient'], tp['image'], tp['mask']
    t_h, p_h = o['skin'][h].detach(), o['pig'][h].detach()
    sel = torch.ones(len(x_inj), dtype=torch.bool, device=x_inj.device)
    o2 = model(x_inj, zd_grad=sel, zd_grad_scale=zd_grad_scale)
    b_l1 = F.l1_loss(o2['base'], x[h])
    b_lp = lpips_dist(o2['base'], x[h]).mean()
    with torch.no_grad() if swap == 'loss' else contextlib.nullcontext():
        r_l1 = F.l1_loss(o2['recon'], x_inj)
        r_lp = lpips_dist(o2['recon'], x_inj).mean()
    dice = soft_dice_loss(o2.get('seg_gate', o2['seg']), m, fn_weight=fn_weight)
    lat = texture_consistency(o2['skin'], t_h) + texture_consistency(o2['pig'], p_h)
    parts = {}
    if swap != 'off':
        with torch.no_grad() if swap == 'metric' else contextlib.nullcontext():
            x_swap, g_sw = _supervised_swap(model, x[h], t_h, p_h, o2['mu'], x_inj)
            s_l1 = F.l1_loss(x_swap, x_inj)
            s_lp = lpips_dist(x_swap, x_inj).mean()
        with torch.no_grad():
            s_dice = soft_dice_loss(g_sw, m, fn_weight=fn_weight)
        parts = {'inj_swap_l1': s_l1, 'inj_swap_lpips': s_lp, 'inj_swap_dice': s_dice}
    keep = 0.5 * (s_l1 + s_lp) if swap == 'loss' else 0.5 * (r_l1 + r_lp)
    total = 0.5 * (b_l1 + b_lp) + keep + dice + 0.5 * lat
    return total, {'inj': total, 'inj_base_l1': b_l1, 'inj_base_lpips': b_lp,
                   'inj_rec_l1': r_l1, 'inj_rec_lpips': r_lp, 'inj_dice': dice,
                   'inj_lat': lat, **parts, 'inj_rate': torch.tensor(tp['rate'])}


def unlabeled_loss_terms(o, x, args):
    """Unlabeled branch of the unified reconstruction loss (+ optional
    texture consistency); no healthy/disease assumptions."""
    rec, rec_sub = unified_recon_loss_unlabeled(o['recon'], x)
    total, parts = args.w_rec * rec, {'u_rec': rec, **rec_sub}
    w_tc = getattr(args, 'w_tcons', 0.0)
    if w_tc > 0 and 'skin_alt' in o:
        tc = texture_consistency(o['skin_raw'], o['skin_alt'])
        parts['u_tcons'] = tc
        total = total + w_tc * tc
    return total, parts


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
def laplacian_energy_ratio(recon, x):
    kernel = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]],
                          device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
    def lap(t):
        c = t.shape[1]
        return F.conv2d(t, kernel.repeat(c, 1, 1, 1), padding=1, groups=c)
    return (lap(recon).pow(2).mean() / lap(x).pow(2).mean().clamp(min=1e-8)).item()


def gradient_cosine_similarity(recon, x):
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                      device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    def grad(t):
        c = t.shape[1]
        gx = F.conv2d(t, kx.repeat(c, 1, 1, 1), padding=1, groups=c)
        gy = F.conv2d(t, ky.repeat(c, 1, 1, 1), padding=1, groups=c)
        return gx, gy
    gx_r, gy_r = grad(recon)
    gx_x, gy_x = grad(x)
    num = gx_r * gx_x + gy_r * gy_x
    den = (torch.sqrt(gx_r**2 + gy_r**2) * torch.sqrt(gx_x**2 + gy_x**2)).clamp(min=1e-6)
    return (num / den).mean().item()


def localization_terms(recon, base, masks, y):
    has_mask = ~masks.flatten(1).isnan().any(1)
    dis_masked = has_mask & (y > 0.5)
    if not dis_masked.any():
        return 0., 0., 0., 0.
    diff = (recon[dis_masked] - base[dis_masked]).abs().mean(1, keepdim=True)
    mk = torch.nan_to_num(masks, nan=0.0)[dis_masked]
    return ((diff * mk).sum().item(), mk.sum().item(),
            (diff * (1 - mk)).sum().item(), (1 - mk).sum().item())


def fit_leakage_probe(train_feats, train_labels, eval_feats, eval_labels):
    if len(np.unique(train_labels)) < 2 or len(np.unique(eval_labels)) < 2:
        return None
    clf = LogisticRegression(max_iter=2000, class_weight='balanced')
    clf.fit(train_feats, train_labels)
    p = clf.predict_proba(eval_feats)[:, 1]
    return float(roc_auc_score(eval_labels, p))


def pca_separation(feats, labels):
    if len(np.unique(labels)) < 2 or len(feats) < 3:
        return None
    coords = PCA(n_components=2).fit_transform(feats)
    pooled_std = coords.std(0).mean() + 1e-8
    c0 = coords[labels == 0].mean(0)
    c1 = coords[labels == 1].mean(0)
    return float(np.linalg.norm(c1 - c0) / pooled_std)


@torch.no_grad()
def collect_latents(model, loader, device):
    model.eval()
    skins, pigs, codes, labels = [], [], [], []
    for x, y, *_ in loader:
        x = x.to(device)
        o = model(x)
        skins.append(o['skin_vec'].cpu().numpy())
        pigs.append(o['pig'].cpu().numpy())
        codes.append(o['disease_vec'].cpu().numpy())
        labels.append(y.numpy())
    return (np.concatenate(skins), np.concatenate(pigs),
            np.concatenate(codes), np.concatenate(labels))


@torch.no_grad()
def healthy_pig_prototypes(model, loader, device):
    """Inference-time P_{p,r}: average E_p over HEALTHY patches per set_id."""
    model.eval()
    sums, counts = {}, {}
    for x, y, _, _, set_ids, _, _ in loader:
        p = model.encode_pig(x.to(device)).cpu()
        for i in range(len(y)):
            if y[i] <= 0.5:
                k = int(set_ids[i])
                sums[k] = sums.get(k, 0) + p[i]
                counts[k] = counts.get(k, 0) + 1
    return {k: (sums[k] / counts[k]) for k in sums}


@torch.no_grad()
def plot_disease_embedding(model, loader, device, path, max_points=2000):
    model.eval()
    feats, labels, covs = [], [], []
    n = 0
    for x, y, cov, *_ in loader:
        o = model(x.to(device))
        feats.append(o['disease_vec'].cpu().numpy())
        labels.append(y.numpy())
        covs.append(cov.numpy())
        n += len(y)
        if n >= max_points:
            break
    feats = np.concatenate(feats)[:max_points]
    labels = np.concatenate(labels)[:max_points]
    covs = np.concatenate(covs)[:max_points]
    if feats.shape[1] > 2:
        feats = PCA(n_components=2).fit_transform(feats)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].scatter(feats[:, 0], feats[:, 1], c=labels, cmap='coolwarm', s=8)
    axes[0].set_title('colour = label (blue=healthy, red=diseased)')
    sc = axes[1].scatter(feats[:, 0], feats[:, 1], c=covs, cmap='viridis', s=8)
    axes[1].set_title('colour = coverage')
    plt.colorbar(sc, ax=axes[1])
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


@torch.no_grad()
def zd_intervention_probe(model, loader, device, n_batches=5):
    model.eval()
    real = zero = perm = mpx = 0.0
    nb = 0
    for x, y, cov, masks, *_ in loader:
        has_mask = ~masks.flatten(1).isnan().any(1)
        dis = (y > 0.5) & has_mask
        if not dis.any():
            continue
        x_d = x[dis].to(device)
        mk = torch.nan_to_num(masks[dis], nan=0.0).to(device)
        o = model(x_d)
        rec_zero = model.decode(o['skin'], o['pig'], torch.zeros_like(o['mu']))
        rec_perm = model.decode(o['skin'], o['pig'], torch.roll(o['mu'], 1, 0))
        real += ((o['recon'] - o['base']).abs() * mk).sum().item()
        zero += ((rec_zero - o['base']).abs() * mk).sum().item()
        perm += ((rec_perm - o['base']).abs() * mk).sum().item()
        mpx += mk.sum().item()
        nb += 1
        if nb >= n_batches:
            break
    if mpx == 0:
        return None
    return {'change_real': real / mpx, 'change_zd_zero': zero / mpx,
            'change_zd_shuffled': perm / mpx}


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, loader, device, args):
    model.eval()
    mse = mae = usage = 0.0
    lap_sum = grad_sum = 0.0
    loc_in_sum = loc_in_px = loc_out_sum = loc_out_px = 0.0
    base_mse_h = 0.0
    pig_cos_sum, n_pig = 0.0, 0
    dice_sum, n_dice = 0.0, 0
    tp = fp = fn = 0.0
    soft_in = soft_px = 0.0
    h_gate = h_px = 0.0
    clip_px = clip_n = 0.0
    n = n_dis = n_h = nb = 0
    labels, scores = [], []
    sums = defaultdict(float)
    # Transplantation on val: a ground-truth removal score during training
    # (base of a transplanted healthy patch vs that patch). Seeded, so every
    # epoch scores the same pairs.
    inj_sums, inj_nb = defaultdict(float), 0
    inj_gen = torch.Generator().manual_seed(0)
    for x, y, coverage, masks, set_ids, patient_ids, ita in loader:
        x, y = x.to(device), y.to(device)
        coverage, masks = coverage.to(device), masks.to(device)
        set_ids, patient_ids = set_ids.to(device), patient_ids.to(device)
        o = model(x)
        total, parts = loss_terms(o, x, y, coverage, masks, set_ids,
                                  patient_ids, args)
        sums['total'] += total.item()
        for k, v in parts.items():
            sums[k] += v.item()
        nb += 1
        if getattr(args, 'inject_ratio', 0) > 0:
            _, inj_parts = transplant_loss(
                model, o, x, y, masks, set_ids, 1.0,
                fn_weight=getattr(args, 'gate_fn_weight', 0.5), generator=inj_gen,
                swap='loss' if getattr(args, 'inj_swap', False) else 'metric')
            if float(inj_parts['inj_rate']) > 0:
                for k, v in inj_parts.items():
                    inj_sums[k] += float(v)
                inj_nb += 1

        mse += ((o['recon'] - x) ** 2).flatten(1).mean(1).sum().item()
        mae += (o['recon'] - x).abs().flatten(1).mean(1).sum().item()
        n += len(y)
        lap_sum += laplacian_energy_ratio(o['recon'], x)
        grad_sum += gradient_cosine_similarity(o['recon'], x)

        dis = y > 0.5
        healthy = ~dis
        if dis.any():
            usage += (o['recon'][dis] - o['base'][dis]).abs().flatten(1).mean(1).sum().item()
            n_dis += int(dis.sum())
        if healthy.any():
            base_mse_h += ((o['base'][healthy] - x[healthy]) ** 2
                           ).flatten(1).mean(1).sum().item()
            n_h += int(healthy.sum())

        i_s, i_p, o_s, o_p = localization_terms(o['recon'], o['base'], masks, y)
        loc_in_sum += i_s; loc_in_px += i_p; loc_out_sum += o_s; loc_out_px += o_p

        has_mask = ~masks.flatten(1).isnan().any(1)
        dm = dis & has_mask
        if dm.any():
            pred = (o['gate'][dm] > 0.5).float()
            mk = torch.nan_to_num(masks[dm], nan=0.0)
            inter = (pred * mk).sum((1, 2, 3))
            dice = (2 * inter + 1) / (pred.sum((1, 2, 3)) + mk.sum((1, 2, 3)) + 1)
            dice_sum += dice.sum().item(); n_dice += int(dm.sum())
            tp += inter.sum().item()
            fp += (pred * (1 - mk)).sum().item()
            fn += ((1 - pred) * mk).sum().item()
            soft_in += (o['gate'][dm] * mk).sum().item(); soft_px += mk.sum().item()
        if healthy.any():
            h_gate += o['gate'][healthy].sum().item(); h_px += o['gate'][healthy].numel()
        if dis.any():
            raw = o['base'][dis] + o['resid'][dis]
            clip_px += ((raw < 0) | (raw > 1)).any(1).float().sum().item()
            clip_n += raw[:, 0].numel()

        if nb <= 4 and len(y) >= 2:
            swap = model.decode(o['skin'], torch.roll(o['pig'], 1, 0), o['mu'])
            d_pred = (swap - o['recon']).mean((2, 3))
            d_ref = (torch.roll(x, 1, 0) - x).mean((2, 3))
            ok = d_ref.norm(dim=1) > 1e-3
            if ok.any():
                cos = F.cosine_similarity(d_pred[ok], d_ref[ok], dim=1)
                pig_cos_sum += cos.sum().item(); n_pig += int(ok.sum())

        labels.extend(y.cpu().tolist())
        scores.extend(o['logit'].sigmoid().cpu().tolist())

    yy, pp = np.array(labels), np.array(scores)
    finite = np.isfinite(pp)
    if not finite.all():
        print(f'[warn] evaluate: {(~finite).sum()}/{len(pp)} non-finite disease '
              f'scores; AUROC on finite subset')
        yy, pp = yy[finite], pp[finite]
    loc_ratio = None
    if loc_in_px > 0 and loc_out_px > 0:
        loc_ratio = (loc_in_sum / loc_in_px) / max(loc_out_sum / loc_out_px, 1e-6)

    result = {
        'n': n,
        'mae': mae / n,
        'psnr': -10 * math.log10(max(mse / n, 1e-10)),
        'base_psnr_healthy': (-10 * math.log10(max(base_mse_h / n_h, 1e-10))
                              if n_h else None),
        'disease_usage': usage / max(n_dis, 1),
        'localization_ratio': loc_ratio,
        'gate_dice': dice_sum / n_dice if n_dice else None,
        'gate_precision': tp / (tp + fp) if (tp + fp) > 0 else None,
        'gate_recall': tp / (tp + fn) if (tp + fn) > 0 else None,
        'gate_soft_in_mask': soft_in / soft_px if soft_px else None,
        'gate_mean_healthy': h_gate / h_px if h_px else None,
        'clip_frac_diseased': clip_px / clip_n if clip_n else None,
        'pig_transfer': pig_cos_sum / n_pig if n_pig else None,
        'lap_ratio': lap_sum / nb,
        'grad_sim': grad_sum / nb,
        'disease_auroc': float(roc_auc_score(yy, pp)) if len(np.unique(yy)) == 2 else None,
        'disease_auprc': float(average_precision_score(yy, pp)) if len(np.unique(yy)) == 2 else None,
    }
    val_losses = {k: v / nb for k, v in sums.items()}
    val_losses.update({k: v / inj_nb for k, v in inj_sums.items()})
    return result, val_losses


@torch.no_grad()
def evaluate_unlabeled(model, loader, device, max_batches=None):
    model.eval()
    mse = mae = change = lap = grad = 0.0
    n = nb = 0
    for x, *_ in loader:
        x = x.to(device)
        o = model(x)
        mse += ((o['recon'] - x) ** 2).flatten(1).mean(1).sum().item()
        mae += (o['recon'] - x).abs().flatten(1).mean(1).sum().item()
        change += o['change'].mean().item()
        lap += laplacian_energy_ratio(o['recon'], x)
        grad += gradient_cosine_similarity(o['recon'], x)
        n += len(x)
        nb += 1
        if max_batches and nb >= max_batches:
            break
    if not n:
        return dict(u_n=0, u_mae=None, u_psnr=None, u_lap_ratio=None,
                    u_grad_sim=None, u_change_mean=None)
    return dict(u_n=n, u_mae=mae / n,
                u_psnr=-10 * math.log10(max(mse / n, 1e-10)),
                u_lap_ratio=lap / nb, u_grad_sim=grad / nb,
                u_change_mean=change / nb)


# --------------------------------------------------------------------------- #
# Visualizations
# --------------------------------------------------------------------------- #
@torch.no_grad()
def save_visual(model, loader, device, path):
    model.eval()
    x, y, *_ = next(iter(loader))
    x = x[:8].to(device)
    o = model(x)
    rows = [x, o['recon'], o['base'], o['change'].repeat(1, 3, 1, 1)]
    save_image(torch.cat(rows, 0), path, nrow=len(x))


@torch.no_grad()
def save_swap_visual(model, loader, device, path):
    model.eval()
    x, y, *_ = next(iter(loader))
    dis = (y > 0.5)
    if dis.sum() < 2:
        return
    x = x[dis][:6].to(device)
    o = model(x)
    swapped = model.decode(o['skin'], o['pig'], torch.roll(o['mu'], 1, 0))
    save_image(torch.cat([x, o['recon'], swapped, o['base']], 0), path, nrow=len(x))


@torch.no_grad()
def save_pigswap_visual(model, loader, device, path):
    model.eval()
    x, y, *_ = next(iter(loader))
    x = x[:6].to(device)
    if len(x) < 2:
        return
    o = model(x)
    donor = torch.roll(x, 1, 0)
    swapped = model.decode(o['skin'], torch.roll(o['pig'], 1, 0), o['mu'])
    save_image(torch.cat([x, o['recon'], donor, swapped], 0), path, nrow=len(x))


# --------------------------------------------------------------------------- #
# Checkpoint compatibility safeguard
# --------------------------------------------------------------------------- #
def load_checkpoint_compatible(model, path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt['model'] if 'model' in ckpt else ckpt
    own = model.state_dict()
    matched, skipped = {}, []
    for k, v in state.items():
        if k in own and own[k].shape == v.shape:
            matched[k] = v
        else:
            skipped.append((k, tuple(v.shape), tuple(own[k].shape) if k in own else None))
    model.load_state_dict(matched, strict=False)
    print(f'[checkpoint] matched {len(matched)}/{len(state)} tensors from {path}')
    for k, vshape, oshape in skipped[:20]:
        print(f'  skipped {k}: checkpoint {vshape} vs model {oshape}')
    if len(skipped) > 20:
        print(f'  ... and {len(skipped) - 20} more skipped')
    return ckpt