import csv
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF
from torchvision.utils import save_image
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# Labeled dataset (unchanged)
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
        coverage = float(r.get('erythema_fraction') or r['label'])
        mask = torch.full((1, self.size, self.size), float('nan'))
        if r.get('mask'):
            with Image.open(self.root / r['mask']) as mk:
                mk = TF.resize(mk.convert('L'), [self.size, self.size],
                               interpolation=TF.InterpolationMode.NEAREST)
                mask = (TF.to_tensor(mk) > 0.5).float()
        return x, float(r['label']), coverage, mask

    def __getitem__(self, i):
        if self.split != 'train':
            key, row = self.items[i]
            x, y, cov, m = self._read(row)
            return (x, torch.tensor(y), torch.tensor(cov), m,
                    self.set_ids[key], self.patient_ids[row['patient_id']])
        key, selected = self.train_groups[i]
        samples = [self._read(row) for row in selected]
        return (
            torch.stack([s[0] for s in samples]),
            torch.tensor([s[1] for s in samples]),
            torch.tensor([s[2] for s in samples]),
            torch.stack([s[3] for s in samples]),
            self.set_ids[key],
            self.patient_ids[selected[0]['patient_id']],
        )


def collate_groups(batch):
    xs, ys, covs, ms, set_ids, patient_ids = zip(*batch)
    return (
        torch.cat(xs), torch.cat(ys), torch.cat(covs), torch.cat(ms),
        torch.cat([torch.full((len(xs[i]),), set_ids[i], dtype=torch.long)
                   for i in range(len(batch))]),
        torch.cat([torch.full((len(xs[i]),), patient_ids[i], dtype=torch.long)
                   for i in range(len(batch))]),
    )


def make_flat_eval_dataset(data_root, split, set_size, size, seed):
    ds = Sets(data_root, split, set_size, size, seed)
    ds.split = 'val'
    ds.items = [(k, r) for k in ds.keys for r in ds.groups[k]]
    return ds


# --------------------------------------------------------------------------- #
# NEW: unlabeled dataset + cross-dataset leakage utilities
# --------------------------------------------------------------------------- #
class UnlabeledPatches(Dataset):
    """Flat unlabeled patches. label / mask / coverage are UNKNOWN and
    returned as NaN -- NEVER as 0/healthy -- so any label-dependent loss
    applied by mistake fails loudly instead of silently treating unlabeled
    data as healthy. Tuple layout matches the flat labeled path so loaders
    are interchangeable.

    exclude_patients / exclude_photos implement cross-dataset patient- and
    source-photo-level separation (rows are dropped and counted)."""
    def __init__(self, root, split, size, min_skin=0.8,
                 exclude_patients=frozenset(), exclude_photos=frozenset()):
        self.root = Path(root)
        self.size = size
        rows, dropped = [], 0
        with (self.root / 'XXXX-34').open(newline='') as f:
            for r in csv.DictReader(f):
                if r['split'] != split:
                    continue
                if (r['patient_id'] in exclude_patients
                        or (r.get('source_photo') or '') in exclude_photos):
                    dropped += 1
                    continue
                if float(r.get('skin_fraction') or 1.0) < min_skin:
                    continue
                rows.append(r)
        if not rows:
            raise ValueError(f'No unlabeled {split} rows after filtering')
        self.items = rows
        self.dropped_for_leakage = dropped
        self.patient_ids = {p: i for i, p in enumerate(
            sorted({r['patient_id'] for r in rows}))}
        self.set_ids = {s: i for i, s in enumerate(
            sorted({r['set_id'] for r in rows}))}
        print(f'[unlabeled {split}] kept {len(rows)} patches '
              f'({len(self.patient_ids)} patients); '
              f'dropped {dropped} for cross-dataset leakage')

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r = self.items[i]
        with Image.open(self.root / r['image']) as im:
            x = TF.to_tensor(TF.resize(im.convert('RGB'), [self.size, self.size]))
        nan = float('nan')
        mask = torch.full((1, self.size, self.size), nan)
        return (x, torch.tensor(nan), torch.tensor(nan), mask,
                self.set_ids[r['set_id']], self.patient_ids[r['patient_id']])


def split_index(root):
    """Per-split {patients, source photos} of a XXXX-34 -- used to
    enforce patient/photo disjointness ACROSS datasets."""
    idx = defaultdict(lambda: {'patients': set(), 'photos': set()})
    with (Path(root) / 'XXXX-34').open(newline='') as f:
        for r in csv.DictReader(f):
            idx[r['split']]['patients'].add(r['patient_id'])
            if r.get('source_photo'):
                idx[r['split']]['photos'].add(r['source_photo'])
    return idx


# --------------------------------------------------------------------------- #
# ITA weak pigmentation supervision (unchanged)
# --------------------------------------------------------------------------- #
_SRGB2XYZ = torch.tensor([[0.4124, 0.3576, 0.1805],
                          [0.2126, 0.7152, 0.0722],
                          [0.0193, 0.1192, 0.9505]])


def _lab_Lb(x):
    xl = torch.where(x <= 0.04045, x / 12.92,
                     ((x + 0.055) / 1.055).clamp(min=1e-6) ** 2.4)
    M = _SRGB2XYZ.to(x.device, x.dtype)
    xyz = torch.einsum('ij,bjhw->bihw', M, xl)
    white = torch.tensor([0.9505, 1.0, 1.089], device=x.device, dtype=x.dtype)
    xyz = xyz / white[None, :, None, None]
    f = torch.where(xyz > 0.008856, xyz.clamp(min=1e-6) ** (1 / 3),
                    7.787 * xyz + 16 / 116)
    L = 116 * f[:, 1] - 16
    b = 200 * (f[:, 1] - f[:, 2])
    return L, b


def ita_targets(x, masks, y):
    """ITA from presumed-healthy pixels ONLY (healthy patches; outside-mask
    pixels of masked diseased patches). NOT applicable to unlabeled data:
    unknown status means lesional chroma could be treated as tone GT."""
    has_mask = ~masks.flatten(1).isnan().any(1)
    mk = torch.nan_to_num(masks, nan=0.0)[:, 0]
    w = torch.ones_like(mk)
    dis = y > 0.5
    w[dis & has_mask] = 1 - mk[dis & has_mask]
    valid = ((~dis) | has_mask) & (w.flatten(1).sum(1) > 64)
    L, b = _lab_Lb(x)
    ws = w.flatten(1).sum(1).clamp(min=1)
    Lm = (L * w).flatten(1).sum(1) / ws
    bm = (b * w).flatten(1).sum(1) / ws
    ita = torch.atan2(Lm - 50, bm) * 180 / math.pi
    return ita / 90.0, valid


def photometric_jitter(x):
    B = x.shape[0]
    gamma = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.75, 1.3)
    gain = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.9, 1.1)
    return (x.clamp(1e-4, 1).pow(gamma) * gain).clamp(0, 1)


# --------------------------------------------------------------------------- #
# Contrastive losses (unchanged)
# --------------------------------------------------------------------------- #
def skin_contrastive(emb, set_ids, patient_ids, temp=0.2):
    emb = F.normalize(emb, dim=1)
    sim = emb @ emb.T / temp
    eye = torch.eye(len(emb), dtype=torch.bool, device=emb.device)
    positives = (set_ids[:, None] == set_ids[None, :]) & ~eye
    negatives = patient_ids[:, None] != patient_ids[None, :]
    allowed = positives | negatives
    valid = positives.any(1) & negatives.any(1)
    if not valid.any():
        return emb.sum() * 0
    sim = sim.masked_fill(~allowed, -1e4)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -(logp * positives).sum(1)[valid].div(positives.sum(1)[valid]).mean()


def pig_contrastive(pig, y, set_ids, patient_ids, positives='healthy', temp=0.2):
    emb = F.normalize(pig, dim=1)
    sim = emb @ emb.T / temp
    eye = torch.eye(len(emb), dtype=torch.bool, device=emb.device)
    pos = (set_ids[:, None] == set_ids[None, :]) & ~eye
    if positives == 'healthy':
        pos = pos & (y[None, :] <= 0.5)
    neg = patient_ids[:, None] != patient_ids[None, :]
    allowed = pos | neg
    valid = pos.any(1) & neg.any(1)
    if not valid.any():
        return pig.sum() * 0
    sim = sim.masked_fill(~allowed, -1e4)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -(logp * pos).sum(1)[valid].div(pos.sum(1)[valid]).mean()


def disease_contrastive(mu, y, coverage, temp=0.2, coverage_tol=0.20):
    z = F.normalize(mu, dim=1)
    sim = z @ z.T / temp
    pos_label = y > 0.5
    similar = (coverage[:, None] - coverage[None, :]).abs() <= coverage_tol
    eye = torch.eye(len(y), device=y.device, dtype=torch.bool)
    positives = pos_label[:, None] & pos_label[None, :] & similar & ~eye
    negatives = pos_label[:, None] & (~pos_label[None, :])
    allowed = positives | negatives
    valid = positives.any(1) & negatives.any(1)
    if not valid.any():
        return mu.sum() * 0
    sim = sim.masked_fill(~allowed, -1e4)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -((logp * positives).sum(1)[valid] / positives.sum(1)[valid]).mean()


def orthogonality_loss(orth_d, orth_s, set_ids):
    d = F.normalize(orth_d, dim=1)
    s = F.normalize(orth_s, dim=1)
    total = d.new_zeros(())
    n = 0
    for g in torch.unique(set_ids):
        idx = set_ids == g
        dg, sg = d[idx], s[idx]
        total = total + (dg @ sg.T).pow(2).sum()
        total = total + (dg.sum(0) @ sg.sum(0)).pow(2)
        n += 1
    return total / max(n, 1)


# --------------------------------------------------------------------------- #
# Baseline / gate / tone losses (unchanged, labeled-only)
# --------------------------------------------------------------------------- #
def gate_loss(gate_logits, masks, y, sparse_w=0.05):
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
        inside = F.binary_cross_entropy_with_logits(lg, torch.ones_like(lg),
                                                    reduction='none')
        terms.append((inside * m).sum() / m.sum().clamp(min=1))
        terms.append(sparse_w * (torch.sigmoid(lg) * (1 - m)).mean())
    dn = dis & ~has_mask
    if dn.any():
        terms.append(sparse_w * torch.sigmoid(gate_logits[dn]).mean())
    return sum(terms) if terms else gate_logits.sum() * 0


def base_recon_loss(base, x, masks, y):
    has_mask = ~masks.flatten(1).isnan().any(1)
    mk = torch.nan_to_num(masks, nan=0.0)
    healthy = y <= 0.5
    terms = []
    if healthy.any():
        terms.append(F.l1_loss(base[healthy], x[healthy]))
    dm = (~healthy) & has_mask
    if dm.any():
        keep = 1 - mk[dm]
        denom = (keep.sum() * x.shape[1]).clamp(min=1)
        terms.append(((base[dm] - x[dm]).abs() * keep).sum() / denom)
    return sum(terms) / len(terms) if terms else base.sum() * 0


def tone_prior(base, x, masks, y):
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


def loss_terms(o, x, y, coverage, masks, set_ids, patient_ids, args):
    """LABELED loss. Reconstruction now follows try7: 0.5*(L1 + LPIPS) on the
    full composite recon -- i.e. LPIPS gets 50% of the w_rec weight. All other
    terms (base anchor, gate, contrastives) are unchanged from v4 and stay
    pure L1 / label-driven."""
    l1 = F.l1_loss(o['recon'], x)
    lp = lpips_dist(o['recon'], x).mean()
    rec = 0.5 * (l1 + lp)
    cls = F.binary_cross_entropy_with_logits(o['logit'], y)
    dcon = disease_contrastive(o['disease_vec'], y, coverage)
    disease = cls + args.w_dcon * dcon
    scon = skin_contrastive(o['skin_vec_c'], set_ids, patient_ids)
    pigc = pig_contrastive(o['pig'], y, set_ids, patient_ids,
                           positives=args.pig_positives)

    kl_el = -0.5 * (1 + o['logvar'] - o['mu'].square() - o['logvar'].exp())
    kl = kl_el.sum(1).mean() if o['mu'].dim() == 2 else kl_el.sum(1).mean((1, 2)).mean()

    base_l = base_recon_loss(o['base'], x, masks, y)
    gate_l = gate_loss(o['seg'], masks, y, sparse_w=args.w_sparse)
    tone_l = tone_prior(o['base'], x, masks, y)

    ita_t, ita_valid = ita_targets(x, masks, y)
    ita_l = (F.smooth_l1_loss(o['ita_pred'][ita_valid], ita_t[ita_valid])
             if ita_valid.any() else o['ita_pred'].sum() * 0)

    terms = {'rec': rec, 'rec_l1': l1, 'rec_lpips': lp,
             'disease': disease, 'skin_con': scon, 'pig_con': pigc,
             'kl': kl, 'base': base_l, 'gate': gate_l, 'tone': tone_l, 'ita': ita_l}
    total = (args.w_rec * rec + disease + args.w_con * scon
             + args.w_pig * pigc + args.w_kl * kl + args.w_base * base_l
             + args.w_gate * gate_l + args.w_tone * tone_l + args.w_ita * ita_l)

    if args.w_orth > 0:
        orth = orthogonality_loss(o['orth_d'], o['orth_s'], set_ids)
        terms['orth'] = orth
        total = total + args.w_orth * orth
    return total, terms


# NEW ----------------------------------------------------------------------- #
def unlabeled_loss_terms(o, x, args):
    """UNLABELED loss: only label-free terms (M2-style loss routing).
    - reconstruction L1 on the full composite recon = B + gate*delta:
      gradients reach texture/pigment encoders and the decoder, while the
      residual branch remains available to absorb pathology (H1);
    - weak gate sparsity (w_sparse_unlab): counters gate inflation (H2).
      NOT applied strongly -- too high forces pathology into B.
    Deliberately EXCLUDED (unknown status, never assume healthy): cls, dcon,
    pig_con, ita, tone, base, gate supervision, lesion dropout.
    Reconstruction follows try7: 0.5*(L1 + LPIPS) on the full recon."""
    l1 = F.l1_loss(o['recon'], x)
    lp = lpips_dist(o['recon'], x).mean()
    rec = 0.5 * (l1 + lp)
    gate_mean = torch.sigmoid(o['seg']).mean()
    total = args.w_rec * rec + args.w_sparse_unlab * gate_mean
    return total, {'u_rec': rec, 'u_rec_l1': l1, 'u_rec_lpips': lp,
                   'u_gate_mean': gate_mean}


# --------------------------------------------------------------------------- #
# Diagnostics (unchanged)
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
        o = model(x, stochastic=False)
        skins.append(o['skin_vec'].cpu().numpy())
        pigs.append(o['pig'].cpu().numpy())
        codes.append(o['disease_vec'].cpu().numpy())
        labels.append(y.numpy())
    return (np.concatenate(skins), np.concatenate(pigs),
            np.concatenate(codes), np.concatenate(labels))


@torch.no_grad()
def healthy_pig_prototypes(model, loader, device):
    model.eval()
    sums, counts = {}, {}
    for x, y, _, _, set_ids, _ in loader:
        p = model.encode_pig(x.to(device)).cpu()
        for i in range(len(y)):
            if y[i] <= 0.5:
                k = int(set_ids[i])
                sums[k] = sums.get(k, 0) + p[i]
                counts[k] = counts.get(k, 0) + 1
    return {k: (sums[k] / counts[k]) for k in sums}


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
    dice_sum, n_dice = 0.0, 0
    pig_cos_sum, n_pig = 0.0, 0
    n = n_dis = n_h = nb = 0
    labels, scores = [], []
    sums = defaultdict(float)
    for x, y, coverage, masks, set_ids, patient_ids in loader:
        x, y = x.to(device), y.to(device)
        coverage, masks = coverage.to(device), masks.to(device)
        set_ids, patient_ids = set_ids.to(device), patient_ids.to(device)
        o = model(x, stochastic=False, skin_contrast_norm=args.skin_contrast_norm)
        total, parts = loss_terms(o, x, y, coverage, masks, set_ids, patient_ids, args)
        sums['total'] += total.item()
        for k, v in parts.items():
            sums[k] += v.item()
        nb += 1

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
            pred = (torch.sigmoid(o['seg'][dm]) > 0.5).float()
            mk = torch.nan_to_num(masks, nan=0.0)[dm]
            inter = (pred * mk).sum((1, 2, 3))
            dice = (2 * inter + 1) / (pred.sum((1, 2, 3)) + mk.sum((1, 2, 3)) + 1)
            dice_sum += dice.sum().item(); n_dice += int(dm.sum())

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
        'pig_transfer': pig_cos_sum / n_pig if n_pig else None,
        'lap_ratio': lap_sum / nb,
        'grad_sim': grad_sum / nb,
        'disease_auroc': float(roc_auc_score(yy, pp)) if len(np.unique(yy)) == 2 else None,
        'disease_auprc': float(average_precision_score(yy, pp)) if len(np.unique(yy)) == 2 else None,
    }
    return result, {k: v / nb for k, v in sums.items()}


# NEW ----------------------------------------------------------------------- #
@torch.no_grad()
def evaluate_unlabeled(model, loader, device, max_batches=None):
    """Reconstruction-only metrics on unlabeled data, plus mean gate
    activation -- the canary for gate inflation (H2): if u_gate_mean climbs
    while labeled gate_dice is stable, the residual is becoming a generic
    corrector rather than a disease channel."""
    model.eval()
    mse = mae = 0.0
    lap = grad = gate = 0.0
    n = nb = 0
    for x, *_ in loader:
        x = x.to(device)
        o = model(x, stochastic=False)
        mse += ((o['recon'] - x) ** 2).flatten(1).mean(1).sum().item()
        mae += (o['recon'] - x).abs().flatten(1).mean(1).sum().item()
        n += len(x)
        lap += laplacian_energy_ratio(o['recon'], x)
        grad += gradient_cosine_similarity(o['recon'], x)
        gate += o['gate'].mean().item()
        nb += 1
        if max_batches and nb >= max_batches:
            break
    return {'u_n': n, 'u_mae': mae / n,
            'u_psnr': -10 * math.log10(max(mse / n, 1e-10)),
            'u_lap_ratio': lap / nb, 'u_grad_sim': grad / nb,
            'u_gate_mean': gate / nb}


# --------------------------------------------------------------------------- #
# Visualizations (unchanged)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def save_visual(model, loader, device, path):
    model.eval()
    x, y, *_ = next(iter(loader))
    x = x[:8].to(device)
    o = model(x, stochastic=False)
    rows = [x, o['recon'], o['base'], o['gate'].repeat(1, 3, 1, 1)]
    save_image(torch.cat(rows, 0), path, nrow=len(x))


@torch.no_grad()
def save_swap_visual(model, loader, device, path):
    model.eval()
    x, y, *_ = next(iter(loader))
    dis = (y > 0.5)
    if dis.sum() < 2:
        return
    x = x[dis][:6].to(device)
    o = model(x, stochastic=False)
    swapped = model.decode(o['skin'], o['pig'], torch.roll(o['mu'], 1, 0))
    save_image(torch.cat([x, o['recon'], swapped, o['base']], 0), path, nrow=len(x))


@torch.no_grad()
def save_pigswap_visual(model, loader, device, path):
    model.eval()
    x, y, *_ = next(iter(loader))
    x = x[:6].to(device)
    if len(x) < 2:
        return
    o = model(x, stochastic=False)
    donor = torch.roll(x, 1, 0)
    swapped = model.decode(o['skin'], torch.roll(o['pig'], 1, 0), o['mu'])
    save_image(torch.cat([x, o['recon'], donor, swapped], 0), path, nrow=len(x))


# --------------------------------------------------------------------------- #
# Checkpoint compatibility safeguard (unchanged)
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