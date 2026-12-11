import math
import torch
from torch import nn
from torch.nn import functional as F


# --------------------------------------------------------------------------- #
# Small building blocks (unchanged from v3)
# --------------------------------------------------------------------------- #
def gn_groups(c, max_groups=8):
    for g in range(min(max_groups, c), 0, -1):
        if c % g == 0:
            return g
    return 1


class Block(nn.Module):
    def __init__(self, ci, co, pad='zeros'):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, 1, 1, padding_mode=pad),
            nn.GroupNorm(gn_groups(co), co), nn.SiLU())

    def forward(self, x):
        return self.net(x)


class DownBlock(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, 2, 1), nn.GroupNorm(gn_groups(co), co), nn.SiLU())

    def forward(self, x):
        return self.net(x)


class UpBlock(nn.Module):
    """x2 upsampling.
    'deconv': 4x4 transposed conv, stride 2 (all checkpoints before --upsample).
        Each output pixel's parity picks a different 2x2 subset of the kernel, so
        even and odd pixels are made by different filters: a 2-px pattern per
        layer, a 4-px grid after two, and uneven overlap at the border.
    'resize': bilinear x2, then a 3x3 conv with replicate padding. One filter for
        every output pixel, so no phase pattern and no zero-padded border."""
    def __init__(self, ci, co, mode='deconv'):
        super().__init__()
        if mode == 'deconv':
            up = nn.ConvTranspose2d(ci, co, 4, 2, 1)
        elif mode == 'resize':
            up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(ci, co, 3, 1, 1, padding_mode='replicate'))
        else:
            raise ValueError(f'upsample mode {mode!r}')
        self.net = nn.Sequential(up, nn.GroupNorm(gn_groups(co), co), nn.SiLU())

    def forward(self, x):
        return self.net(x)


def _down_stack(n_down, c_in, c_out, c_start=32, c_max=96):
    layers, ci = [], c_in
    co = c_start
    for _ in range(n_down):
        layers.append(DownBlock(ci, co))
        ci, co = co, min(co * 2, c_max)
    layers.append(nn.Conv2d(ci, c_out, 1))
    return nn.Sequential(*layers)


def _up_stack(n_up, channels, mode='deconv'):
    if n_up == 0:
        return nn.Identity()
    return nn.Sequential(*[UpBlock(channels[i], channels[i + 1], mode)
                           for i in range(n_up)])


def _taper(n, c_start, c_min=32):
    if n == 0:
        return [c_start]
    pts = []
    for i in range(n + 1):
        t = i / n
        c = c_start * (1 - t) + c_min * t
        pts.append(max(8, int(round(c / 8)) * 8))
    return pts


def _log2_ratio(big, small, name):
    assert big >= small and big % small == 0, f'{name}: {big} must be a multiple of {small}'
    ratio = big // small
    n = int(round(math.log2(ratio)))
    assert 2 ** n == ratio, f'{name}: ratio {ratio} must be a power of two'
    return n


# --------------------------------------------------------------------------- #
# Randomized mostly-monotonic decolourization (RMMD)
# --------------------------------------------------------------------------- #
class Decolour(nn.Module):
    """Randomized decolourization for the texture-encoder input.

    mode='rand' (custom, kept for continuity): g = clip(a*(sum_c w_c X_c)^gamma + b),
        w ~ Dirichlet(1). NOTE: this is NOT the equation of Yang et al.
        (MICCAI 2026, arXiv:2602.19055); the bias term also breaks their
        fixed endpoints g(0)=0, g(1)=1.
    mode='rmmd' (paper-faithful, Yang et al. Eq. 1-2):
        g(c) = sum_{i<=j} a_ij c_i c_j + b_ij (1 - (1-c_i)(1-c_j)),
        sum(a)+sum(b) = 1, a_ij, b_ij >= -eps. Fixed endpoints, mostly
        monotone, per-pixel (all spatial structure preserved).
    Deterministic at eval: 'rand' -> channel mean; 'rmmd' -> expected
    coefficients (all 1/12).
    """
    _PAIRS = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]

    def __init__(self, mode='rand', eps=0.02):
        super().__init__()
        assert mode in ('rand', 'rmmd', 'gray', 'none')
        self.mode = mode
        self.eps = eps
        self.out_channels = 3 if mode == 'none' else 1

    def _rmmd(self, x, randomize):
        B = x.shape[0]
        i = [p[0] for p in self._PAIRS]
        j = [p[1] for p in self._PAIRS]
        ci, cj = x[:, i], x[:, j]                                 # B,6,H,W
        terms = torch.cat([ci * cj, 1 - (1 - ci) * (1 - cj)], 1)  # B,12,H,W
        if randomize:
            d = -torch.rand(B, 12, 1, 1, device=x.device).log()   # Dirichlet(1)
            d = d / d.sum(1, keepdim=True)
            w = (1 + 12 * self.eps) * d - self.eps                # sum=1, min>=-eps
        else:
            w = torch.full((1, 12, 1, 1), 1 / 12, device=x.device)
        return (terms * w).sum(1, keepdim=True).clamp(0, 1)

    def forward(self, x, randomize):
        if self.mode == 'none':
            return x
        if self.mode == 'rmmd':
            return self._rmmd(x, randomize)
        if self.mode == 'gray' or not randomize:
            return x.mean(1, keepdim=True)
        B = x.shape[0]
        w = -torch.rand(B, 3, 1, 1, device=x.device).log()      # Dirichlet(1)
        w = w / w.sum(1, keepdim=True)
        g = (x * w).sum(1, keepdim=True)
        gamma = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.6, 1.6)
        gain = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.85, 1.15)
        bias = torch.empty(B, 1, 1, 1, device=x.device).uniform_(-0.05, 0.05)
        return (g.clamp(1e-4, 1).pow(gamma) * gain + bias).clamp(0, 1)


# --------------------------------------------------------------------------- #
# Lesion-local recolouring (second view for texture consistency only)
# --------------------------------------------------------------------------- #
def lesion_recolour(x, masks, lam=None, lam_range=(-0.5, 1.0), blur=9, min_px=16):
    """Rescale the lesion's OWN colour offset, inside the mask only."""
    if masks is None:
        return x
    valid = ~masks.flatten(1).isnan().any(1)
    mk = torch.nan_to_num(masks, nan=0.0)
    n_in = mk.sum((2, 3), keepdim=True)
    n_out = (1 - mk).sum((2, 3), keepdim=True)
    use = valid & (n_in.flatten() > min_px) & (n_out.flatten() > min_px)
    if not use.any():
        return x
    lx = x.clamp(1e-3, 1).log()
    m_in = (lx * mk).sum((2, 3), keepdim=True) / n_in.clamp(min=1)
    m_out = (lx * (1 - mk)).sum((2, 3), keepdim=True) / n_out.clamp(min=1)
    v = m_in - m_out                                                  # B,3,1,1
    proj = ((lx - m_out) * v).sum(1, keepdim=True) / (v.pow(2).sum(1, keepdim=True) + 1e-6)
    s = F.avg_pool2d(proj.clamp(0, 1), blur, stride=1, padding=blur // 2,
                     count_include_pad=False) * mk
    if lam is None:
        lam = torch.empty(x.shape[0], 1, 1, 1, device=x.device).uniform_(*lam_range)
    x_new = (lx - lam * s * v).exp().clamp(0, 1)
    keep = (use[:, None, None, None] & (mk > 0))
    return torch.where(keep, x_new, x)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class Model(nn.Module):
    """
    Pigmentation-texture-disease model (try10). Factorization:
        T  = E_t(g_alpha(X))         spatial texture map (chroma destroyed at input)
        P  = E_p(X)                  compact pigmentation vector
        Z_d = mu                     deterministic disease code (spatial map by default)
    Decoder:
      B      = D(T, FiLM_P)                      pseudo-healthy baseline
      X_hat  = B + r,  r = sigmoid(G) * Delta    gated disease residual
    'base' output is B -- a *structural* pseudo-healthy image.

    Lesion texture dropout (train only): with prob p, T-cells under the
    (dilated) erythema mask are replaced by the patch's own outside-lesion
    mean texture + noise, forcing lesion appearance to route through Z_d and
    teaching B to inpaint healthy skin under lesions.

    """
    def __init__(self, size=256, skin_dim=16, skin_hw=16,
                 disease_mode='map', disease_dim=8, disease_hw=32,
                 cond='film', skin_upsample_hw=None,
                 decoder_width=64, pig_dim=8, decolour='rand',
                 lesion_dropout_p=0.5, residual='clamp', tcons_view='global', detach_mu=True,
                 upsample='deconv', gate_recon_grad=1.0, dis_up='bilinear'):
        super().__init__()
        assert residual in ('clamp', 'bounded')
        assert tcons_view in ('global', 'lesion')
        assert upsample in ('deconv', 'resize')
        assert dis_up in ('bilinear', 'learned')
        assert dis_up == 'bilinear' or disease_mode == 'map', '--dis_up learned needs a map'
        self.residual = residual
        self.tcons_view = tcons_view
        skin_upsample_hw = skin_upsample_hw or skin_hw
        assert disease_mode in ('vector', 'map')
        assert cond in ('film', 'concat')
        assert 0 < skin_hw <= size
        assert skin_hw <= skin_upsample_hw <= size

        self.size = size
        self.skin_dim = skin_dim
        self.skin_hw = skin_hw
        self.skin_upsample_hw = skin_upsample_hw
        self.disease_mode = disease_mode
        self.disease_dim = disease_dim
        self.disease_hw = disease_hw
        self.cond = cond
        self.pig_dim = pig_dim
        self.lesion_dropout_p = lesion_dropout_p
        self.detach_mu = detach_mu
        self.upsample = upsample
        # Scale of the gradient that recon = B + G*delta sends into the gate G. 1: the
        # reconstruction losses also open the gate (every run before this flag). 0: the
        # gate is trained only by the gate / mask losses (gate_loss, transplant Dice),
        # as unified_recon_loss's docstring intends; recon then trains delta and B only.
        # Values and evaluation are identical; only training gradients change.
        assert 0.0 <= gate_recon_grad <= 1.0
        self.gate_recon_grad = gate_recon_grad
        # 'resize': also replicate padding on every full-resolution decoder conv,
        # so the image border is not built from zero padding. 'deconv' keeps the
        # original layers exactly (old checkpoints load unchanged).
        dpad = 'replicate' if upsample == 'resize' else 'zeros'

        # ----- texture encoder: sees ONLY the decolourized image -----------
        self.decolour = Decolour(decolour)
        n_down_skin = _log2_ratio(size, skin_hw, 'size/skin_hw')
        self.tex_enc = _down_stack(n_down_skin, c_in=self.decolour.out_channels,
                                   c_out=skin_dim)

        # ----- pigmentation encoder: full RGB -> compact vector ------------
        self.pig_enc = _down_stack(4, c_in=3, c_out=64)
        self.pig_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.pig_head = nn.Linear(64, pig_dim)

        # ----- disease encoder -----------------------------------------------
        if disease_mode == 'map':
            try:
                n_down_dis = _log2_ratio(size, disease_hw, 'size/disease_hw')
                n_down_dis = max(2, min(n_down_dis, 5))
                self._disease_needs_resize = (2 ** n_down_dis != size // disease_hw)
            except AssertionError:
                n_down_dis = 4
                self._disease_needs_resize = True
        else:
            n_down_dis = 4
            self._disease_needs_resize = False
        dis_c_out = max(64, disease_dim * 4)
        self.dis_trunk = _down_stack(n_down_dis, c_in=3, c_out=dis_c_out)
        if disease_mode == 'vector':
            self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.mu = nn.Linear(dis_c_out, disease_dim)
        else:
            self.mu = nn.Conv2d(dis_c_out, disease_dim, 1)
        self.classifier = nn.Linear(disease_dim, 1)

        # ----- decoder stage 1: texture upsample + pigmentation FiLM --------
        self.n_up1 = _log2_ratio(skin_upsample_hw, skin_hw, 'skin_upsample_hw/skin_hw')
        self.up1 = _up_stack(self.n_up1, [skin_dim] * (self.n_up1 + 1), upsample)
        self.pig_film = nn.Linear(pig_dim, skin_dim * 2)

        # ----- decoder stage 2: to full resolution ---------------------------
        self.n_up2 = _log2_ratio(size, skin_upsample_hw, 'size/skin_upsample_hw')
        taper = _taper(self.n_up2, c_start=decoder_width, c_min=32)
        self.post_cond = Block(skin_dim, taper[0], pad=dpad)
        self.up2 = _up_stack(self.n_up2, taper, upsample)
        fc = taper[-1]
        self.to_rgb = nn.Conv2d(fc, 3, 3, padding=1, padding_mode=dpad)   # -> baseline B

        # ----- disease code -> full resolution --------------------------------
        # 'bilinear' (every run before --dis_up): Z_d is interpolated to full size and
        #   enters through a 1x1 conv, so it can only add maps that are smooth at the
        #   scale of its own grid (disease_hw = 32: nothing finer than 8 px). Any fine
        #   structure inside the residual then comes from h, i.e. the RECIPIENT's
        #   texture: a disease swap can move redness and shape, not lesion texture.
        # 'learned': resize up-blocks (bilinear x2 + 3x3 conv each) take Z_d to full
        #   size, so the code itself can draw structure down to the pixel.
        self.dis_up = dis_up
        dz = disease_dim
        if dis_up == 'learned':
            n_up_dis = max(1, round(math.log2(size / disease_hw)))
            dz = max(32, disease_dim)
            self.dis_upnet = _up_stack(n_up_dis, [disease_dim] + [dz] * n_up_dis, 'resize')

        # ----- gated disease modulation (full resolution) --------------
        if cond == 'film':
            self.dis_film = (nn.Linear(disease_dim, fc * 2)
                             if disease_mode == 'vector'
                             else nn.Conv2d(dz, fc * 2, 1))
            fuse_in = fc
        else:
            fuse_in = fc + dz
        self.res_head = nn.Sequential(Block(fuse_in, fc, pad=dpad),
                                      nn.Conv2d(fc, 4, 3, padding=1, padding_mode=dpad))


    # ------------------------------------------------------------------ #
    def encode_pig(self, x):
        return self.pig_head(self.pig_pool(self.pig_enc(x)))

    def encode(self, x):
        t = self.tex_enc(self.decolour(x, randomize=self.training))
        p = self.encode_pig(x)
        h = self.dis_trunk(x)
        if self.disease_mode == 'vector':
            h = self.pool(h)
            return t, p, self.mu(h)
        if self._disease_needs_resize or h.shape[-1] != self.disease_hw:
            h = F.interpolate(h, size=(self.disease_hw,) * 2,
                              mode='bilinear', align_corners=False)
        return t, p, self.mu(h)

    def _lesion_texture_dropout(self, t, masks):
        if masks is None or self.lesion_dropout_p <= 0:
            return t
        valid = ~masks.flatten(1).isnan().any(1)
        if not valid.any():
            return t
        mk = torch.nan_to_num(masks, nan=0.0)
        mk = (F.adaptive_max_pool2d(mk, t.shape[-1]) > 0).float()   # dilated
        has_lesion = mk.flatten(1).sum(1) > 0
        drop = torch.rand(t.shape[0], device=t.device) < self.lesion_dropout_p
        drop = (drop & valid & has_lesion).float()[:, None, None, None]
        keep = 1 - mk
        fill = (t * keep).sum((2, 3), keepdim=True) / keep.sum((2, 3), keepdim=True).clamp(min=1)
        fill = fill + 0.1 * torch.randn_like(t)
        return t * (1 - mk * drop) + fill * (mk * drop)

    def _disease_head(self, h, z):
        """Gate logit G and bounded delta from decoder features h and disease code z."""
        if self.disease_mode == 'vector':
            zmap = z[:, :, None, None]
        elif self.dis_up == 'learned':
            zmap = self.dis_upnet(z)
            if zmap.shape[-2:] != h.shape[-2:]:
                zmap = F.interpolate(zmap, size=h.shape[-2:], mode='bilinear',
                                     align_corners=False)
        else:
            zmap = F.interpolate(z, size=h.shape[-2:], mode='bilinear',
                                 align_corners=False)
        if self.cond == 'film':
            if self.disease_mode == 'vector':
                g2, b2 = self.dis_film(z).chunk(2, dim=1)
                g2, b2 = g2[:, :, None, None], b2[:, :, None, None]
            else:
                g2, b2 = self.dis_film(zmap).chunk(2, dim=1)
            hz = h * (1 + g2) + b2
        else:
            if self.disease_mode == 'vector':
                zmap = zmap.expand(-1, -1, *h.shape[-2:])
            hz = torch.cat([h, zmap], dim=1)
        out = self.res_head(hz)
        return out[:, :1], torch.tanh(out[:, 1:])

    def features(self, t, p):
        """Full-resolution decoder features h from texture T and pigmentation P only
        (the healthy branch, before the baseline and disease heads)."""
        h = self.up1(t)
        assert h.shape[-1] == self.skin_upsample_hw
        gamma, beta = self.pig_film(p).chunk(2, dim=1)
        h = h * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = self.post_cond(h)
        h = self.up2(h)
        assert h.shape[-1] == self.size
        return h

    def compose(self, base, gate_logit, delta):
        """recon = base + sigmoid(G) * delta (clamped or bounded) -> (recon, resid)."""
        gate = torch.sigmoid(gate_logit)
        g = gate                                   # value = gate, gradient x gate_recon_grad
        if self.gate_recon_grad < 1.0:
            g = gate.detach() + self.gate_recon_grad * (gate - gate.detach())
        if self.residual == 'bounded':
            resid = g * torch.where(delta >= 0, delta * (1 - base), delta * base)
            recon = base + resid
        else:
            resid = g * delta
            recon = (base + resid).clamp(0, 1)
        return recon, resid

    def decode(self, t, p, z, return_parts=False, return_feat=False):
        h = self.features(t, p)
        base = torch.sigmoid(self.to_rgb(h))
        gate_logit, delta = self._disease_head(h, z)
        recon, resid = self.compose(base, gate_logit, delta)
        if return_parts:
            parts = (recon, base, gate_logit, delta, resid)
            return parts + (h,) if return_feat else parts
        return recon

    def forward(self, x, masks=None, tex_pair=False, zd_grad=None, zd_grad_scale=0.0):
        """zd_grad (bool [B], training only) with zd_grad_scale > 0: for those samples
        (meant: diseased patches with a lesion mask) also return 'seg_gate', the same
        gate logits recomputed with z = mu whose gradient is scaled by zd_grad_scale.
        Only the gate loss uses 'seg_gate', so the gate loss on those lesions reaches
        the disease encoder (scaled) while recon and everything else stay detached."""
        t, p, mu = self.encode(x)
        t_raw = t                              # pre-dropout texture map
        t_alt = None
        if tex_pair and self.training and self.decolour.mode != 'none':
            randomized = self.decolour.mode in ('rand', 'rmmd')
            if self.tcons_view == 'lesion' and masks is not None:
                t_alt = self.tex_enc(self.decolour(lesion_recolour(x, masks),
                                                   randomize=True))
            elif randomized:
                t_alt = self.tex_enc(self.decolour(x, randomize=True))
        if self.training:
            t = self._lesion_texture_dropout(t, masks)
        # Detached by design: the disease encoder is trained ONLY by the
        # classifier + disease contrastive loss, so reconstruction/gate
        # gradients can never move the representation the classifier depends on.
        z = mu.detach() if self.detach_mu else mu

        skin_vec = F.adaptive_avg_pool2d(t, 1).flatten(1)
        disease_vec = mu if mu.dim() == 2 else F.adaptive_avg_pool2d(mu, 1).flatten(1)

        recon, base, gate_logit, delta, resid, h = self.decode(
            t, p, z, return_parts=True, return_feat=True)
        extra = {} if t_alt is None else {'skin_raw': t_raw, 'skin_alt': t_alt}
        if zd_grad is not None and zd_grad_scale > 0 and self.training and zd_grad.any():
            idx = zd_grad.nonzero(as_tuple=True)[0]
            mu_i = mu[idx]
            z_i = mu_i.detach() + zd_grad_scale * (mu_i - mu_i.detach())   # value mu, grad x scale
            seg_gate = gate_logit.clone()
            seg_gate[idx] = self._disease_head(h[idx], z_i)[0]
            extra['seg_gate'] = seg_gate
        return {
            **extra,
            'recon': recon, 'base': base,
            'skin': t, 'skin_vec': skin_vec,
            'pig': p,
            'mu': mu, 'disease_vec': disease_vec,
            'logit': self.classifier(disease_vec).squeeze(-1),
            'change': (recon - base).abs().mean(dim=1, keepdim=True),
            'seg': gate_logit, 'gate': torch.sigmoid(gate_logit), 'delta': delta,
            'resid': resid,
        }


# --------------------------------------------------------------------------- #
# Self-test: shapes, gradients, intervention paths. Run: python model.py
# --------------------------------------------------------------------------- #
def _test_lesion_recolour():
    H = 64
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(H), indexing='ij')
    disk = (((yy - 32) ** 2 + (xx - 32) ** 2) < 15 ** 2).float()[None, None]
    skin = torch.tensor([0.75, 0.55, 0.45]).view(1, 3, 1, 1)
    tex = 1 + 0.1 * torch.randn(1, 1, H, H)
    x = (skin * tex).expand(1, 3, H, H).clone()
    x[:, 1:] = x[:, 1:] * (1 - 0.3 * disk)
    x = x.clamp(0, 1)
    masks = torch.cat([disk, torch.full_like(disk, float('nan'))])
    xb = torch.cat([x, x])

    out0 = lesion_recolour(xb, masks, lam=torch.zeros(2, 1, 1, 1))
    assert torch.allclose(out0, xb, atol=1e-5), 'lam=0 must be identity'
    out1 = lesion_recolour(xb, masks, lam=torch.ones(2, 1, 1, 1))
    assert torch.equal(out1[0][:, disk[0, 0] == 0], xb[0][:, disk[0, 0] == 0]), 'outside changed'
    assert torch.equal(out1[1], xb[1]), 'unmasked patch changed'

    def offset(img):
        li = img.clamp(1e-3, 1).log()
        return ((li * disk).sum((2, 3)) / disk.sum() -
                (li * (1 - disk)).sum((2, 3)) / (1 - disk).sum()).abs().sum()
    assert offset(out1[:1]) < 0.5 * offset(xb[:1]), 'lesion offset not reduced'
    core = (((yy - 32) ** 2 + (xx - 32) ** 2) < 8 ** 2)
    hp = lambda img: img.clamp(1e-3, 1).log() - F.avg_pool2d(
        img.clamp(1e-3, 1).log(), 5, 1, 2, count_include_pad=False)
    err = (hp(out1[:1]) - hp(xb[:1]))[0][:, core].abs().mean()
    assert err < 0.02, f'texture altered inside lesion ({err:.4f})'
    print('[ok] lesion_recolour')


def _selftest():
    torch.manual_seed(0)
    configs = [
        dict(skin_hw=16, skin_upsample_hw=32, disease_hw=32, disease_mode='map',
             cond='film', decolour='rand'),
        dict(skin_hw=16, skin_upsample_hw=32, disease_hw=32, disease_mode='map',
             cond='concat', decolour='gray'),
        dict(skin_hw=8, skin_upsample_hw=16, disease_hw=16, disease_mode='map',
             cond='film', decolour='none'),
        dict(skin_hw=16, skin_upsample_hw=64, disease_hw=16, disease_mode='vector',
             cond='film', decolour='rand'),
        dict(skin_hw=16, skin_upsample_hw=32, disease_hw=32, disease_mode='map',
             cond='film', decolour='rmmd', residual='bounded'),
        dict(skin_hw=16, skin_upsample_hw=32, disease_hw=32, disease_mode='map',
             cond='film', decolour='rand', residual='bounded', tcons_view='lesion'),
        dict(skin_hw=64, disease_hw=32, disease_mode='map', cond='film',
             decolour='rmmd', upsample='resize', dis_up='learned'),
        dict(skin_hw=16, skin_upsample_hw=32, disease_hw=16, disease_mode='map',
             cond='concat', decolour='rmmd', upsample='resize', dis_up='learned'),
    ]
    # 'bilinear' (the default) adds no parameters: old checkpoints load unchanged
    k_old = set(Model(size=256, skin_dim=16, disease_dim=8, pig_dim=8).state_dict())
    k_new = set(Model(size=256, skin_dim=16, disease_dim=8, pig_dim=8,
                      dis_up='learned').state_dict())
    assert k_old < k_new and all(k.startswith('dis_upnet.') for k in k_new - k_old)
    _test_lesion_recolour()
    x = torch.rand(4, 3, 256, 256)
    masks = torch.full((4, 1, 256, 256), float('nan'))
    masks[0] = (torch.rand(1, 256, 256) > 0.8).float()
    masks[1] = 0.0
    for i, cfg in enumerate(configs):
        m = Model(size=256, skin_dim=16, disease_dim=8, pig_dim=8, **cfg)
        m.train()
        o = m(x, masks=masks, tex_pair=True)
        if cfg['decolour'] in ('rand', 'rmmd'):
            assert o['skin_alt'].shape == o['skin_raw'].shape
        for k in ('recon', 'base'):
            assert o[k].shape == (4, 3, 256, 256), (i, k, o[k].shape)
        assert o['change'].shape == (4, 1, 256, 256)
        assert o['gate'].shape == (4, 1, 256, 256)
        assert o['pig'].shape == (4, 8)
        assert o['skin'].shape == (4, 16, cfg['skin_hw'], cfg['skin_hw'])

        m.eval()
        with torch.no_grad():
            oo = m(x)
            swap_p = m.decode(oo['skin'], torch.roll(oo['pig'], 1, 0), oo['mu'])
            swap_z = m.decode(oo['skin'], oo['pig'], torch.roll(oo['mu'], 1, 0))
            assert swap_p.shape == swap_z.shape == (4, 3, 256, 256)
        m.train()

        loss = o['recon'].mean() + o['base'].mean() + o['logit'].mean() \
            + o['change'].mean() + o['gate'].mean()
        loss.backward()
        grads = [p.grad for p in m.parameters() if p.requires_grad]
        assert any(g is not None and g.norm() > 0 for g in grads)
        m.zero_grad(set_to_none=True)
        o2 = m(x, masks=masks)
        (o2['recon'].mean() + o2['base'].mean() + o2['gate'].mean()).backward()
        assert m.mu.weight.grad is None and \
            all(p.grad is None for p in m.dis_trunk.parameters()), 'z leaks decoder grads'
        # --zd_gate_grad: gate loss on the selected samples reaches z, scaled;
        # recon still does not, and the values are unchanged
        m.zero_grad(set_to_none=True)
        sel = torch.tensor([True, False, True, False])
        torch.manual_seed(123)
        o3 = m(x, masks=masks, zd_grad=sel, zd_grad_scale=0.1)
        assert torch.allclose(o3['seg_gate'], o3['seg'], atol=1e-5)
        o3['recon'].mean().backward(retain_graph=True)
        assert m.mu.weight.grad is None, 'recon reaches z with zd_grad'
        o3['seg_gate'][~sel].mean().backward(retain_graph=True)
        assert m.mu.weight.grad is None or m.mu.weight.grad.abs().max() == 0, \
            'unselected samples reach z'
        o3['seg_gate'][sel].mean().backward()
        g_scaled = m.mu.weight.grad.clone()
        assert g_scaled.norm() > 0
        m.zero_grad(set_to_none=True)
        torch.manual_seed(123)
        o4 = m(x, masks=masks, zd_grad=sel, zd_grad_scale=1.0)
        o4['seg_gate'][sel].mean().backward()
        assert torch.allclose(g_scaled, 0.1 * m.mu.weight.grad, rtol=1e-3, atol=1e-8)
        m.zero_grad(set_to_none=True)
        if cfg.get('residual') == 'bounded':
            raw = o['base'] + o['resid']
            assert raw.min() >= -1e-6 and raw.max() <= 1 + 1e-6
        if cfg['decolour'] == 'rmmd':
            g1 = m.decolour(torch.zeros(2, 3, 4, 4), True)
            g2 = m.decolour(torch.ones(2, 3, 4, 4), True)
            assert g1.abs().max() < 1e-6 and (g2 - 1).abs().max() < 1e-6
        assert o['pig'].std(0).mean() > 1e-6 and o['disease_vec'].std(0).mean() > 1e-6
        print(f'[ok] config {i}: {cfg}')
    print('All self-tests passed.')


if __name__ == '__main__':
    _selftest()