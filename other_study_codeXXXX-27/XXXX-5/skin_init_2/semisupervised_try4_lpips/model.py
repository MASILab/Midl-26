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
    def __init__(self, ci, co):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, 1, 1), nn.GroupNorm(gn_groups(co), co), nn.SiLU())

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
    def __init__(self, ci, co):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(ci, co, 4, 2, 1),
            nn.GroupNorm(gn_groups(co), co), nn.SiLU())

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


def _up_stack(n_up, channels):
    if n_up == 0:
        return nn.Identity()
    return nn.Sequential(*[UpBlock(channels[i], channels[i + 1]) for i in range(n_up)])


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
    """g_alpha(X) = clip(a * (sum_c alpha_c X_c)^gamma + b).

    ADAPTED from the mechanism named in 'Automated Disentangling Analysis of
    Skin Colour for Lesion Images' (MICCAI 2026): random convex channel
    mixing (alpha ~ Dirichlet(1)) destroys consistent chroma cues; random
    monotone tone jitter (gamma/gain/bias) destroys absolute-intensity cues;
    pixelwise map preserves all spatial structure. Each draw is monotone in
    the projected luminance (up to clipping) -- 'mostly monotonic'.
    VERIFY against the paper's exact equation before publication; the
    adaptation surface is confined to this class.

    Deterministic at eval: alpha = (1/3,1/3,1/3), identity tone curve.
    """
    def __init__(self, mode='rand'):
        super().__init__()
        assert mode in ('rand', 'gray', 'none')
        self.mode = mode
        self.out_channels = 3 if mode == 'none' else 1

    def forward(self, x, randomize):
        if self.mode == 'none':
            return x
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
# Model
# --------------------------------------------------------------------------- #
class Model(nn.Module):
    """
    Pigmentation-texture-disease model (v4). Factorization:
      T  = E_t(g_alpha(X))         spatial texture map (chroma destroyed at input)
      P  = E_p(X)                  compact pigmentation vector
      Z_d ~ N(mu, sigma^2)         disease code (spatial map by default)
    Decoder:
      B      = D(T, FiLM_P)                      pseudo-healthy baseline
      X_hat  = clip(B + sigmoid(M) * Delta)      gated disease residual
      [M, Delta] = R(features, Z_d)              (FiLM or concat fusion, as before)
    'base' output is B -- a *structural* pseudo-healthy image, replacing the
    old decode(s, z=0), which was an unsupervised off-manifold evaluation.

    Lesion texture dropout (train only): with prob p, T-cells under the
    (dilated) erythema mask are replaced by the patch's own outside-lesion
    mean texture + noise, forcing lesion appearance to route through Z_d and
    teaching B to inpaint healthy skin under lesions.
    """
    def __init__(self, size=256, skin_dim=16, skin_hw=16,
                 disease_mode='map', disease_dim=8, disease_hw=32,
                 cond='film', ortho_dim=16, skin_upsample_hw=None,
                 decoder_width=64, pig_dim=8, decolour='rand',
                 lesion_dropout_p=0.5):
        super().__init__()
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

        # ----- texture encoder: sees ONLY the decolourized image -----------
        self.decolour = Decolour(decolour)
        n_down_skin = _log2_ratio(size, skin_hw, 'size/skin_hw')
        self.tex_enc = _down_stack(n_down_skin, c_in=self.decolour.out_channels,
                                   c_out=skin_dim)

        # ----- pigmentation encoder: full RGB -> compact vector ------------
        self.pig_enc = _down_stack(4, c_in=3, c_out=64)
        self.pig_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.pig_head = nn.Linear(64, pig_dim)
        self.ita_head = nn.Linear(pig_dim, 1)   # weak ITA anchor (Chardon 1991)

        # ----- disease encoder (unchanged from v3) --------------------------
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
            self.logvar = nn.Linear(dis_c_out, disease_dim)
        else:
            self.mu = nn.Conv2d(dis_c_out, disease_dim, 1)
            self.logvar = nn.Conv2d(dis_c_out, disease_dim, 1)
        self.classifier = nn.Linear(disease_dim, 1)

        # ----- decoder stage 1: texture upsample + pigmentation FiLM --------
        self.n_up1 = _log2_ratio(skin_upsample_hw, skin_hw, 'skin_upsample_hw/skin_hw')
        self.up1 = _up_stack(self.n_up1, [skin_dim] * (self.n_up1 + 1))
        self.pig_film = nn.Linear(pig_dim, skin_dim * 2)

        # ----- decoder stage 2: to full resolution ---------------------------
        self.n_up2 = _log2_ratio(size, skin_upsample_hw, 'size/skin_upsample_hw')
        taper = _taper(self.n_up2, c_start=decoder_width, c_min=32)
        self.post_cond = Block(skin_dim, taper[0])
        self.up2 = _up_stack(self.n_up2, taper)
        fc = taper[-1]
        self.to_rgb = nn.Conv2d(fc, 3, 3, padding=1)        # -> baseline B

        # ----- gated disease residual branch (full resolution) --------------
        if cond == 'film':
            self.dis_film = (nn.Linear(disease_dim, fc * 2)
                             if disease_mode == 'vector'
                             else nn.Conv2d(disease_dim, fc * 2, 1))
            fuse_in = fc
        else:
            fuse_in = fc + disease_dim
        self.res_head = nn.Sequential(Block(fuse_in, fc),
                                      nn.Conv2d(fc, 4, 3, padding=1))

        # ----- frozen ortho projections kept for compatibility (default off)
        gd = torch.randn(ortho_dim, disease_dim)
        gs = torch.randn(ortho_dim, skin_dim)
        self.register_buffer('orth_proj_d', F.normalize(gd, dim=1))
        self.register_buffer('orth_proj_s', F.normalize(gs, dim=1))

    # ------------------------------------------------------------------ #
    def encode_pig(self, x):
        return self.pig_head(self.pig_pool(self.pig_enc(x)))

    def encode(self, x):
        t = self.tex_enc(self.decolour(x, randomize=self.training))
        p = self.encode_pig(x)
        h = self.dis_trunk(x)
        if self.disease_mode == 'vector':
            h = self.pool(h)
            return t, p, self.mu(h), self.logvar(h).clamp(-8, 6)
        if self._disease_needs_resize or h.shape[-1] != self.disease_hw:
            h = F.interpolate(h, size=(self.disease_hw,) * 2,
                              mode='bilinear', align_corners=False)
        return t, p, self.mu(h), self.logvar(h).clamp(-8, 6)

    def _lesion_texture_dropout(self, t, masks):
        """Routing mechanism: with prob p, replace T-cells under the lesion
        mask with the patch's own outside-lesion mean texture (+noise)."""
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

    def decode(self, t, p, z, return_parts=False):
        h = self.up1(t)
        assert h.shape[-1] == self.skin_upsample_hw
        gamma, beta = self.pig_film(p).chunk(2, dim=1)
        h = h * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = self.post_cond(h)
        h = self.up2(h)
        assert h.shape[-1] == self.size
        base = torch.sigmoid(self.to_rgb(h))

        if self.disease_mode == 'vector':
            zmap = z[:, :, None, None]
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
        gate_logit, delta = out[:, :1], torch.tanh(out[:, 1:])
        recon = (base + torch.sigmoid(gate_logit) * delta).clamp(0, 1)
        if return_parts:
            return recon, base, gate_logit, delta
        return recon

    def forward(self, x, masks=None, stochastic=True, skin_contrast_norm='none'):
        t, p, mu, lv = self.encode(x)
        if self.training:
            t = self._lesion_texture_dropout(t, masks)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if stochastic else mu

        skin_vec = F.adaptive_avg_pool2d(t, 1).flatten(1)
        if skin_contrast_norm == 'instance':
            skin_vec_c = F.adaptive_avg_pool2d(F.instance_norm(t), 1).flatten(1)
        else:
            skin_vec_c = skin_vec
        disease_vec = mu if mu.dim() == 2 else F.adaptive_avg_pool2d(mu, 1).flatten(1)

        recon, base, gate_logit, delta = self.decode(t, p, z, return_parts=True)
        return {
            'recon': recon, 'base': base,
            'skin': t, 'skin_vec': skin_vec, 'skin_vec_c': skin_vec_c,
            'pig': p, 'ita_pred': self.ita_head(p).squeeze(-1),
            'mu': mu, 'logvar': lv, 'disease_vec': disease_vec,
            'logit': self.classifier(disease_vec).squeeze(-1),
            'seg': gate_logit, 'gate': torch.sigmoid(gate_logit), 'delta': delta,
            'orth_d': disease_vec @ self.orth_proj_d.T,
            'orth_s': skin_vec_c @ self.orth_proj_s.T,
        }


# --------------------------------------------------------------------------- #
# Self-test: shapes, gradients, intervention paths. Run: python model.py
# --------------------------------------------------------------------------- #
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
    ]
    x = torch.rand(4, 3, 256, 256)
    masks = torch.full((4, 1, 256, 256), float('nan'))
    masks[0] = (torch.rand(1, 256, 256) > 0.8).float()   # one masked diseased
    masks[1] = 0.0                                        # one masked healthy
    for i, cfg in enumerate(configs):
        m = Model(size=256, skin_dim=16, disease_dim=8, ortho_dim=16,
                  pig_dim=8, **cfg)
        m.train()
        o = m(x, masks=masks, stochastic=True)
        for k in ('recon', 'base'):
            assert o[k].shape == (4, 3, 256, 256), (i, k, o[k].shape)
        assert o['seg'].shape == (4, 1, 256, 256)
        assert o['pig'].shape == (4, 8)
        assert o['skin'].shape == (4, 16, cfg['skin_hw'], cfg['skin_hw'])

        # intervention paths: pigment swap, disease removal, disease swap
        m.eval()
        with torch.no_grad():
            oo = m(x, stochastic=False)
            swap_p = m.decode(oo['skin'], torch.roll(oo['pig'], 1, 0), oo['mu'])
            swap_z = m.decode(oo['skin'], oo['pig'], torch.roll(oo['mu'], 1, 0))
            assert swap_p.shape == swap_z.shape == (4, 3, 256, 256)
        m.train()

        loss = o['recon'].mean() + o['base'].mean() + o['logit'].mean() \
            + o['seg'].mean() + o['ita_pred'].mean()
        loss.backward()
        grads = [p.grad for p in m.parameters() if p.requires_grad]
        assert any(g is not None and g.norm() > 0 for g in grads)
        assert m.orth_proj_d.grad is None and m.orth_proj_s.grad is None
        assert o['pig'].std(0).mean() > 1e-6 and o['disease_vec'].std(0).mean() > 1e-6
        print(f'[ok] config {i}: {cfg}')
    print('All self-tests passed.')


if __name__ == '__main__':
    _selftest()