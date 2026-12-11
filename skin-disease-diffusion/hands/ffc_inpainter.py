"""In-repo LaMa-style inpainter: an FFC (Fast Fourier Convolution) ResNet
generator, a PatchGAN discriminator, and the training losses.

Same family as the paper's LaMa ("Resolution-robust large mask inpainting with
Fourier convolutions"): the generator takes the masked RGB image plus the mask
(4 channels) and outputs a 3-channel RGB image; the global branch of each FFC
block mixes information across the whole patch via a real 2D FFT, which is what
lets a single inpainted region stay globally consistent.

Nothing here reads a healthy ground-truth image: the generator sees only
masked pixels + mask, and the trainer supervises it against the (healthy) input
patch's own pixels.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Fast Fourier Convolution
# --------------------------------------------------------------------------- #
class FourierUnit(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels * 2, out_channels * 2, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels * 2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        b, c, h, w = x.shape
        ffted = torch.fft.rfft2(x, norm="ortho")                 # complex
        ffted = torch.cat([ffted.real, ffted.imag], dim=1)       # (b, 2c, h, w')
        ffted = self.relu(self.bn(self.conv(ffted)))
        r, i = torch.chunk(ffted, 2, dim=1)
        ffted = torch.complex(r.contiguous(), i.contiguous())
        return torch.fft.irfft2(ffted, s=(h, w), norm="ortho")


class SpectralTransform(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        mid = max(2, out_channels // 2)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, mid, 1, bias=False),
            nn.BatchNorm2d(mid), nn.ReLU(inplace=True))
        self.fu = FourierUnit(mid, mid)
        self.conv2 = nn.Conv2d(mid, out_channels, 1, bias=False)

    def forward(self, x):
        x = self.conv1(x)
        return self.conv2(x + self.fu(x))


class FFC(nn.Module):
    """Splits channels into a local (plain conv) and global (spectral) part."""

    def __init__(self, in_channels, out_channels, kernel_size,
                 ratio_gin, ratio_gout, stride=1, padding=0):
        super().__init__()
        in_cg = int(in_channels * ratio_gin)
        in_cl = in_channels - in_cg
        out_cg = int(out_channels * ratio_gout)
        out_cl = out_channels - out_cg
        self.ratio_gout = ratio_gout

        def conv(i, o, spectral=False):
            if i == 0 or o == 0:
                return None
            if spectral:
                return SpectralTransform(i, o)
            return nn.Conv2d(i, o, kernel_size, stride, padding, bias=False)

        self.convl2l = conv(in_cl, out_cl)
        self.convl2g = conv(in_cl, out_cg)
        self.convg2l = conv(in_cg, out_cl)
        self.convg2g = conv(in_cg, out_cg, spectral=True)

    def forward(self, x):
        x_l, x_g = x if isinstance(x, tuple) else (x, 0)
        out_l, out_g = 0, 0
        if self.convl2l is not None:
            out_l = out_l + self.convl2l(x_l)
        if self.convg2l is not None:
            out_l = out_l + self.convg2l(x_g)
        if self.convl2g is not None:
            out_g = out_g + self.convl2g(x_l)
        if self.convg2g is not None:
            out_g = out_g + self.convg2g(x_g)
        return out_l, out_g


class FFC_BN_ACT(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,
                 ratio_gin, ratio_gout, stride=1, padding=0, act=True):
        super().__init__()
        self.ffc = FFC(in_channels, out_channels, kernel_size,
                       ratio_gin, ratio_gout, stride, padding)
        out_cg = int(out_channels * ratio_gout)
        out_cl = out_channels - out_cg
        self.bn_l = nn.BatchNorm2d(out_cl) if out_cl > 0 else nn.Identity()
        self.bn_g = nn.BatchNorm2d(out_cg) if out_cg > 0 else nn.Identity()
        self.act_l = nn.ReLU(inplace=True) if act and out_cl > 0 else nn.Identity()
        self.act_g = nn.ReLU(inplace=True) if act and out_cg > 0 else nn.Identity()

    def forward(self, x):
        x_l, x_g = self.ffc(x)
        x_l = self.act_l(self.bn_l(x_l)) if not isinstance(x_l, int) else 0
        x_g = self.act_g(self.bn_g(x_g)) if not isinstance(x_g, int) else 0
        return x_l, x_g


class FFCResnetBlock(nn.Module):
    def __init__(self, dim, ratio=0.75):
        super().__init__()
        self.conv1 = FFC_BN_ACT(dim, dim, 3, ratio, ratio, padding=1)
        self.conv2 = FFC_BN_ACT(dim, dim, 3, ratio, ratio, padding=1)

    def forward(self, x):
        x_l, x_g = x
        id_l, id_g = x_l, x_g
        x_l, x_g = self.conv1((x_l, x_g))
        x_l, x_g = self.conv2((x_l, x_g))
        x_l = id_l + x_l
        x_g = id_g + x_g
        return x_l, x_g


class FFCResNetGenerator(nn.Module):
    def __init__(self, in_nc=4, out_nc=3, ngf=64, n_downsampling=3,
                 n_blocks=6, ratio=0.75):
        super().__init__()
        layers = [nn.ReflectionPad2d(3),
                  nn.Conv2d(in_nc, ngf, 7, bias=False),
                  nn.BatchNorm2d(ngf), nn.ReLU(inplace=True)]
        # downsampling (plain conv, all-local)
        ch = ngf
        for _ in range(n_downsampling):
            layers += [nn.Conv2d(ch, ch * 2, 3, stride=2, padding=1, bias=False),
                       nn.BatchNorm2d(ch * 2), nn.ReLU(inplace=True)]
            ch *= 2
        self.head = nn.Sequential(*layers)

        # transition into FFC (local -> local+global) then FFC resblocks
        self.to_ffc = FFC_BN_ACT(ch, ch, 3, ratio_gin=0.0, ratio_gout=ratio,
                                 padding=1)
        self.blocks = nn.ModuleList(
            [FFCResnetBlock(ch, ratio=ratio) for _ in range(n_blocks)])

        # upsampling (plain conv-transpose, all-local)
        up = []
        for _ in range(n_downsampling):
            up += [nn.ConvTranspose2d(ch, ch // 2, 3, stride=2, padding=1,
                                      output_padding=1, bias=False),
                   nn.BatchNorm2d(ch // 2), nn.ReLU(inplace=True)]
            ch //= 2
        up += [nn.ReflectionPad2d(3), nn.Conv2d(ch, out_nc, 7), nn.Sigmoid()]
        self.tail = nn.Sequential(*up)

    def forward(self, x):
        x = self.head(x)
        x_l, x_g = self.to_ffc(x)
        for blk in self.blocks:
            x_l, x_g = blk((x_l, x_g))
        if isinstance(x_g, int):
            out = x_l
        else:
            out = torch.cat([x_l, x_g], dim=1)
        return self.tail(out)


# --------------------------------------------------------------------------- #
# PatchGAN discriminator
# --------------------------------------------------------------------------- #
class NLayerDiscriminator(nn.Module):
    def __init__(self, in_nc=3, ndf=64, n_layers=3):
        super().__init__()
        seq = [[nn.Conv2d(in_nc, ndf, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True)]]
        nf = ndf
        for n in range(1, n_layers):
            nf_prev, nf = nf, min(nf * 2, 512)
            seq.append([nn.Conv2d(nf_prev, nf, 4, 2, 1),
                        nn.BatchNorm2d(nf), nn.LeakyReLU(0.2, inplace=True)])
        nf_prev, nf = nf, min(nf * 2, 512)
        seq.append([nn.Conv2d(nf_prev, nf, 4, 1, 1),
                    nn.BatchNorm2d(nf), nn.LeakyReLU(0.2, inplace=True)])
        seq.append([nn.Conv2d(nf, 1, 4, 1, 1)])
        self.stages = nn.ModuleList([nn.Sequential(*s) for s in seq])

    def forward(self, x):
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
        return feats[-1], feats[:-1]   # logits, intermediate features


# --------------------------------------------------------------------------- #
# Perceptual loss (VGG16, guarded for offline use)
# --------------------------------------------------------------------------- #
class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import vgg16, VGG16_Weights
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features.eval()
        self.slices = nn.ModuleList([
            vgg[:4], vgg[4:9], vgg[9:16], vgg[16:23]])
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred, target):
        pred = (pred - self.mean) / self.std
        target = (target - self.mean) / self.std
        loss = 0.0
        for s in self.slices:
            pred, target = s(pred), s(target)
            loss = loss + F.l1_loss(pred, target)
        return loss


def try_build_perceptual(device):
    """Return a VGGPerceptualLoss, or None if weights can't be obtained offline."""
    try:
        return VGGPerceptualLoss().to(device)
    except Exception as e:  # no internet / no cached weights
        print(f"[warn] perceptual loss disabled (could not load VGG16): {e}")
        return None
