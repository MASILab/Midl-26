#!/usr/bin/env python3
"""Train the in-repo LaMa-style FFC inpainter FROM SCRATCH on the hands dataset.

Faithful to the paper's scheme: the paper trains LaMa on HAM10000 (a lesion-only
dataset) with the standard self-supervised LaMa recipe. Here, by default:
  * Train on diseased patches (label==1) -- the analog of HAM10000 (--patches).
  * Each step a RANDOM hole is generated (LaMa-style brush+box masks). The
    lesion mask is NOT a training hole -- it is an inference-time input only.
    Input = patch*(1-mask) concatenated with mask.
  * The target is each patch's OWN pixels. The diseased->healthy
    `healthy_reference` pairing is NEVER read (no healthy baseline used).
At inference you feed a diseased patch with its (MFSNet or GT) lesion mask and
the generator fills the hole:  x_normal = G(x_dis*(1-m), m)  (paper Eq. 8).

Losses: L1 (hole-weighted) + optional VGG perceptual + optional adversarial
(PatchGAN, non-saturating) with feature matching -- the standard LaMa mix.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.utils as vutils

from data import HandsInpaintDataset
from ffc_inpainter import (FFCResNetGenerator, NLayerDiscriminator,
                           try_build_perceptual)


def composite(pred, image, mask):
    """Keep known pixels, use prediction inside the hole."""
    return image * (1 - mask) + pred * mask


@torch.no_grad()
def evaluate(gen, loader, device, max_batches=None):
    gen.eval()
    l1_sum, psnr_sum, n = 0.0, 0.0, 0
    for b, batch in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        image = batch["image"].to(device)
        mask = batch["mask"].to(device)
        masked = batch["masked"].to(device)
        pred = gen(torch.cat([masked, mask], dim=1))
        out = composite(pred, image, mask)
        # metrics on the hole only
        diff = (out - image).abs() * mask
        denom = mask.sum(dim=(1, 2, 3)).clamp(min=1)
        l1 = diff.sum(dim=(1, 2, 3)) / denom
        mse = ((out - image) ** 2 * mask).sum(dim=(1, 2, 3)) / denom
        psnr = -10 * torch.log10(mse.clamp(min=1e-10))
        l1_sum += l1.sum().item()
        psnr_sum += psnr.sum().item()
        n += image.size(0)
    gen.train()
    return l1_sum / max(n, 1), psnr_sum / max(n, 1)


@torch.no_grad()
def save_samples(gen, batch, device, path, n=6):
    gen.eval()
    image = batch["image"][:n].to(device)
    mask = batch["mask"][:n].to(device)
    masked = batch["masked"][:n].to(device)
    pred = gen(torch.cat([masked, mask], dim=1))
    out = composite(pred, image, mask)
    mask_rgb = mask.repeat(1, 3, 1, 1)
    grid = torch.cat([masked, mask_rgb, out, image], dim=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    vutils.save_image(grid, path, nrow=n)
    gen.train()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="/workspace/dataset/hands_fake_disease")
    p.add_argument("--out", default="runs/inpainter")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num_workers", type=int, default=8)
    # model
    p.add_argument("--ngf", type=int, default=64)
    p.add_argument("--n_blocks", type=int, default=6)
    p.add_argument("--n_downsampling", type=int, default=3)
    # losses
    p.add_argument("--l1_weight", type=float, default=10.0)
    p.add_argument("--hole_weight", type=float, default=0.0,
                   help="extra L1 weight inside the hole (0 = uniform L1)")
    p.add_argument("--perceptual_weight", type=float, default=1.0)
    p.add_argument("--adv_weight", type=float, default=0.1)
    p.add_argument("--fm_weight", type=float, default=1.0,
                   help="discriminator feature-matching weight")
    p.add_argument("--no_adv", action="store_true", help="disable adversarial loss")
    # data / masks
    p.add_argument("--patches", choices=["diseased", "healthy", "all"],
                   default="diseased",
                   help="which patches to train on (default: diseased, "
                        "paper-faithful analog of lesion-only HAM10000)")
    p.add_argument("--use_lesion_masks", action="store_true",
                   help="also sample real lesion-mask shapes (default: off)")
    p.add_argument("--lesion_prob", type=float, default=0.3)
    # misc
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--limit_train", type=int, default=0,
                   help="cap #train patches (0 = all); for quick dry runs")
    a = p.parse_args()

    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))

    labels = {"diseased": ("1",), "healthy": ("0",), "all": ("0", "1")}[a.patches]
    train_set = HandsInpaintDataset(
        a.data_root, split="train", size=a.size, augment=True, labels=labels,
        use_lesion_masks=a.use_lesion_masks, lesion_prob=a.lesion_prob)
    val_set = HandsInpaintDataset(
        a.data_root, split="val", size=a.size, augment=False, labels=labels,
        use_lesion_masks=a.use_lesion_masks, lesion_prob=a.lesion_prob)
    if a.limit_train:
        train_set.rows = train_set.rows[:a.limit_train]
        val_set.rows = val_set.rows[:max(8, a.batch_size)]

    train_loader = DataLoader(train_set, batch_size=a.batch_size, shuffle=True,
                              num_workers=a.num_workers, pin_memory=True,
                              drop_last=True)
    val_loader = DataLoader(val_set, batch_size=a.batch_size, shuffle=False,
                            num_workers=a.num_workers, pin_memory=True)
    print(f"train patches ({a.patches}): {len(train_set)} | val: {len(val_set)}")

    gen = FFCResNetGenerator(in_nc=4, out_nc=3, ngf=a.ngf,
                             n_downsampling=a.n_downsampling,
                             n_blocks=a.n_blocks).to(device)
    opt_g = torch.optim.Adam(gen.parameters(), lr=a.lr, betas=(0.5, 0.999))

    use_adv = not a.no_adv and a.adv_weight > 0
    disc = opt_d = None
    if use_adv:
        disc = NLayerDiscriminator(in_nc=3, ndf=64, n_layers=3).to(device)
        opt_d = torch.optim.Adam(disc.parameters(), lr=a.lr, betas=(0.5, 0.999))

    perceptual = None
    if a.perceptual_weight > 0:
        perceptual = try_build_perceptual(device)

    fixed_val = next(iter(val_loader))
    best_psnr = -1e9

    for epoch in range(1, a.epochs + 1):
        for i, batch in enumerate(train_loader):
            image = batch["image"].to(device)
            mask = batch["mask"].to(device)
            masked = batch["masked"].to(device)
            inp = torch.cat([masked, mask], dim=1)

            pred = gen(inp)
            out_img = composite(pred, image, mask)

            # ---- discriminator ----
            if use_adv:
                opt_d.zero_grad(set_to_none=True)
                real_logits, _ = disc(image)
                fake_logits, _ = disc(out_img.detach())
                d_loss = (F.softplus(-real_logits).mean()
                          + F.softplus(fake_logits).mean())
                d_loss.backward()
                opt_d.step()

            # ---- generator ----
            opt_g.zero_grad(set_to_none=True)
            if a.hole_weight > 0:
                w = 1.0 + a.hole_weight * mask
                l1 = (((pred - image).abs() * w).mean())
            else:
                l1 = F.l1_loss(pred, image)
            g_loss = a.l1_weight * l1
            logs = {"l1": l1.item()}

            if perceptual is not None:
                perc = perceptual(out_img, image)
                g_loss = g_loss + a.perceptual_weight * perc
                logs["perc"] = perc.item()

            if use_adv:
                fake_logits, fake_feats = disc(out_img)
                adv = F.softplus(-fake_logits).mean()
                g_loss = g_loss + a.adv_weight * adv
                logs["adv"] = adv.item()
                if a.fm_weight > 0:
                    with torch.no_grad():
                        _, real_feats = disc(image)
                    fm = sum(F.l1_loss(f, r) for f, r in zip(fake_feats, real_feats))
                    g_loss = g_loss + a.fm_weight * fm
                    logs["fm"] = fm.item()

            g_loss.backward()
            opt_g.step()

            if i % 50 == 0:
                msg = " ".join(f"{k}={v:.4f}" for k, v in logs.items())
                print(f"epoch {epoch} step {i}/{len(train_loader)} "
                      f"g_loss={g_loss.item():.4f} {msg}")

        val_l1, val_psnr = evaluate(gen, val_loader, device, max_batches=20)
        print(f"[epoch {epoch}] val hole-L1={val_l1:.4f} hole-PSNR={val_psnr:.2f}")

        if epoch % a.save_every == 0 or epoch == a.epochs:
            save_samples(gen, fixed_val, device,
                         out / "samples" / f"epoch{epoch:03d}.png")
            torch.save({"gen": gen.state_dict(), "epoch": epoch, "args": vars(a)},
                       out / "inpainter_last.pth")
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save({"gen": gen.state_dict(), "epoch": epoch, "args": vars(a)},
                       out / "inpainter_best.pth")

    print(f"done. best val hole-PSNR={best_psnr:.2f}. checkpoints in {out}")


if __name__ == "__main__":
    main()
