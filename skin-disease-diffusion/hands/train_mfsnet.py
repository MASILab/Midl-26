#!/usr/bin/env python3
"""Train MFSNet (lesion segmentation) FROM SCRATCH on the hands dataset.

The MFSNet model and its training objective are UNCHANGED from
interpolate/mfsnet_train.py -- same architecture, same `structure_loss`
(weighted BCE + weighted IoU over the four lateral maps), same optimizer
(Adam), and the same default hyperparameters (lr 1e-4, trainsize 224, clip 0.5,
decay_rate 0.05, decay_epoch 25). Only the data pipeline is replaced: instead of
the directory-crawling SkinDataset it reads the hands XXXX-34 (official
train/val split, diseased lesion masks as GT, healthy patches as empty masks),
and the DDP + wandb + gdown + thop scaffolding is dropped so it runs on a single
GPU in this environment. The segmentor uses only patch images and lesion
masks -- never any healthy baseline.
"""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import HandsSegDataset
from mfsnet_model import MFSNet, structure_loss, clip_gradient, adjust_lr


@torch.no_grad()
def validate(model, loader, device, max_batches=None):
    model.eval()
    total, n = 0.0, 0
    for b, (images, gts) in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        images, gts = images.to(device), gts.to(device)
        preds = model(images)
        loss = sum(structure_loss(p, gts) for p in preds)
        total += loss.item()
        n += 1
    model.train()
    return total / max(n, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="/workspace/dataset/hands_fake_disease")
    p.add_argument("--out", default="runs/mfsnet")
    # --- original MFSNet defaults preserved ---
    p.add_argument("--epoch", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batchsize", type=int, default=64)
    p.add_argument("--trainsize", type=int, default=224)
    p.add_argument("--clip", type=float, default=0.5)
    p.add_argument("--decay_rate", type=float, default=0.05)
    p.add_argument("--decay_epoch", type=int, default=25)
    # --- environment / data plumbing ---
    p.add_argument("--pretrained", action="store_true",
                   help="load pretrained Res2Net backbone (needs weights); "
                        "default is train-from-scratch")
    p.add_argument("--include_healthy", action="store_true", default=True,
                   help="include healthy patches with empty masks as negatives")
    p.add_argument("--diseased_only", dest="include_healthy", action="store_false")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--save_every", type=int, default=10)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--limit_train", type=int, default=0,
                   help="cap #train patches (0 = all); for quick dry runs")
    a = p.parse_args()

    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    train_set = HandsSegDataset(a.data_root, split="train", trainsize=a.trainsize,
                                include_healthy=a.include_healthy, augment=True)
    val_set = HandsSegDataset(a.data_root, split="val", trainsize=a.trainsize,
                              include_healthy=a.include_healthy, augment=False)
    if a.limit_train:
        train_set.rows = train_set.rows[:a.limit_train]
        val_set.rows = val_set.rows[:max(8, a.batchsize)]

    train_loader = DataLoader(train_set, batch_size=a.batchsize, shuffle=True,
                              num_workers=a.num_workers, pin_memory=True,
                              drop_last=True)
    val_loader = DataLoader(val_set, batch_size=a.batchsize, shuffle=False,
                            num_workers=a.num_workers, pin_memory=True)
    print(f"train patches: {len(train_set)} | val: {len(val_set)}")

    model = MFSNet(pretrained=a.pretrained).to(device)
    optimizer = torch.optim.Adam(model.parameters(), a.lr)

    best_val = float("inf")
    for epoch in range(1, a.epoch + 1):
        model.train()
        train_loss = 0.0
        for i, (images, gts) in enumerate(train_loader):
            images, gts = images.to(device), gts.to(device)
            preds = model(images)
            loss = sum(structure_loss(p, gts) for p in preds)
            optimizer.zero_grad()
            loss.backward()
            clip_gradient(optimizer, a.clip)
            optimizer.step()
            train_loss += loss.item()
            if i % 10 == 0:
                print(f"epoch {epoch}/{a.epoch} step {i}/{len(train_loader)} "
                      f"loss={loss.item():.4f}")
        train_loss /= max(len(train_loader), 1)
        val_loss = validate(model, val_loader, device, max_batches=20)
        adjust_lr(optimizer, a.lr, epoch, a.decay_rate, a.decay_epoch)
        print(f"[epoch {epoch}] train={train_loss:.4f} val={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), out / "MFSNet_best.pth")
        if epoch % a.save_every == 0 or epoch == a.epoch:
            torch.save(model.state_dict(), out / f"MFSNet_epoch{epoch}.pth")

    print(f"done. best val={best_val:.4f}. checkpoints in {out}")


if __name__ == "__main__":
    main()
