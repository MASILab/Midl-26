"""Retrain FairDisCo (disentangle) on the Hands erythema dataset.

Reuses FairDisCo's Network + losses UNCHANGED; the data loading is new
(hands_dataset.py) and the training loop is a close copy of FairDisCo's
train_model with ONE deliberate change: the best checkpoint is selected on
val BALANCED accuracy (not plain accuracy), which is the right choice under
the ~70/30 healthy:erythema imbalance. It also logs, per epoch, the branch-2
skin-tone probe accuracy (near 1/6 => tone is well disentangled).

Branch-1 predicts erythema (0 healthy / 1 synthetic lesion); branch-2
disentangles the ITA 6-category skin tone. Uses the dataset's patient-disjoint
split and never reads the healthy_reference baseline.

Full run:
    python train_hands.py --data_root /workspace/dataset/hands_fake_disease \
        --out runs/fairdisco_hands --epochs 30 --batch_size 64

Smoke test:
    python train_hands.py --out runs/smoke --epochs 2 --batch_size 8 \
        --limit 64 --num_workers 0
"""
from __future__ import annotations
import argparse
import copy
import inspect
import json
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import balanced_accuracy_score

# --- torchvision >=0.15 removed the `pretrained=` kwarg; FairDisCo's Network
# --- still uses it. Shim it to the new weights= API so their file is unchanged.
import torchvision.models as _tvm
if "pretrained" not in inspect.signature(_tvm.resnet18).parameters:
    _orig_resnet18 = _tvm.resnet18

    def _resnet18(pretrained=False, **kw):
        if "weights" not in kw:
            kw["weights"] = _tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        return _orig_resnet18(**kw)

    _tvm.resnet18 = _resnet18

from Models.models_losses import (  # noqa: E402
    Network, Confusion_Loss, Supervised_Contrastive_Loss,
)
from hands_dataset import make_loaders  # noqa: E402
from ita_utils import NUM_CATEGORIES    # noqa: E402


def train_model(loaders, device, sizes, model, criterion, optimizer, scheduler,
                writer, num_epochs, alpha, beta):
    """FairDisCo disentangle training loop; best model chosen by val balanced
    accuracy. Loss = CE(cond) + alpha*confusion(skin) + CE(skin|detach) +
    beta*SupCon(cond)."""
    since = time.time()
    results = []
    best_wts = copy.deepcopy(model.state_dict())
    best_bacc, best_epoch = -1.0, 0
    step = 0
    for epoch in range(num_epochs):
        print(f"Epoch {epoch}/{num_epochs - 1}\n" + "-" * 10)
        for phase in ["train", "val"]:
            train = phase == "train"
            model.train() if train else model.eval()
            run_loss = run_corr = run_bacc = 0.0
            skin_corr = skin_tot = 0
            for batch in loaders[phase]:
                x = batch["image"].float().to(device)
                yc = batch["label"].to(device)                 # condition 0/1
                yt = (batch["fitzpatrick"] - 1).to(device)      # ITA code 0..5
                optimizer.zero_grad()
                with torch.set_grad_enabled(train):
                    out = model(x)                               # [cond, skinconf, skince, proj]
                    _, preds = torch.max(out[0], 1)
                    l0 = criterion[0](out[0], yc)                # condition CE
                    l1 = criterion[1](out[1], yt)                # confusion (adversarial)
                    l2 = criterion[2](out[2], yt)                # skin CE on detached feats
                    l3 = criterion[3](out[3], yc)                # supervised contrastive
                    loss = l0 + alpha * l1 + l2 + beta * l3
                    if train:
                        loss.backward()
                        optimizer.step()
                bs = x.size(0)
                run_loss += loss.item() * bs
                run_corr += torch.sum(preds == yc).item()
                run_bacc += balanced_accuracy_score(yc.cpu(), preds.cpu()) * bs
                skin_corr += torch.sum(torch.max(out[2], 1)[1] == yt).item()
                skin_tot += bs
                if train:
                    writer.add_scalar("Loss/train", loss.item(), step)
                    writer.add_scalar("Loss/train_loss0_cond", l0.item(), step)
                    writer.add_scalar("Loss/train_loss1_confusion", l1.item(), step)
                    writer.add_scalar("Loss/train_loss2_skinCE", l2.item(), step)
                    writer.add_scalar("Loss/train_loss3_contrast", l3.item(), step)
                    step += 1
            if train:
                scheduler.step()
            n = sizes[phase]
            ep_loss, ep_acc = run_loss / n, run_corr / n
            ep_bacc = run_bacc / n
            skin_acc = skin_corr / max(1, skin_tot)
            print(f"  {phase:>5}  loss {ep_loss:.4f}  acc {ep_acc:.4f}  "
                  f"bal-acc {ep_bacc:.4f}  skin-probe {skin_acc:.4f}")
            writer.add_scalar(f"BalancedAcc/{phase}", ep_bacc, epoch)
            writer.add_scalar(f"Accuracy/{phase}", ep_acc, epoch)
            writer.add_scalar(f"SkinProbe/{phase}", skin_acc, epoch)
            if phase == "val":
                writer.add_scalar("Loss/val", ep_loss, epoch)
                writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)
                if ep_bacc > best_bacc:
                    best_bacc, best_epoch = ep_bacc, epoch
                    best_wts = copy.deepcopy(model.state_dict())
                    print(f"    * new best val bal-acc {ep_bacc:.4f}")
            results.append([phase, epoch, ep_loss, ep_acc, ep_bacc, skin_acc])
    print(f"done in {(time.time() - since) / 60:.1f} min; "
          f"best val bal-acc {best_bacc:.4f} @ epoch {best_epoch}")
    last_wts = copy.deepcopy(model.state_dict())   # final-epoch (fully disentangled)
    model.load_state_dict(best_wts)
    df = pd.DataFrame(results, columns=["phase", "epoch", "loss", "accuracy",
                                        "balanced_accuracy", "skin_probe_acc"])
    return model, df, best_bacc, best_epoch, last_wts


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="/workspace/dataset/hands_fake_disease")
    p.add_argument("--metadata", default=None, help="defaults to <data_root>/XXXX-34")
    p.add_argument("--out", default="runs/fairdisco_hands")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--alpha", type=float, default=1.0, help="confusion-loss weight")
    p.add_argument("--beta", type=float, default=0.8, help="contrastive-loss weight")
    p.add_argument("--bottleneck", type=int, default=256,
                   help="shared feature dim (set 32 to match try7's pig)")
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--no_color_jitter", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="cap rows per split (smoke)")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    a = parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    metadata = a.metadata or os.path.join(a.data_root, "XXXX-34")
    device = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda:0")
    print(f"device={device}  metadata={metadata}")

    loaders, sizes, parts = make_loaders(
        XXXX-34=metadata, image_root=a.data_root, batch_size=a.batch_size,
        num_workers=a.num_workers, color_jitter=not a.no_color_jitter,
        limit=a.limit, seed=a.seed)
    print("split sizes:", sizes)
    print("train label balance:", parts["train"]["label"].value_counts().to_dict())
    print("train ITA-code balance:",
          parts["train"]["ita_code"].value_counts().sort_index().to_dict())

    model = Network("disentangle", [2, NUM_CATEGORIES],
                    pretrained=not a.no_pretrained, bottle_neck=a.bottleneck).to(device)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters")

    criterion = [nn.CrossEntropyLoss(), Confusion_Loss(),
                 nn.CrossEntropyLoss(), Supervised_Contrastive_Loss(0.1, device)]
    optimizer = optim.Adam(model.parameters(), a.lr)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.9)
    writer = SummaryWriter(log_dir=os.path.join(a.out, "tb"))

    model, results, best_bacc, best_epoch, last_wts = train_model(
        loaders, device, sizes, model, criterion, optimizer, scheduler,
        writer, a.epochs, a.alpha, a.beta)
    writer.close()

    meta = {"n_condition": 2, "n_skin": NUM_CATEGORIES,
            "bottleneck": a.bottleneck, "args": vars(a)}
    ckpt_path = os.path.join(a.out, "fairdisco_hands.pth")
    torch.save({"model": model.state_dict(), "best_val_balanced_acc": best_bacc,
                "best_epoch": best_epoch, **meta}, ckpt_path)
    # Final-epoch weights: the disease task saturates almost immediately, so the
    # best-val-acc checkpoint can be barely disentangled; the final epoch has had
    # the full confusion/contrastive training and is the fair probe target.
    last_path = os.path.join(a.out, "fairdisco_hands_last.pth")
    torch.save({"model": last_wts, "epoch": a.epochs, **meta}, last_path)
    results.to_csv(os.path.join(a.out, "training_results.csv"), index=False)
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(vars(a), f, indent=2)
    print(f"saved best -> {ckpt_path} (ep {best_epoch}); final -> {last_path} (ep {a.epochs})")


if __name__ == "__main__":
    main()
