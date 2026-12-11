"""Evaluate a retrained FairDisCo-hands checkpoint on the test split:
  1. run inference (branch-1 erythema prediction),
  2. write a results CSV (label, fitzpatrick, prediction, prediction_probability),
  3. print the paper's fairness metrics (PQD / DPM / EOM / AUC) over ITA groups,
  4. report branch-2 skin-tone accuracy = how recoverably skin tone sits in the
     shared features (near chance ~1/6 => well disentangled).

    python eval_fairness_hands.py --ckpt runs/fairdisco_hands/fairdisco_hands.pth \
        --data_root /workspace/dataset/hands_fake_disease --split test
"""
from __future__ import annotations
import argparse
import os
import inspect

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import torchvision.models as _tvm
if "pretrained" not in inspect.signature(_tvm.resnet18).parameters:
    _orig = _tvm.resnet18
    _tvm.resnet18 = lambda pretrained=False, **kw: _orig(
        weights=(_tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None), **kw)

from Models.models_losses import Network          # noqa: E402
from hands_dataset import make_loaders            # noqa: E402
from ita_utils import CATEGORIES, NUM_CATEGORIES  # noqa: E402
from fairness_metrics import cal_metrics, format_report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_root", default="/workspace/dataset/hands_fake_disease")
    ap.add_argument("--metadata", default=None)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out_csv", default=None)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()

    device = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda:0")
    ckpt = torch.load(a.ckpt, map_location=device, weights_only=False)
    n_condition = ckpt.get("n_condition", 2)
    n_skin = ckpt.get("n_skin", NUM_CATEGORIES)
    bottleneck = ckpt.get("bottleneck", 256)

    model = Network("disentangle", [n_condition, n_skin], pretrained=False,
                    bottle_neck=bottleneck).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    metadata = a.metadata or os.path.join(a.data_root, "XXXX-34")
    loaders, sizes, _ = make_loaders(metadata, a.data_root, batch_size=a.batch_size,
                                     num_workers=a.num_workers, limit=a.limit)
    loader = loaders[a.split]
    print(f"evaluating split={a.split} n={sizes[a.split]} on {device}")

    rows = []
    skin_correct = 0
    skin_total = 0
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].float().to(device)
            label = batch["label"]
            fitz = batch["fitzpatrick"]            # 1..N ITA code
            out = model(x)                          # [cond, skin_conf, skin_ce, proj]
            prob = F.softmax(out[0], dim=1)
            top_p, pred = torch.max(prob, dim=1)
            # branch-2 skin-tone recoverability (out[2] = CE head on detached feats)
            skin_pred = torch.max(out[2], dim=1)[1].cpu()
            skin_true = (fitz - 1)
            skin_correct += int((skin_pred == skin_true).sum())
            skin_total += len(skin_true)
            for h, lb, ft, pr, pp in zip(batch["hasher"], label.tolist(),
                                         fitz.tolist(), pred.cpu().tolist(),
                                         top_p.cpu().tolist()):
                rows.append({"hasher": h, "label": int(lb), "fitzpatrick": int(ft),
                             "prediction": int(pr), "prediction_probability": float(pp)})

    df = pd.DataFrame(rows)
    out_csv = a.out_csv or os.path.join(os.path.dirname(a.ckpt),
                                        f"results_{a.split}.csv")
    df.to_csv(out_csv, index=False)
    print(f"wrote {out_csv}  ({len(df)} rows)\n")

    m = cal_metrics(df, num_types=n_skin, is_binary=(n_condition == 2))
    print(format_report(m, CATEGORIES))
    chance = 1.0 / n_skin
    print(f"\nbranch-2 skin-tone accuracy (feature leakage): "
          f"{skin_correct / max(1, skin_total):.4f}  (chance={chance:.3f}; "
          f"lower = better disentanglement)")


if __name__ == "__main__":
    main()
