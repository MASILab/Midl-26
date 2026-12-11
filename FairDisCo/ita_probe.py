"""Frozen-feature MLP probe: how well does a model's representation predict the
ITA skin-tone category (6 classes)?

This is the comparison harness. For each model we FREEZE it, extract an
embedding per patch, then train a simple MLP (one hidden layer) on the TRAIN
split to predict the ITA category and evaluate on TEST. A model that
*disentangles* skin tone (FairDisCo) should score LOW here; a model whose
embedding is built to carry tone (try7's ITA-contrastive pigment vector)
should score HIGH.

    # FairDisCo 256-d bottleneck:
    python ita_probe.py --model fairdisco \
        --ckpt runs/fairdisco_hands/fairdisco_hands.pth

    # try7 pigment embedding:
    python ita_probe.py --model try7 \
        --ckpt /workspace/experiments/hands_try7_batch40_nogate_dseg05/best_pig.pt \
        --try7_dir /workspace/code/try7

Both read the SAME patches / same precomputed ITA labels, so the test-set
balanced accuracy is directly comparable across runs.
"""
from __future__ import annotations
import argparse
import inspect
import os
import sys

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, accuracy_score, confusion_matrix

from hands_dataset import (build_dataframe, build_healthy_eval_dataframe,
                           IMAGENET_MEAN, IMAGENET_STD)
from ita_utils import CATEGORIES, NUM_CATEGORIES


# --------------------------------------------------------------------------- #
# Per-model preprocessing + embedding function
# --------------------------------------------------------------------------- #
def load_fairdisco(ckpt_path, device):
    import torchvision.models as tvm
    if "pretrained" not in inspect.signature(tvm.resnet18).parameters:
        _orig = tvm.resnet18
        tvm.resnet18 = lambda pretrained=False, **kw: _orig(
            weights=(tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None), **kw)
    from Models.models_losses import Network
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    n_cond = ckpt.get("n_condition", 2)
    n_skin = ckpt.get("n_skin", NUM_CATEGORIES)
    bottleneck = ckpt.get("bottleneck", 256)
    model = Network("disentangle", [n_cond, n_skin], pretrained=False,
                    bottle_neck=bottleneck).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    def transform(uint8_hwc):
        im = Image.fromarray(uint8_hwc)
        im = TF.resize(im, [256, 256])
        im = TF.center_crop(im, [224, 224])
        t = TF.to_tensor(im)
        return TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)

    def embed(x):
        return model.feature_extractor(x)  # (B, 256) shared bottleneck

    return model, transform, embed


def load_try7(ckpt_path, device, try7_dir):
    sys.path.insert(0, try7_dir)
    from model import Model  # try7/model.py
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ckpt["args"]
    g = lambda k, d=None: a.get(k, d)
    model = Model(g("size", 256), g("skin_dim", 2), g("skin_hw", 64),
                  g("disease_mode", "map"), g("disease_dim", 2), g("disease_hw", 32),
                  g("cond", "film"), g("ortho_dim", 16), g("skin_upsample_hw"),
                  g("decoder_width", 64), pig_dim=g("pig_dim", 16),
                  decolour=g("decolour", "gray"),
                  lesion_dropout_p=g("lesion_dropout_p", 0),
                  residual=g("residual", "clamp"),
                  tcons_view=g("tcons_view", "global")).to(device)
    state = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state, strict=False)
    model.eval()
    size = g("size", 256)

    def transform(uint8_hwc):
        im = Image.fromarray(uint8_hwc).convert("RGB")
        return TF.to_tensor(TF.resize(im, [size, size]))  # [0,1], no norm

    def embed(x):
        return model.encode_pig(x)  # (B, pig_dim)

    return model, transform, embed


# --------------------------------------------------------------------------- #
# Feature extraction
# --------------------------------------------------------------------------- #
from skimage import io
import skimage


def _read_uint8(path):
    img = io.imread(path)
    if img.ndim < 3:
        img = skimage.color.gray2rgb(img)
    if img.shape[2] == 4:
        img = img[:, :, :3]
    return np.ascontiguousarray(img.astype(np.uint8))


@torch.no_grad()
def extract(df, image_root, transform, embed, device, batch_size=64, limit=0):
    sub = df if not limit else df.sample(n=min(limit, len(df)), random_state=0)
    sub = sub.reset_index(drop=True)
    feats, ys, itas = [], [], []
    buf, meta = [], []
    def flush():
        if not buf:
            return
        x = torch.stack(buf).to(device).float()
        e = embed(x).flatten(1).cpu().numpy()
        feats.append(e)
    for i, row in sub.iterrows():
        img = _read_uint8(os.path.join(image_root, str(row["image"])))
        buf.append(transform(img))
        meta.append((int(row["ita_code"]) - 1, float(row["ita"])))
        if len(buf) == batch_size:
            flush(); buf.clear()
    flush()
    X = np.concatenate(feats, axis=0)
    y = np.array([m[0] for m in meta])
    ita = np.array([m[1] for m in meta])
    return X, y, ita


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["fairdisco", "try7"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--try7_dir", default="/workspace/code/try7")
    ap.add_argument("--data_root", default="/workspace/dataset/hands_fake_disease")
    ap.add_argument("--metadata", default=None)
    ap.add_argument("--train_split", default="train")
    ap.add_argument("--test_split", default="test")
    ap.add_argument("--patches", choices=["healthy", "all"], default="healthy",
                    help="healthy = probe ITA on healthy patches + baselines only "
                         "(skin tone 'beyond disease'); all = every patch")
    ap.add_argument("--no_baselines", action="store_true",
                    help="with --patches healthy, drop the healthy_reference baselines")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="cap rows per split (smoke)")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--save_features", default=None, help="optional .npz path")
    a = ap.parse_args()

    device = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda:0")
    metadata = a.metadata or os.path.join(a.data_root, "XXXX-34")
    if a.patches == "healthy":
        df = build_healthy_eval_dataframe(metadata, include_baselines=not a.no_baselines)
        print(f"[probe] HEALTHY-only eval: {len(df)} patches, "
              f"sources={df['source'].value_counts().to_dict()}")
    else:
        df = build_dataframe(metadata)

    if a.model == "fairdisco":
        _, transform, embed = load_fairdisco(a.ckpt, device)
    else:
        _, transform, embed = load_try7(a.ckpt, device, a.try7_dir)

    tr = df[df["split"] == a.train_split]
    te = df[df["split"] == a.test_split]
    print(f"[{a.model}] extracting features: train={len(tr)} test={len(te)} on {device}")
    Xtr, ytr, _ = extract(tr, a.data_root, transform, embed, device, a.batch_size, a.limit)
    Xte, yte, _ = extract(te, a.data_root, transform, embed, device, a.batch_size, a.limit)
    print(f"[{a.model}] feature dim = {Xtr.shape[1]}")

    if a.save_features:
        np.savez(a.save_features, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)

    scaler = StandardScaler().fit(Xtr)
    clf = MLPClassifier(hidden_layer_sizes=(a.hidden,), max_iter=300,
                        early_stopping=True, random_state=0)
    clf.fit(scaler.transform(Xtr), ytr)
    pred = clf.predict(scaler.transform(Xte))

    acc = accuracy_score(yte, pred)
    bacc = balanced_accuracy_score(yte, pred)
    chance = 1.0 / NUM_CATEGORIES
    print("\n================ ITA-category probe ================")
    print(f"model            : {a.model}  ({a.ckpt})")
    print(f"feature dim      : {Xtr.shape[1]}")
    print(f"test accuracy    : {acc:.4f}")
    print(f"test balanced-acc: {bacc:.4f}   (chance = {chance:.3f})")
    print("confusion matrix (rows=true ITA cat, cols=pred):")
    cm = confusion_matrix(yte, pred, labels=list(range(NUM_CATEGORIES)))
    hdr = "        " + " ".join(f"{c[:5]:>6}" for c in CATEGORIES)
    print(hdr)
    for i, rowc in enumerate(cm):
        print(f"{CATEGORIES[i][:7]:>7} " + " ".join(f"{v:>6}" for v in rowc))
    print("====================================================")
    print("Interpretation: LOWER balanced-acc => skin tone is LESS recoverable "
          "from the embedding (more disentangled).")


if __name__ == "__main__":
    main()
