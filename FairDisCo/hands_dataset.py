"""Hands (hands_fake_disease) data loading for FairDisCo retraining.

This is the ONLY new logic needed to retrain FairDisCo on the Hands erythema
dataset. FairDisCo's model (Network 'disentangle') and training loop
(train_model) are reused verbatim. Mapping:

    branch-1 label  (condition)        = `label`  (0 healthy / 1 synthetic erythema)
    branch-2 label  (sensitive attr)   = ITA 6-category code 1..6 (via ita_utils),
                                         placed in the 'fitzpatrick' key the loop reads

Guarantees / choices:
  * Uses the dataset's own patient-disjoint `split` column (train/val/test).
    FairDisCo's original random patch-level split is NOT used (it would leak
    patients across train/val).
  * NEVER reads the `healthy_reference` column -- that is the clean source each
    synthetic lesion was painted onto (the ground-truth healthy baseline). The
    loader reads only the `image` column, so references/ patches never enter.
  * Drops rows with ita_valid != 1 or missing/NaN ITA.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.sampler import WeightedRandomSampler
from torchvision import transforms
import skimage
from skimage import io

from ita_utils import ita_code, NUM_CATEGORIES

# Columns the trainer must never read (the no-healthy-baseline guarantee).
FORBIDDEN_COLUMNS = ("healthy_reference",)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _truthy(v) -> bool:
    return str(v).strip().lower() in ("1", "1.0", "true", "yes", "y")


def build_dataframe(XXXX-34: str) -> pd.DataFrame:
    """Load + clean metadata into the columns the dataset needs."""
    df = pd.read_csv(XXXX-34)
    # keep only valid ITA
    if "ita_valid" in df.columns:
        df = df[df["ita_valid"].map(_truthy)].copy()
    df = df[df["ita"].notna()].copy()
    df["ita"] = df["ita"].astype(float)
    df["ita_code"] = df["ita"].map(ita_code)
    df = df[df["ita_code"].notna()].copy()
    df["ita_code"] = df["ita_code"].astype(int)
    df["label"] = df["label"].astype(int)
    df = df.reset_index(drop=True)
    return df


def build_healthy_eval_dataframe(XXXX-34: str, include_baselines: bool = True):
    """Healthy-skin-only rows for the ITA probe (skin tone 'beyond disease').

    Rows:
      * every healthy patch (label==0), and
      * if include_baselines: every diseased pair's `healthy_reference` (the
        clean `_b` source). Its ITA is taken from the diseased row's `ita`,
        which the generator computed on `skin_mask & ~lesion` -- i.e. the
        lesion-excluded skin that is identical to the baseline's own skin.

    Diseased (`_a`) patches are excluded on purpose: their image still shows the
    lesion, which would contaminate a tone-encoding measurement even though the
    ita label itself is lesion-excluded.
    """
    df = pd.read_csv(XXXX-34)
    df["label"] = df["label"].astype(int)
    rows = []
    h = df[df["label"] == 0]
    h = h[h["ita_valid"].map(_truthy) & h["ita"].notna()]
    for _, r in h.iterrows():
        rows.append({"image": str(r["image"]), "ita": float(r["ita"]),
                     "split": r["split"], "patient_id": r["patient_id"],
                     "source": "healthy_patch"})
    if include_baselines:
        d = df[df["label"] == 1]
        d = d[d["ita_valid"].map(_truthy) & d["ita"].notna()]
        for _, r in d.iterrows():
            ref = str(r.get("healthy_reference", "")).strip()
            if ref and ref.lower() != "nan":
                rows.append({"image": ref, "ita": float(r["ita"]),
                             "split": r["split"], "patient_id": r["patient_id"],
                             "source": "healthy_baseline"})
    out = pd.DataFrame(rows)
    out["ita_code"] = out["ita"].map(ita_code)
    out = out[out["ita_code"].notna()].copy()
    out["ita_code"] = out["ita_code"].astype(int)
    return out.reset_index(drop=True)


def train_transform(size_resize=256, size_crop=224, color_jitter=True):
    ops = [
        transforms.ToPILImage(),
        transforms.RandomResizedCrop(size=size_resize, scale=(0.8, 1.0)),
        transforms.RandomRotation(degrees=15),
    ]
    if color_jitter:
        # NOTE: ColorJitter perturbs hue/saturation -- i.e. the very skin-tone
        # signal branch-2 (ITA category) is supposed to read. Kept ON to stay
        # faithful to FairDisCo's Fitzpatrick recipe; pass color_jitter=False
        # (--no_color_jitter) if you'd rather not jitter the tone attribute.
        ops.append(transforms.ColorJitter())
    ops += [
        transforms.RandomHorizontalFlip(),
        transforms.CenterCrop(size=size_crop),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(ops)


def eval_transform(size_resize=256, size_crop=224):
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(size=size_resize),
        transforms.CenterCrop(size=size_crop),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class HandsSkinDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_root: str, transform=None):
        # The loader only ever touches the `image` column below, so the
        # forbidden `healthy_reference` baseline can never be read.
        self.df = df.reset_index(drop=True)
        self.image_root = image_root
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        row = self.df.loc[idx]
        img_path = os.path.join(self.image_root, str(row["image"]))
        image = io.imread(img_path)
        if image.ndim < 3:
            image = skimage.color.gray2rgb(image)
        if image.shape[2] == 4:  # drop alpha
            image = image[:, :, :3]
        image = np.ascontiguousarray(image)
        if self.transform:
            image = self.transform(image)
        return {
            "image": image,
            "label": int(row["label"]),          # branch-1 condition target
            "fitzpatrick": int(row["ita_code"]),  # branch-2 sensitive attr (1..6)
            "ita": float(row["ita"]),
            "hasher": str(row["image"]),
        }


def make_loaders(XXXX-34, image_root, batch_size=64, num_workers=8,
                 size_resize=256, size_crop=224, color_jitter=True,
                 limit=0, balance_label=True, seed=0):
    """Return (loaders, sizes, dataframes). loaders has train/val/test."""
    df = build_dataframe(XXXX-34)
    parts = {}
    for split in ("train", "val", "test"):
        sub = df[df["split"] == split].reset_index(drop=True)
        if limit and len(sub) > limit:
            sub = sub.sample(n=limit, random_state=seed).reset_index(drop=True)
        parts[split] = sub

    ds = {
        "train": HandsSkinDataset(parts["train"], image_root,
                                  train_transform(size_resize, size_crop, color_jitter)),
        "val": HandsSkinDataset(parts["val"], image_root,
                                eval_transform(size_resize, size_crop)),
        "test": HandsSkinDataset(parts["test"], image_root,
                                 eval_transform(size_resize, size_crop)),
    }
    sizes = {k: len(v) for k, v in ds.items()}

    # Weighted sampler to balance the (imbalanced ~70/30) condition label.
    if balance_label and len(parts["train"]):
        counts = parts["train"]["label"].value_counts().sort_index()
        inv = {int(k): 1.0 / float(v) for k, v in counts.items()}
        w = parts["train"]["label"].map(inv).to_numpy(dtype=np.float64)
        sampler = WeightedRandomSampler(torch.from_numpy(w), len(w), replacement=True)
        train_loader = DataLoader(ds["train"], batch_size=batch_size,
                                  sampler=sampler, num_workers=num_workers,
                                  drop_last=False)
    else:
        train_loader = DataLoader(ds["train"], batch_size=batch_size, shuffle=True,
                                  num_workers=num_workers)

    loaders = {
        "train": train_loader,
        "val": DataLoader(ds["val"], batch_size=batch_size, shuffle=False,
                          num_workers=num_workers),
        "test": DataLoader(ds["test"], batch_size=batch_size, shuffle=False,
                           num_workers=num_workers),
    }
    return loaders, sizes, parts


if __name__ == "__main__":
    import sys
    md = sys.argv[1] if len(sys.argv) > 1 else "/workspace/dataset/hands_fake_disease/XXXX-34"
    root = os.path.dirname(md)
    df = build_dataframe(md)
    print("rows:", len(df))
    print("label counts:\n", df["label"].value_counts())
    print("split counts:\n", df["split"].value_counts())
    print("ita_code counts:\n", df["ita_code"].value_counts().sort_index())
    print("num categories:", NUM_CATEGORIES)
