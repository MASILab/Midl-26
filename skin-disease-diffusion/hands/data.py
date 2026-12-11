"""Datasets driven by the hands_fake_disease XXXX-34.

XXXX-34 columns used here:
    image            relative path to the patch png
    label            '0' healthy, '1' diseased
    mask             relative path to the lesion mask (diseased rows only)
    split            'train' | 'val' | 'test'

Two datasets:

  HandsSegDataset   -- for MFSNet lesion segmentation. Returns (image, gt_mask).
                       Diseased rows use their real lesion mask; healthy rows use
                       an all-zero mask (no lesion). Uses ONLY the patch image and
                       its lesion mask -- never a healthy baseline.

  HandsInpaintDataset -- for self-supervised inpainting. Returns ONLY healthy
                       patches (label==0). A random hole is generated on the fly
                       and the training target is the healthy patch's OWN pixels.
                       The diseased->healthy `healthy_reference` pairing is never
                       read, so no ground-truth healthy baseline is used.
"""
import csv
from pathlib import Path

import numpy as np
import torch
import torch.utils.data as data
from PIL import Image
from torchvision import transforms as T

from masks import MixedMaskGenerator, LesionMaskBank

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def read_metadata(root, split=None, labels=None):
    """Read XXXX-34 rows, optionally filtered by split and label set."""
    root = Path(root)
    with (root / "XXXX-34").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if split is not None:
        splits = {split} if isinstance(split, str) else set(split)
        rows = [r for r in rows if r["split"] in splits]
    if labels is not None:
        labels = {str(x) for x in labels}
        rows = [r for r in rows if r["label"] in labels]
    # keep only rows whose image file exists
    rows = [r for r in rows if (root / r["image"]).is_file()]
    return rows


# --------------------------------------------------------------------------- #
# Segmentation (MFSNet)
# --------------------------------------------------------------------------- #
class HandsSegDataset(data.Dataset):
    def __init__(self, root, split="train", trainsize=224,
                 include_healthy=True, augment=True):
        self.root = Path(root)
        self.trainsize = trainsize
        labels = ("0", "1") if include_healthy else ("1",)
        self.rows = read_metadata(self.root, split=split, labels=labels)
        if not self.rows:
            raise ValueError(f"No rows for split={split!r} under {root}")
        aug = []
        if augment:
            aug = [T.RandomHorizontalFlip(), T.RandomVerticalFlip()]
        self.geom = T.Compose([T.Resize((trainsize, trainsize))] + aug)
        self.img_norm = T.Compose([T.ToTensor(),
                                   T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        with Image.open(self.root / r["image"]) as im:
            img = im.convert("RGB")
        mask_name = (r.get("mask") or "").strip()
        if r["label"] == "1" and mask_name and (self.root / mask_name).is_file():
            with Image.open(self.root / mask_name) as mm:
                gt = mm.convert("L")
        else:
            gt = Image.new("L", img.size, 0)  # healthy -> empty mask

        # apply identical geometric transform (incl. random flips) to both
        seed = torch.seed()
        torch.manual_seed(seed)
        img = self.geom(img)
        torch.manual_seed(seed)
        gt = self.geom(gt)

        img = self.img_norm(img)
        gt = torch.from_numpy(
            (np.asarray(gt, dtype=np.float32) / 255.0 > 0.5).astype(np.float32)
        )[None]
        return img, gt


# --------------------------------------------------------------------------- #
# Self-supervised inpainting
# --------------------------------------------------------------------------- #
class HandsInpaintDataset(data.Dataset):
    """Self-supervised inpainting data. Random holes; target = the patch's OWN
    pixels (never the healthy_reference). `labels` selects which patches to
    train on -- ("1",) diseased (paper-faithful, mirrors the lesion-only
    HAM10000), ("0",) healthy, or ("0", "1") both."""

    def __init__(self, root, split="train", size=256, augment=True,
                 labels=("1",), mask_generator=None, use_lesion_masks=False,
                 lesion_prob=0.3):
        self.root = Path(root)
        self.size = size
        self.rows = read_metadata(self.root, split=split, labels=labels)
        if not self.rows:
            raise ValueError(
                f"No rows for split={split!r} labels={labels} under {root}")

        aug = []
        if augment:
            aug = [T.RandomHorizontalFlip(), T.RandomVerticalFlip()]
        self.tf = T.Compose([T.Resize((size, size))] + aug + [T.ToTensor()])

        if mask_generator is not None:
            self.mask_gen = mask_generator
        else:
            bank = None
            if use_lesion_masks:
                dis = read_metadata(self.root, labels=("1",))
                paths = [self.root / r["mask"] for r in dis
                         if (r.get("mask") or "").strip()
                         and (self.root / r["mask"]).is_file()]
                bank = LesionMaskBank(paths, size) if paths else None
            self.mask_gen = MixedMaskGenerator(
                irregular_prob=0.5, box_prob=0.5,
                lesion_prob=lesion_prob if bank is not None else 0.0,
                lesion_bank=bank)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        with Image.open(self.root / r["image"]) as im:
            img = self.tf(im.convert("RGB"))          # (3, H, W) in [0, 1]
        mask = torch.from_numpy(self.mask_gen(self.size, self.size))  # (1,H,W)
        masked = img * (1.0 - mask)
        return {"image": img, "mask": mask, "masked": masked,
                "uid": Path(r["image"]).stem}
