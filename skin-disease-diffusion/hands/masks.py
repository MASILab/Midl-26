"""Training-time mask generators for self-supervised inpainting.

Mirrors the spirit of LaMa's MixedMaskGenerator (irregular brush strokes +
random boxes), implemented with PIL/numpy only (no cv2). An optional
LesionMaskBank lets you *also* sample real lesion-mask shapes from the diseased
patches, pasted at random onto a healthy patch -- this matches the hole shapes
the inpainter faces at inference, but it is OFF by default so training stays
faithful to LaMa's default random-mask recipe.

A mask is a float32 array of shape (H, W) with 1 = hole (to inpaint),
0 = keep. Generators never return an all-zero or all-one mask.
"""
import math
import random

import numpy as np
from PIL import Image, ImageDraw


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def make_irregular_mask(h, w, min_times=1, max_times=10, max_angle=5,
                        max_len_frac=0.5, max_width_frac=0.22):
    """Free-form brush strokes (round-capped random walk)."""
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    max_len = max(4, int(max_len_frac * min(h, w)))
    max_width = max(3, int(max_width_frac * min(h, w)))
    for _ in range(random.randint(min_times, max_times)):
        x = random.randint(0, w - 1)
        y = random.randint(0, h - 1)
        for _ in range(random.randint(1, max_angle)):
            angle = random.uniform(0, 2 * math.pi)
            length = random.randint(max_len // 4, max_len)
            width = random.randint(max(1, max_width // 4), max_width)
            nx = int(x + length * math.cos(angle))
            ny = int(y + length * math.sin(angle))
            draw.line([x, y, nx, ny], fill=255, width=width)
            r = width // 2
            if r > 0:
                draw.ellipse([x - r, y - r, x + r, y + r], fill=255)
            x = _clamp(nx, 0, w - 1)
            y = _clamp(ny, 0, h - 1)
    return (np.asarray(mask, dtype=np.float32) / 255.0 > 0.5).astype(np.float32)


def make_box_mask(h, w, min_times=1, max_times=4, margin=8,
                  min_size_frac=0.15, max_size_frac=0.5):
    """A few axis-aligned rectangles."""
    mask = np.zeros((h, w), np.float32)
    min_size = max(4, int(min_size_frac * min(h, w)))
    max_size = max(min_size + 1, int(max_size_frac * min(h, w)))
    for _ in range(random.randint(min_times, max_times)):
        bw = random.randint(min_size, max_size)
        bh = random.randint(min_size, max_size)
        x = random.randint(margin, max(margin, w - bw - margin))
        y = random.randint(margin, max(margin, h - bh - margin))
        mask[y:y + bh, x:x + bw] = 1.0
    return mask


class LesionMaskBank:
    """Samples real lesion-mask shapes from the diseased patches' mask files."""

    def __init__(self, mask_paths, size, min_coverage=0.01, max_coverage=0.9):
        self.mask_paths = list(mask_paths)
        self.size = size
        self.min_coverage = min_coverage
        self.max_coverage = max_coverage
        if not self.mask_paths:
            raise ValueError("LesionMaskBank got no mask paths.")

    def sample(self, h, w):
        for _ in range(8):
            p = random.choice(self.mask_paths)
            try:
                with Image.open(p) as im:
                    m = im.convert("L").resize((w, h), Image.Resampling.NEAREST)
            except Exception:
                continue
            arr = (np.asarray(m, dtype=np.float32) / 255.0 > 0.5).astype(np.float32)
            # random flips / 90-deg rotations so holes are not always identical
            if random.random() < 0.5:
                arr = arr[:, ::-1].copy()
            if random.random() < 0.5:
                arr = arr[::-1, :].copy()
            if random.random() < 0.5:
                arr = np.rot90(arr, random.randint(1, 3)).copy()
            cov = arr.mean()
            if self.min_coverage <= cov <= self.max_coverage:
                return arr
        return make_box_mask(h, w)  # fallback


class MixedMaskGenerator:
    """Picks among irregular / box / (optional) lesion masks each call.

    Weights are relative probabilities. `lesion_bank` enables real lesion
    shapes; leave it None for LaMa's default random-only behaviour.
    """

    def __init__(self, irregular_prob=0.5, box_prob=0.5, lesion_prob=0.0,
                 lesion_bank=None, min_coverage=0.01, max_coverage=0.9):
        self.lesion_bank = lesion_bank
        if lesion_bank is None:
            lesion_prob = 0.0
        weights = np.array([irregular_prob, box_prob, lesion_prob], dtype=np.float64)
        if weights.sum() <= 0:
            weights = np.array([1.0, 1.0, 0.0])
        self.weights = weights / weights.sum()
        self.min_coverage = min_coverage
        self.max_coverage = max_coverage

    def __call__(self, h, w):
        for _ in range(8):
            kind = np.random.choice(3, p=self.weights)
            if kind == 0:
                mask = make_irregular_mask(h, w)
            elif kind == 1:
                mask = make_box_mask(h, w)
            else:
                mask = self.lesion_bank.sample(h, w)
            cov = float(mask.mean())
            if self.min_coverage <= cov <= self.max_coverage:
                return mask[None].astype(np.float32)  # (1, H, W)
        # guarantee a non-degenerate mask
        mask = make_box_mask(h, w, min_times=1, max_times=1)
        return mask[None].astype(np.float32)
