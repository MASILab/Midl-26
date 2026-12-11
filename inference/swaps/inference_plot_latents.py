
#!/usr/bin/env python3
"""Simple PCA: disease by label, pigmentation by estimated ITA.

Works off the output directory of inference/vae_inference.py: rows come
from its manifest.csv and latents (pig, mu) from its latents/*.npz, so no
model is loaded here. Images are read only to estimate ITA.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF


class Patches(Dataset):
    def __init__(self, rows, root, size):
        self.rows = rows
        self.root = Path(root)
        self.size = size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        with Image.open(self.root / self.rows[i]["image"]) as im:
            x = TF.to_tensor(
                TF.resize(im.convert("RGB"), [self.size, self.size])
            )
        return x


def estimate_ita(x):
    """
    Approximate ITA from sRGB.

    ITA = atan2(L* - 50, b*) * 180/pi

    This is an image-derived skin-tone proxy, not calibrated
    pigmentation measurement.
    """
    rgb = x.detach().cpu().permute(0, 2, 3, 1).numpy()

    # Mean RGB for each patch.
    rgb = rgb.mean(axis=(1, 2))

    # sRGB -> linear RGB
    linear = np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4,
    )

    # Linear RGB -> XYZ, D65
    matrix = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])

    xyz = linear @ matrix.T
    xyz /= np.array([0.95047, 1.0, 1.08883])

    delta = 6 / 29

    f = np.where(
        xyz > delta**3,
        np.cbrt(xyz),
        xyz / (3 * delta**2) + 4 / 29,
    )

    L = 116 * f[:, 1] - 16
    b = 200 * (f[:, 1] - f[:, 2])

    return np.degrees(np.arctan2(L - 50, b))


def plot_disease(xy, labels, path, title, explained):
    fig, ax = plt.subplots(figsize=(8, 6.5))

    for label, name, color in [
        (0, "Healthy", "#2878b5"),
        (1, "Diseased", "#d64b4b"),
    ]:
        take = labels == label
        ax.scatter(
            xy[take, 0], xy[take, 1],
            s=17, alpha=0.6, c=color,
            linewidths=0,
            label=f"{name} (n={take.sum()})",
        )

    ax.set_xlabel(f"PC1 ({explained[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({explained[1]*100:.1f}%)")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.15)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_pigmentation(xy, ita, path, title, explained):
    fig, ax = plt.subplots(figsize=(8, 6.5))

    sc = ax.scatter(
        xy[:, 0], xy[:, 1],
        c=ita, cmap="coolwarm",
        s=18, alpha=0.75,
        linewidths=0,
    )

    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("Estimated ITA (degrees)")

    ax.set_xlabel(f"PC1 ({explained[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({explained[1]*100:.1f}%)")
    ax.set_title(title)
    ax.grid(alpha=0.15)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--inference_dir", required=True,
        help="output directory of inference/vae_inference.py",
    )
    p.add_argument(
        "--out", default=None,
        help="default: <inference_dir>/latent_pca",
    )
    p.add_argument(
        "--splits", nargs="+", default=None,
        help="default: every split in the manifest",
    )
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    inference_dir = Path(args.inference_dir)
    inf_cfg = json.loads((inference_dir / "config.json").read_text())
    root = Path(inf_cfg["data_root"])
    size = int(inf_cfg["size"][0])
    out = Path(args.out) if args.out else inference_dir / "latent_pca"
    out.mkdir(parents=True, exist_ok=True)

    with (inference_dir / "manifest.csv").open(newline="") as f:
        rows = [
            r for r in csv.DictReader(f)
            if r["status"] in ("generated", "reused")
            and (args.splits is None or r["split"] in args.splits)
        ]
    split_names = sorted({r["split"] for r in rows})

    loader = DataLoader(
        Patches(rows, root, size),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )

    disease_vectors = []
    pigmentation_vectors = []
    ita_values = []

    for x in loader:
        ita_values.extend(estimate_ita(x))

    for r in rows:
        lat = np.load(inference_dir / r["latent_output"])
        mu = torch.from_numpy(lat["mu"])[None]

        disease_vec = (
            mu if mu.ndim == 2
            else F.adaptive_avg_pool2d(mu, 1).flatten(1)
        )

        disease_vectors.append(disease_vec.numpy())
        pigmentation_vectors.append(lat["pig"][None])

    disease_vectors = np.concatenate(disease_vectors)
    pigmentation_vectors = np.concatenate(pigmentation_vectors)
    ita_values = np.asarray(ita_values)

    def pca(vectors):
        standardized = StandardScaler().fit_transform(vectors)
        reducer = PCA(n_components=2)
        xy = reducer.fit_transform(standardized)
        return xy, reducer.explained_variance_ratio_

    disease_xy, disease_var = pca(disease_vectors)
    pig_xy, pig_var = pca(pigmentation_vectors)

    labels = np.array([int(r["label"]) for r in rows])
    splits = np.array([r["split"] for r in rows])

    for split in split_names:
        take = splits == split

        plot_disease(
            disease_xy[take],
            labels[take],
            out / f"pca_disease_{split}.png",
            f"Disease latent PCA — {split}",
            disease_var,
        )

        plot_pigmentation(
            pig_xy[take],
            ita_values[take],
            out / f"pca_pigmentation_{split}.png",
            f"Pigmentation latent PCA — {split}",
            pig_var,
        )

    print(f"Saved PCA plots to {out}")


if __name__ == "__main__":
    main()