
#!/usr/bin/env python3
"""Try4: disease removal, disease swapping, pigmentation swapping,
texture swapping.

The texture swap reuses each row's pigmentation donor, so the two
swaps of the same donor can be compared directly.

The disease-removal figure includes a mean healthy-tone reference
from all eligible healthy patches of the same patient and body region.

The reference is for interpretation only. The baseline B(T,P) is
generated from the target's own latents, without the disease residual.

Works off the output directory of inference/vae_inference.py: rows come
from its manifest.csv, latents (skin/pig/mu) from its latents/*.npz, and
the checkpoint/model script/data root from its config.json. The model is
only used to DECODE (original and swapped latents).
"""

import argparse
import csv
import importlib.util
import inspect
import json
import random
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF


# ============================================================
# Model loading
# ============================================================

def load_model(path, ckpt_path, device):
    spec = importlib.util.spec_from_file_location(
        "try_model", str(Path(path).resolve())
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load model script: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    ckpt = torch.load(
        ckpt_path, map_location="cpu", weights_only=False
    )
    cfg = ckpt.get("args", {})
    if not isinstance(cfg, dict):
        cfg = vars(cfg)

    # Every recorded training arg the Model constructor takes, by name, so new
    # architecture args (e.g. try8's tex_context) are not silently dropped.
    params = inspect.signature(module.Model.__init__).parameters
    kwargs = {
        n: cfg[n] for n, prm in params.items()
        if n != "self" and n in cfg
        and prm.kind in (prm.POSITIONAL_OR_KEYWORD, prm.KEYWORD_ONLY)
    }
    model = module.Model(**kwargs).to(device)

    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    return model, cfg, ckpt.get("epoch")


# ============================================================
# Metadata and sampling
# ============================================================

def read_rows(inference_dir, split):
    with (inference_dir / "manifest.csv").open(newline="") as f:
        return [
            r for r in csv.DictReader(f)
            if r["split"] == split
            and r["label"] in ("0", "1")
            and r["status"] in ("generated", "reused")
        ]


def load_latents(selected, inference_dir, device):
    """Stack saved skin / pig / mu latents for the selected manifest rows."""
    arrays = [np.load(inference_dir / r["latent_output"]) for r in selected]
    return tuple(
        torch.from_numpy(np.stack([a[k] for a in arrays])).to(device)
        for k in ("skin", "pig", "mu")
    )


def build_healthy_index(rows):
    index = defaultdict(list)

    for r in rows:
        if r["label"] == "0":
            key = (r["patient_id"], r["set_id"])
            index[key].append(r)

    return index


def eligible_healthy_refs(target, healthy_index):
    key = (target["patient_id"], target["set_id"])

    return [
        r for r in healthy_index.get(key, [])
        if r["image"] != target["image"]
    ]


def choose_targets_with_healthy_refs(rows, n, seed):
    """
    Select approximately half healthy and half diseased targets.

    Every target must have at least one OTHER healthy patch
    from the same patient and body region.

    All eligible healthy patches are retained for calculating
    the mean healthy-tone reference.

    Sampling is deterministic for a given seed.
    """
    rng = random.Random(seed)
    healthy_index = build_healthy_index(rows)

    healthy_candidates = []
    disease_candidates = []

    for r in rows:
        refs = eligible_healthy_refs(r, healthy_index)

        if not refs:
            continue

        if r["label"] == "0":
            healthy_candidates.append(r)
        else:
            disease_candidates.append(r)

    rng.shuffle(healthy_candidates)
    rng.shuffle(disease_candidates)

    nh = n // 2
    nd = n - nh

    if len(healthy_candidates) < nh:
        raise ValueError(
            f"Need {nh} healthy targets with references, "
            f"but only {len(healthy_candidates)} are available."
        )

    if len(disease_candidates) < nd:
        raise ValueError(
            f"Need {nd} diseased targets with references, "
            f"but only {len(disease_candidates)} are available."
        )

    targets = (
        healthy_candidates[:nh]
        + disease_candidates[:nd]
    )

    references = [
        eligible_healthy_refs(r, healthy_index)
        for r in targets
    ]

    print(
        f"Selected {len(targets)} targets: "
        f"{nh} healthy, {nd} diseased."
    )

    for i, (target, refs) in enumerate(
        zip(targets, references), start=1
    ):
        print(
            f"  #{i}: {target['image']} "
            f"| healthy references={len(refs)}"
        )

    return targets, references


def choose_donors(rows, targets, seed, kind):
    rng = random.Random(seed)

    label = "1" if kind == "disease" else "0"
    pool = [r for r in rows if r["label"] == label]
    donors = []

    for target in targets:
        options = [
            r for r in pool
            if r["image"] != target["image"]
        ]

        if kind == "disease":
            same = [
                r for r in options
                if r["patient_id"] == target["patient_id"]
                and r["set_id"] == target["set_id"]
            ]
            if same:
                options = same
        else:
            different = [
                r for r in options
                if r["patient_id"] != target["patient_id"]
            ]
            if different:
                options = different

        if not options:
            raise ValueError(
                f"No eligible {kind} donor for "
                f"{target['image']}"
            )

        donors.append(rng.choice(options))

    return donors


# ============================================================
# Image utilities
# ============================================================

def load_image(row, root, size):
    with Image.open(root / row["image"]) as im:
        return TF.to_tensor(
            TF.resize(im.convert("RGB"), [size, size])
        )


def load_mask(row, root, size):
    name = (row.get("mask") or "").strip()

    if not name or not (root / name).is_file():
        return None

    with Image.open(root / name) as im:
        return np.asarray(
            im.convert("L").resize(
                (size, size),
                Image.Resampling.NEAREST
            )
        ) > 0


def rgb(t):
    return (
        t.detach()
        .cpu()
        .permute(1, 2, 0)
        .clamp(0, 1)
        .numpy()
    )


def mean_healthy_tone(refs, root, size):
    """
    Mean RGB color across all eligible healthy reference patches.

    Each healthy patch contributes equally through its spatial
    mean RGB color.

    Returns:
        swatch: (3, size, size)
        mean_color: (3,)
    """
    colors = []

    for r in refs:
        img = load_image(r, root, size)
        colors.append(img.mean(dim=(1, 2)))

    if not colors:
        raise ValueError("No healthy references provided.")

    mean_color = torch.stack(colors).mean(dim=0)

    swatch = mean_color[:, None, None].expand(
        3, size, size
    ).clone()

    return swatch, mean_color


# ============================================================
# Visualization
# ============================================================

def plot_grid(
    columns,
    targets,
    donors,
    masks,
    path,
    title,
    separators=(),
    target_col=0,
    reference_counts=None,
):
    n = len(targets)
    ncols = len(columns)

    if ncols == 0:
        raise ValueError("No visualization columns provided.")

    for boundary in separators:
        if not 0 <= boundary < ncols - 1:
            raise ValueError(
                f"Invalid separator {boundary} for "
                f"{ncols} columns."
            )

    fig, axes = plt.subplots(
        n,
        ncols,
        figsize=(2.8 * ncols, 3.25 * n + 1.5),
        squeeze=False,
        facecolor="white",
    )

    fig.subplots_adjust(
        left=.025,
        right=.985,
        top=.91,
        bottom=.06,
        wspace=.20,
        hspace=.48,
    )

    diffs = [
        values
        for _, values, typ in columns
        if typ == "diff"
    ]

    vmax = max(
        [float(np.max(v)) for v in diffs] + [1e-6]
    )

    last_diff = None

    for i in range(n):
        for j, (heading, values, typ) in enumerate(columns):
            ax = axes[i, j]

            if typ == "rgb":
                ax.imshow(rgb(values[i]))

            elif typ == "mask":
                ax.imshow(
                    values[i],
                    cmap="magma",
                    vmin=0,
                    vmax=1,
                )

            elif typ == "diff":
                last_diff = ax.imshow(
                    values[i],
                    cmap="inferno",
                    vmin=0,
                    vmax=vmax,
                )

            else:
                raise ValueError(
                    f"Unknown visualization type: {typ}"
                )

            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("#bbbbbb")
                spine.set_linewidth(.6)

            if i == 0:
                ax.set_title(
                    heading,
                    fontsize=9,
                    fontweight="bold",
                    pad=32,
                )

            # Target label and erythema outline appear only
            # on the actual target image, never the reference.
            if j == target_col:
                state = (
                    "DISEASE"
                    if targets[i]["label"] == "1"
                    else "HEALTHY"
                )

                ax.annotate(
                    f"#{i + 1} {state}",
                    xy=(.5, 1.035),
                    xycoords="axes fraction",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                    color=(
                        "#aa2525"
                        if state == "DISEASE"
                        else "#20649c"
                    ),
                    annotation_clip=False,
                )

                if (
                    masks[i] is not None
                    and masks[i].any()
                ):
                    ax.contour(
                        masks[i].astype(float),
                        levels=[.5],
                        colors=["yellow"],
                        linewidths=1.2,
                    )

            # Reference count is displayed on the tone swatch.
            if (
                reference_counts is not None
                and j == 0
            ):
                ax.annotate(
                    f"Mean of {reference_counts[i]} healthy patches",
                    xy=(.5, 1.035),
                    xycoords="axes fraction",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color="#20649c",
                    annotation_clip=False,
                )

            if (
                donors is not None
                and "Donor original" in heading
            ):
                state = (
                    "DISEASE"
                    if donors[i]["label"] == "1"
                    else "HEALTHY"
                )

                ax.annotate(
                    f"Donor: {state}",
                    xy=(.5, 1.035),
                    xycoords="axes fraction",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                    annotation_clip=False,
                )

    bottom = min(
        ax.get_position().y0 for ax in axes[-1]
    )
    top = max(
        ax.get_position().y1 for ax in axes[0]
    )

    for boundary in separators:
        left = axes[0, boundary].get_position().x1
        right = axes[0, boundary + 1].get_position().x0
        xpos = (left + right) / 2

        fig.add_artist(
            plt.Line2D(
                [xpos, xpos],
                [bottom, top],
                transform=fig.transFigure,
                linewidth=3,
                color="#222222",
            )
        )

    fig.suptitle(title, fontsize=13, y=.99)

    if last_diff is not None:
        cb = fig.colorbar(
            last_diff,
            ax=axes.ravel().tolist(),
            orientation="horizontal",
            fraction=.01,
            pad=.035,
        )
        cb.set_label("Mean absolute RGB change [0,1]")

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        path,
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)

    print("Saved", path)


# ============================================================
# Main
# ============================================================

def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--inference_dir", required=True,
        help="output directory of inference/vae_inference.py",
    )
    p.add_argument(
        "--out", default=None,
        help="default: <inference_dir>/swaps",
    )
    p.add_argument(
        "--device", choices=["auto", "cpu", "cuda"], default="auto",
    )
    p.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="test",
    )
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)

    a = p.parse_args()

    inference_dir = Path(a.inference_dir)
    inf_cfg = json.loads((inference_dir / "config.json").read_text())
    root = Path(inf_cfg["data_root"])
    out = Path(a.out) if a.out else inference_dir / "swaps"
    out.mkdir(parents=True, exist_ok=True)

    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(a.device)

    model, cfg, epoch = load_model(
        inf_cfg["model_script"],
        inf_cfg["ckpt"],
        device,
    )

    rows = read_rows(inference_dir, a.split)

    targets, healthy_refs = (
        choose_targets_with_healthy_refs(
            rows,
            a.n,
            a.seed,
        )
    )

    disease_donors = choose_donors(
        rows,
        targets,
        a.seed + 1,
        "disease",
    )

    pig_donors = choose_donors(
        rows,
        targets,
        a.seed + 2,
        "pig",
    )

    def stack(selected):
        return torch.stack([
            load_image(r, root, model.size)
            for r in selected
        ]).to(device)

    # --------------------------------------------------------
    # Mean healthy tone references
    # --------------------------------------------------------

    healthy_swatches = []
    healthy_colors = []

    for refs in healthy_refs:
        swatch, color = mean_healthy_tone(
            refs,
            root,
            model.size,
        )

        healthy_swatches.append(swatch)
        healthy_colors.append(color)

    hx = torch.stack(
        healthy_swatches
    ).to(device)

    healthy_colors = torch.stack(
        healthy_colors
    ).cpu().numpy()

    x = stack(targets)
    dx = stack(disease_donors)
    px = stack(pig_donors)

    masks = [
        load_mask(r, root, model.size)
        for r in targets
    ]

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    # Latents come from the saved inference run (no re-encoding).
    t, pig, mu = load_latents(targets, inference_dir, device)
    dt, dp, dz = load_latents(disease_donors, inference_dir, device)
    pt, pp, pz = load_latents(pig_donors, inference_dir, device)

    with torch.inference_mode():
        # Full reconstruction and baseline.
        # Baseline = skin features without disease FiLM.
        recon, base = model.decode(
            t,
            pig,
            mu,
            return_parts=True,
        )[:2]

        # Disease donor.
        donor_recon, donor_base = model.decode(
            dt,
            dp,
            dz,
            return_parts=True,
        )[:2]

        # Disease swap.
        swapped_d, _ = model.decode(
            t,
            pig,
            dz,
            return_parts=True,
        )[:2]

        # Pigmentation swap.
        swapped_p, _ = model.decode(
            t,
            pp,
            mu,
            return_parts=True,
        )[:2]

        # Texture swap (same donor as the pigmentation swap).
        # Donor texture map, recipient pigmentation and disease code.
        swapped_t, _ = model.decode(
            pt,
            pig,
            mu,
            return_parts=True,
        )[:2]

        effect = (
            (recon - base)
            .abs()
            .mean(1)
            .cpu()
            .numpy()
        )

        donor_effect = (
            (donor_recon - donor_base)
            .abs()
            .mean(1)
            .cpu()
            .numpy()
        )

        swap_effect = (
            (swapped_d - base)
            .abs()
            .mean(1)
            .cpu()
            .numpy()
        )

        pig_effect = (
            (swapped_p - recon)
            .abs()
            .mean(1)
            .cpu()
            .numpy()
        )

        tex_effect = (
            (swapped_t - recon)
            .abs()
            .mean(1)
            .cpu()
            .numpy()
        )

        mae = (
            (recon - x)
            .abs()
            .flatten(1)
            .mean(1)
            .cpu()
            .numpy()
        )

        psnr = (
            -10 * torch.log10(
                (recon - x)
                .square()
                .flatten(1)
                .mean(1)
                .clamp_min(1e-10)
            )
        ).cpu().numpy()

    title = (
        f"{a.split.upper()} | epoch {epoch} | "
        "Disease removal = no disease FiLM"
    )

    # ========================================================
    # Figure 1: Disease FiLM removal
    # Five columns; no gate.
    # ========================================================

    plot_grid(
        [
            ("Mean healthy tone", hx, "rgb"),
            ("Input patch", x, "rgb"),
            ("Normal reconstruction", recon, "rgb"),
            ("Baseline (no disease)", base, "rgb"),
            ("|Disease FiLM effect|", effect, "diff"),
        ],
        targets,
        None,
        masks,
        out / f"{a.split}_disease_removal.png",
        title,
        separators=(3,),
        target_col=1,
        reference_counts=[
            len(refs) for refs in healthy_refs
        ],
    )

    # ========================================================
    # Figure 2: Disease swapping
    # Six columns.
    # ========================================================

    plot_grid(
        [
            ("Recipient original", x, "rgb"),
            ("Recipient reconstruction", recon, "rgb"),
            ("Donor original", dx, "rgb"),
            ("Donor disease effect", donor_effect, "diff"),
            ("Swapped disease", swapped_d, "rgb"),
            ("|Swap - baseline|", swap_effect, "diff"),
        ],
        targets,
        disease_donors,
        masks,
        out / f"{a.split}_disease_swap.png",
        title,
        separators=(1, 3),
    )

    # ========================================================
    # Figure 3: Pigmentation swapping
    # Five columns.
    # ========================================================

    plot_grid(
        [
            ("Recipient original", x, "rgb"),
            ("Recipient reconstruction", recon, "rgb"),
            ("Donor original", px, "rgb"),
            ("Swapped pigmentation", swapped_p, "rgb"),
            ("|Pig swap - recon|", pig_effect, "diff"),
        ],
        targets,
        pig_donors,
        masks,
        out / f"{a.split}_pigmentation_swap.png",
        title,
        separators=(1, 2),
    )

    # ========================================================
    # Figure 4: Texture swapping
    # Five columns. Donor = pigmentation donor of the same row.
    # ========================================================

    plot_grid(
        [
            ("Recipient original", x, "rgb"),
            ("Recipient reconstruction", recon, "rgb"),
            ("Donor original", px, "rgb"),
            ("Swapped texture", swapped_t, "rgb"),
            ("|Tex swap - recon|", tex_effect, "diff"),
        ],
        targets,
        pig_donors,
        masks,
        out / f"{a.split}_texture_swap.png",
        title,
        separators=(1, 2),
    )

    # ========================================================
    # Per-patch CSV
    # ========================================================

    fields = [
        "row",
        "image",
        "label",
        "patient_id",
        "set_id",
        "healthy_reference_count",
        "healthy_reference_images",
        "healthy_mean_r",
        "healthy_mean_g",
        "healthy_mean_b",
        "disease_donor",
        "pigmentation_donor",
        "reconstruction_mae",
        "reconstruction_psnr",
        "disease_effect_mae",
        "disease_swap_effect_mae",
        "pigmentation_swap_mae",
        "texture_donor",
        "texture_swap_mae",
    ]

    with (
        out / f"{a.split}_swaps_metrics.csv"
    ).open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )
        writer.writeheader()

        for i, r in enumerate(targets):
            writer.writerow({
                "row": i + 1,
                "image": r["image"],
                "label": r["label"],
                "patient_id": r["patient_id"],
                "set_id": r["set_id"],
                "healthy_reference_count": len(
                    healthy_refs[i]
                ),
                "healthy_reference_images": "|".join(
                    ref["image"]
                    for ref in healthy_refs[i]
                ),
                "healthy_mean_r": float(
                    healthy_colors[i, 0]
                ),
                "healthy_mean_g": float(
                    healthy_colors[i, 1]
                ),
                "healthy_mean_b": float(
                    healthy_colors[i, 2]
                ),
                "disease_donor": disease_donors[i]["image"],
                "pigmentation_donor": pig_donors[i]["image"],
                "reconstruction_mae": float(mae[i]),
                "reconstruction_psnr": float(psnr[i]),
                "disease_effect_mae": float(
                    effect[i].mean()
                ),
                "disease_swap_effect_mae": float(
                    swap_effect[i].mean()
                ),
                "pigmentation_swap_mae": float(
                    pig_effect[i].mean()
                ),
                "texture_donor": pig_donors[i]["image"],
                "texture_swap_mae": float(
                    tex_effect[i].mean()
                ),
            })

    # ========================================================
    # JSON summary
    # ========================================================

    summary = {
        "inference_dir": str(inference_dir),
        "checkpoint": inf_cfg["ckpt"],
        "epoch": epoch,
        "split": a.split,
        "seed": a.seed,
        "n": len(targets),
        "mean_psnr": float(psnr.mean()),
        "mean_disease_effect": float(effect.mean()),
        "mean_pigmentation_effect": float(
            pig_effect.mean()
        ),
        "mean_texture_effect": float(
            tex_effect.mean()
        ),
        "mean_healthy_reference_count": float(
            np.mean([
                len(refs) for refs in healthy_refs
            ])
        ),
        "note": (
            "Healthy-tone swatches are computed from all "
            "eligible healthy patches in the same patient "
            "and body region. They are visualization references "
            "only. Baseline B(T,P) is generated from the "
            "target's own latents with the disease residual "
            "removed, not by setting z=0. The texture swap "
            "uses the same donor as the pigmentation swap: "
            "decode(donor T, recipient P, recipient mu)."
        ),
    }

    (
        out / f"{a.split}_swaps_summary.json"
    ).write_text(
        json.dumps(summary, indent=2)
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()