
#!/usr/bin/env python3
"""
Audit and optionally repair procedural texture artifacts in BioSkin datasets.

Default: audit only. No dataset images are modified.

Workflow:
  1. Audit every metadata row with label=1 and texture_applied=1.
  2. Flag suspicious chromaticity changes, blue/cyan artifacts, or
     modifications outside the lesion mask.
  3. Reconstruct the deterministic continuous lesion field.
  4. Regenerate the SAME procedural texture geometry, but apply it
     using headroom-limited multiplicative modulation in linear BGR.
  5. Save a comparison gallery and CSV report.
  6. Optionally replace only flagged images that pass revalidation.

Requires:
  numpy, opencv-python, pillow

No BioSkin model, GPU, torch, or parameter NPZ files required.

IMPORTANT:
  - Do not run --apply while synthetic_erythema.py is writing images.
  - Metadata and checkpoint JSON files are never modified.
  - Texture-dependent metadata measurements may become stale after repair.
  - Run this first without --apply and visually review the gallery.
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


PATTERNS = (
    "scaly", "flaky", "cracked",
    "peeling", "rough", "lichenified"
)

ALIASES = {
    "fine_scale": "scaly",
    "linear": "lichenified",
    "mottled": "rough",
}


# ------------------------------------------------------------
# Original deterministic generator helpers
# ------------------------------------------------------------

def stable_token(seed, key):
    return hashlib.sha256(
        f"{seed}\0{key}".encode()
    ).hexdigest()


def source_key_from_output(row):
    return "\0".join(
        row.get(k, "")
        for k in (
            "split", "patient_id", "set_id", "source_image"
        )
    )


def correlated_noise(rng, shape, sigma):
    noise = rng.normal(size=shape).astype(np.float32)
    noise = cv2.GaussianBlur(
        noise, (0, 0), max(float(sigma), 0.4)
    )
    return (
        (noise - noise.mean())
        / max(float(noise.std()), 1e-6)
    )


def smooth_support(field, taper_px=None):
    mask = field > 0

    distance = cv2.distanceTransform(
        np.pad(mask.astype(np.uint8), 1),
        cv2.DIST_L2,
        5
    )[1:-1, 1:-1]

    width = (
        0.06 * min(field.shape)
        if taper_px is None
        else float(taper_px) * min(field.shape) / 256.0
    )

    t = np.clip(
        distance / max(3.0, width), 0, 1
    )

    return (
        t ** 3 * (10 - 15 * t + 6 * t ** 2)
    ).astype(np.float32)


def lesion_field(
    shape, rng, mode, radius_range, taper_px=24.0
):
    """Original lesion_field() geometry and RNG sequence."""
    h, w = shape
    scale = min(h, w)

    yy, xx = (
        np.mgrid[:h, :w].astype(np.float64) / scale
    )

    envelope = np.zeros(shape, dtype=np.float64)

    for _ in range(int(rng.integers(1, 4))):
        cx = rng.uniform(0.15, 0.85) * w / scale
        cy = rng.uniform(0.15, 0.85) * h / scale

        radius = rng.uniform(*radius_range)
        aspect = rng.uniform(0.55, 1.45)
        angle = rng.uniform(0, 2 * np.pi)

        dx, dy = xx - cx, yy - cy

        u = (
            np.cos(angle) * dx + np.sin(angle) * dy
        ) / radius

        v = (
            -np.sin(angle) * dx + np.cos(angle) * dy
        ) / (radius * aspect)

        phi = np.arctan2(v, u)
        boundary = np.ones(shape)

        for harmonic, amplitude in (
            (2, 0.16), (3, 0.10), (5, 0.05)
        ):
            boundary += (
                rng.uniform(0.5, 1)
                * amplitude
                * np.sin(
                    harmonic * phi
                    + rng.uniform(0, 2 * np.pi)
                )
            )

        rho2 = (u * u + v * v) / boundary ** 2
        inside = rho2 < 1

        bump = np.zeros(shape)
        bump[inside] = np.exp(
            1 - 1 / (1 - rho2[inside])
        )

        envelope = (
            1 - (1 - envelope) * (1 - bump)
        )

    centers = np.argwhere(
        envelope > 0.15 * envelope.max()
    )

    if not len(centers):
        raise ValueError("Empty lesion geometry")

    count = int(
        rng.integers(35, 81)
        if mode == "speckled"
        else rng.integers(1, 5)
    )

    sigma_range = (
        (0.008, 0.035)
        if mode == "speckled"
        else (0.04, 0.12)
    )

    texture = np.zeros(shape)

    for _ in range(count):
        cy, cx = centers[
            int(rng.integers(len(centers)))
        ] / scale

        sigma = rng.uniform(*sigma_range)
        aspect = rng.uniform(0.6, 1.6)
        angle = rng.uniform(0, 2 * np.pi)

        dx, dy = xx - cx, yy - cy

        u = (
            np.cos(angle) * dx
            + np.sin(angle) * dy
        ) / sigma

        v = (
            -np.sin(angle) * dx
            + np.cos(angle) * dy
        ) / (sigma * aspect)

        texture += (
            rng.uniform(0.3, 1)
            * np.exp(-0.5 * (u * u + v * v))
        )

    texture /= texture.max()

    field = envelope * (
        0.08 + 0.92 * texture
    )

    field = (
        field / field.max()
    ).astype(np.float32)

    field *= smooth_support(
        field, taper_px=taper_px
    )

    return field, field > 0


def texture_rng(seed, source_key):
    token = stable_token(
        seed, source_key + "\0texture"
    )
    return np.random.default_rng(
        int(token[:16], 16)
    )


# ------------------------------------------------------------
# Original procedural texture geometry
# ------------------------------------------------------------

def texture_relief(field, kind, rng):
    """Reproduce original texture_residual() relief RNG."""
    kind = ALIASES.get(kind, kind)

    if kind not in PATTERNS:
        raise ValueError(f"Unknown texture: {kind}")

    h, w = field.shape
    scale = min(h, w) / 256.0

    yy, xx = np.mgrid[:h, :w].astype(np.float32)

    coarse = correlated_noise(
        rng, (h, w), 15 * scale
    )
    medium = correlated_noise(
        rng, (h, w), 4 * scale
    )
    fine = correlated_noise(
        rng, (h, w), 0.8 * scale
    )

    spacing = {
        "scaly": 10,
        "flaky": 19,
        "cracked": 24,
        "peeling": 34,
        "rough": 15,
        "lichenified": 20,
    }[kind] * scale

    ux = xx + 3 * scale * correlated_noise(
        rng, (h, w), 10 * scale
    )
    uy = yy + 3 * scale * correlated_noise(
        rng, (h, w), 10 * scale
    )

    nearest = np.full((h, w), np.inf)
    second = nearest.copy()
    cell_value = np.zeros((h, w))

    for cy in np.arange(
        -spacing, h + spacing, spacing
    ):
        for cx in np.arange(
            -spacing, w + spacing, spacing
        ):
            px = (
                cx
                + rng.uniform(-0.4, 0.4)
                * spacing
            )
            py = (
                cy
                + rng.uniform(-0.4, 0.4)
                * spacing
            )

            d = (
                (ux - px) ** 2
                + (uy - py) ** 2
            )

            closer = d < nearest

            second = np.where(
                closer,
                nearest,
                np.minimum(second, d)
            )

            nearest = np.minimum(nearest, d)

            cell_value = np.where(
                closer,
                rng.uniform(0, 1),
                cell_value
            )

    gap = (
        np.sqrt(second)
        - np.sqrt(nearest)
    ).astype(np.float32)

    fissures = np.exp(
        -(gap / max(0.65 * scale, 0.4)) ** 2
    )

    plates = np.tanh(
        gap / max(2 * scale, 0.5)
    )

    patchiness = (
        0.5
        + 0.5 * np.tanh(
            0.8 * coarse + 0.3 * medium
        )
    )

    angle = rng.uniform(0, np.pi)

    u = (
        np.cos(angle) * ux
        + np.sin(angle) * uy
    ) / max(scale, 1e-6)

    v = (
        -np.sin(angle) * ux
        + np.cos(angle) * uy
    ) / max(scale, 1e-6)

    furrows = np.exp(
        -(
            np.sin(u * 0.43 + 0.5 * medium)
            / 0.2
        ) ** 2
    )

    cross = np.exp(
        -(
            np.sin(v * 0.32 + 0.4 * coarse)
            / 0.22
        ) ** 2
    )

    if kind == "scaly":
        height = (
            plates
            * (0.35 + 0.65 * cell_value)
            * patchiness
        )
        relief = (
            0.65 * height
            - 0.25 * fissures
            + 0.06 * fine
        )

    elif kind == "flaky":
        height = (
            plates
            * (
                0.5
                + 0.5 * np.tanh(
                    (cell_value - 0.45) * 9
                )
            )
            * patchiness
        )
        relief = (
            0.9 * height
            - 0.18 * fissures
            + 0.05 * fine
        )

    elif kind == "peeling":
        height = (
            plates
            * (
                0.5
                + 0.5 * np.tanh(
                    2 * coarse + cell_value
                )
            )
        )
        curl = np.exp(
            -(
                (gap - 2.5 * scale)
                / max(1.2 * scale, 0.5)
            ) ** 2
        )
        relief = (
            0.5 * height
            + 0.5 * curl * patchiness
            - 0.4 * fissures
        )

    elif kind == "cracked":
        height = (
            plates * (0.6 + 0.15 * medium)
        )
        relief = (
            -0.8 * fissures
            + 0.15 * plates
            + 0.08 * medium
        )

    elif kind == "lichenified":
        height = (
            (1 - furrows)
            * (1 - cross)
        )
        relief = (
            0.3 * height
            - 0.5 * furrows
            - 0.35 * cross
            + 0.07 * medium
        )

    else:
        height = (
            0.3 * medium
            + 0.12 * fine
            + 0.1 * coarse
        )
        relief = (
            0.2 * np.tanh(medium)
            + 0.12 * np.tanh(fine)
        )

    gy, gx = np.gradient(
        cv2.GaussianBlur(
            height.astype(np.float32),
            (0, 0),
            max(0.5, 0.6 * scale)
        )
    )

    shading = np.tanh(
        3 * scale * (
            0.8 * gx - 0.6 * gy
        )
    )

    relief = np.clip(
        relief + 0.5 * shading,
        -1, 1
    )

    return relief.astype(np.float32)


# ------------------------------------------------------------
# Color conversions
# ------------------------------------------------------------

def srgb_to_linear(x):
    x = np.asarray(x, dtype=np.float64)

    return np.where(
        x <= 0.04045,
        x / 12.92,
        ((x + 0.055) / 1.055) ** 2.4
    )


def linear_to_srgb(x):
    x = np.clip(
        np.asarray(x, dtype=np.float64),
        0, 1
    )

    return np.where(
        x <= 0.0031308,
        12.92 * x,
        1.055 * np.power(x, 1 / 2.4) - 0.055
    )


def read_bgr(path):
    image = cv2.imread(
        str(path), cv2.IMREAD_COLOR
    )

    if image is None:
        raise OSError(f"Cannot read: {path}")

    if image.shape[:2] != (256, 256):
        raise ValueError(
            f"Expected 256x256: {path}"
        )

    return image


def read_mask(path):
    mask = cv2.imread(
        str(path), cv2.IMREAD_GRAYSCALE
    )

    if mask is None:
        raise OSError(f"Cannot read mask: {path}")

    if mask.shape != (256, 256):
        raise ValueError(
            f"Expected 256x256 mask: {path}"
        )

    return mask > 127


# ------------------------------------------------------------
# Audit metrics
# ------------------------------------------------------------

def audit_image(final, vascular, mask):
    """
    Heuristic artifact detector.

    Uses relative changes from vascular to final, rather
    than judging skin tone from absolute RGB values.
    """
    a = final.astype(np.float32)
    b = vascular.astype(np.float32)

    delta = a - b

    inside = mask
    outside = ~mask

    # Channel-difference changes indicate hue distortion
    # rather than ordinary neutral texture shading.
    blue_shift = (
        (delta[..., 0] - delta[..., 2])
        > 22.0
    )

    # Strong blue/cyan dominance introduced by texture.
    blue_artifact = (
        (a[..., 0] > a[..., 2] + 20)
        & (a[..., 0] > a[..., 1] + 15)
        & blue_shift
    )

    cyan_artifact = (
        (a[..., 0] > a[..., 2] + 15)
        & (a[..., 1] > a[..., 2] + 15)
        & blue_shift
    )

    # Relative chromaticity distortion.
    af = a / np.maximum(
        a.sum(axis=2, keepdims=True), 1
    )
    bf = b / np.maximum(
        b.sum(axis=2, keepdims=True), 1
    )

    chroma_change = np.max(
        np.abs(af - bf), axis=2
    )

    # Large chromaticity changes are suspicious when
    # produced by an intended neutral surface texture.
    chroma_bad = chroma_change > 0.10

    # Hue differences using Lab a*/b* chromatic axes.
    lab_a = cv2.cvtColor(
        a / 255.0, cv2.COLOR_BGR2LAB
    )
    lab_b = cv2.cvtColor(
        b / 255.0, cv2.COLOR_BGR2LAB
    )

    lab_chroma_delta = np.sqrt(
        (lab_a[..., 1] - lab_b[..., 1]) ** 2
        + (lab_a[..., 2] - lab_b[..., 2]) ** 2
    )

    lab_bad = lab_chroma_delta > 15.0

    # Unexpected changes outside the saved lesion mask.
    outside_change = (
        np.any(np.abs(delta) > 1, axis=2)
        & outside
    )

    suspicious = (
        blue_artifact
        | cyan_artifact
        | chroma_bad
        | lab_bad
    ) & inside

    count = int(suspicious.sum())
    outside_count = int(outside_change.sum())

    return {
        "flagged": bool(
            count >= 2 or outside_count > 0
        ),
        "suspicious_pixels": count,
        "outside_changed_pixels": outside_count,
        "blue_pixels": int(
            (blue_artifact & inside).sum()
        ),
        "cyan_pixels": int(
            (cyan_artifact & inside).sum()
        ),
        "high_chroma_pixels": int(
            (chroma_bad & inside).sum()
        ),
        "high_lab_pixels": int(
            (lab_bad & inside).sum()
        ),
        "max_chroma_change": float(
            chroma_change[inside].max()
            if inside.any() else 0
        ),
        "max_lab_chroma_change": float(
            lab_chroma_delta[inside].max()
            if inside.any() else 0
        ),
        "max_channel_delta": float(
            np.abs(delta).max()
        ),
    }


# ------------------------------------------------------------
# Reconstruct original field and texture RNG
# ------------------------------------------------------------

def reconstruct_field(row, seed, radius, taper_px):
    key = source_key_from_output(row)
    token = stable_token(seed, key)

    if row.get("pair_id") != token[:20]:
        raise ValueError(
            "pair_id does not match source identity/seed"
        )

    rng = np.random.default_rng(
        int(token[:16], 16)
    )

    # Original generator samples the mode before lesion_field.
    mode = str(
        rng.choice(["speckled", "concentrated"])
    )

    field, support = lesion_field(
        (256, 256),
        rng,
        mode,
        radius,
        taper_px=taper_px
    )

    return field, support


def reconstruct_texture(row, field, seed):
    key = source_key_from_output(row)
    rng = texture_rng(seed, key)

    # Original sample_texture() draws the probability
    # decision, then draws the texture pattern.
    rng.random()

    # With --texture-pattern mixed, this draw occurred
    # even if the selected pattern is already in metadata.
    rng.choice(PATTERNS)

    kind = row["texture_pattern"]
    return texture_relief(field, kind, rng)


# ------------------------------------------------------------
# Safe multiplicative texture
# ------------------------------------------------------------

def make_repaired_texture(
    vascular_u8,
    field,
    relief,
    strength,
    modulation_factor=0.35,
    smooth_sigma=0.6,
):
    """
    Multiplicative luminance modulation in LINEAR BGR.

    A common multiplier across B/G/R preserves channel
    ratios and avoids independent-channel clipping.

    Only the texture application changes. The original
    field and texture relief are retained.
    """
    base_srgb = (
        vascular_u8.astype(np.float64) / 255.0
    )
    base = srgb_to_linear(base_srgb)

    scale = min(field.shape) / 256.0

    relief = cv2.GaussianBlur(
        relief.astype(np.float32),
        (0, 0),
        max(0.3, smooth_sigma * scale)
    )

    relief = np.clip(relief, -1.0, 1.0)

    envelope = (
        np.sqrt(field.astype(np.float64))
        * smooth_support(field)
    )

    modulation = (
        modulation_factor
        * strength
        * relief
        * envelope
    )

    # Only positive modulation needs upper headroom.
    # Negative modulation remains safely above zero.
    max_channel = base.max(axis=2)

    upper_factor = (
        1.0 / np.maximum(max_channel, 1e-12)
    )

    factor = 1.0 + modulation

    factor = np.where(
        modulation > 0,
        np.minimum(factor, upper_factor),
        factor
    )

    factor = np.maximum(factor, 0.0)

    # Preserve exact unmodified pixels outside support.
    factor[field == 0] = 1.0

    repaired_linear = (
        base * factor[..., None]
    )

    repaired_srgb = linear_to_srgb(
        repaired_linear
    )

    repaired_u8 = np.clip(
        np.rint(repaired_srgb * 255),
        0, 255
    ).astype(np.uint8)

    repaired_u8[field == 0] = (
        vascular_u8[field == 0]
    )

    return repaired_u8


# ------------------------------------------------------------
# Gallery
# ------------------------------------------------------------

def create_gallery(items, destination):
    if not items:
        return

    tile = 256
    header = 38

    canvas = Image.new(
        "RGB",
        (4 * tile, len(items) * (tile + header)),
        "white"
    )
    draw = ImageDraw.Draw(canvas)

    for i, item in enumerate(items):
        y = i * (tile + header)

        labels = (
            "Original textured",
            "Vascular only",
            "Proposed repair",
            "Lesion mask",
        )

        images = (
            item["original"],
            item["vascular"],
            item["repaired"],
            item["mask"],
        )

        for j, (label, arr) in enumerate(
            zip(labels, images)
        ):
            x = j * tile

            draw.text(
                (x + 7, y + 8),
                label,
                fill="black"
            )

            if arr.ndim == 2:
                rgb = np.repeat(
                    (arr.astype(np.uint8) * 255)[
                        ..., None
                    ],
                    3,
                    axis=2
                )
            else:
                rgb = cv2.cvtColor(
                    arr, cv2.COLOR_BGR2RGB
                )

            canvas.paste(
                Image.fromarray(rgb),
                (x, y + header)
            )

    destination.parent.mkdir(
        parents=True, exist_ok=True
    )
    canvas.save(destination)


# ------------------------------------------------------------
# Atomic replacement
# ------------------------------------------------------------

def replace_png(path, image):
    """
    Write complete PNG to a temporary file, then atomically
    replace the original.
    """
    fd, temporary = tempfile.mkstemp(
        suffix=".png",
        prefix=".texture_repair_",
        dir=str(path.parent)
    )
    os.close(fd)

    try:
        if not cv2.imwrite(temporary, image):
            raise OSError(
                f"Failed writing {temporary}"
            )

        os.replace(temporary, path)

    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description=__doc__
    )

    p.add_argument(
        "--metadata",
        required=True,
        type=Path
    )

    p.add_argument(
        "--seed",
        type=int,
        default=42
    )

    p.add_argument(
        "--radius",
        type=float,
        nargs=2,
        default=(0.2, 0.6)
    )

    p.add_argument(
        "--vascular-taper-px",
        type=float,
        default=24.0
    )

    p.add_argument(
        "--modulation-factor",
        type=float,
        default=0.35
    )

    p.add_argument(
        "--smooth-sigma",
        type=float,
        default=0.6
    )

    p.add_argument(
        "--gallery-count",
        type=int,
        default=24
    )

    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Audit only first N textured images; 0 means all"
    )

    p.add_argument(
        "--out",
        type=Path,
        help="Report/gallery directory; default dataset/texture_audit"
    )

    p.add_argument(
        "--apply",
        action="store_true",
        help="Overwrite only flagged images passing recheck"
    )

    a = p.parse_args()

    if not 0 <= a.modulation_factor <= 1:
        p.error("--modulation-factor must be in [0,1]")

    if a.smooth_sigma < 0:
        p.error("--smooth-sigma must be nonnegative")

    if a.gallery_count < 0 or a.limit < 0:
        p.error("--gallery-count and --limit must be >= 0")

    root = a.metadata.resolve().parent
    out = (
        a.out.resolve()
        if a.out
        else root / "texture_audit"
    )
    out.mkdir(parents=True, exist_ok=True)

    with a.metadata.open(
        newline="", encoding="utf-8-sig"
    ) as f:
        rows = list(csv.DictReader(f))

    selected = [
        row for row in rows
        if row.get("label") == "1"
        and row.get("texture_applied") == "1"
    ]

    if a.limit:
        selected = selected[:a.limit]

    print(
        f"Auditing {len(selected)} textured erythema images",
        flush=True
    )

    results = []
    gallery_items = []

    flagged = 0
    repaired_count = 0
    failed_recheck = 0
    errors = 0

    for i, row in enumerate(selected, 1):
        report = {
            "pair_id": row.get("pair_id", ""),
            "image": row.get("image", ""),
            "texture_pattern": row.get(
                "texture_pattern", ""
            ),
            "texture_strength": row.get(
                "texture_strength", ""
            ),
            "status": "",
            "error": "",
        }

        try:
            image_path = root / row["image"]
            vascular_path = (
                root / row["vascular_reference"]
            )
            mask_path = root / row["mask"]

            original = read_bgr(image_path)
            vascular = read_bgr(vascular_path)
            mask = read_mask(mask_path)

            before = audit_image(
                original, vascular, mask
            )

            report.update({
                "before_" + k: v
                for k, v in before.items()
            })

            if not before["flagged"]:
                report["status"] = "clean"
                results.append(report)
                continue

            flagged += 1

            field, support = reconstruct_field(
                row,
                a.seed,
                a.radius,
                a.vascular_taper_px
            )

            # Critical: verify geometry before changing data.
            if not np.array_equal(
                support, mask
            ):
                raise ValueError(
                    "Reconstructed lesion support does not "
                    "match saved mask; refusing repair"
                )

            relief = reconstruct_texture(
                row, field, a.seed
            )

            strength = float(
                row.get("texture_strength") or 0.6
            )

            repaired = make_repaired_texture(
                vascular,
                field,
                relief,
                strength,
                modulation_factor=a.modulation_factor,
                smooth_sigma=a.smooth_sigma
            )

            after = audit_image(
                repaired, vascular, mask
            )

            report.update({
                "after_" + k: v
                for k, v in after.items()
            })

            if len(gallery_items) < a.gallery_count:
                gallery_items.append({
                    "original": original,
                    "vascular": vascular,
                    "repaired": repaired,
                    "mask": mask,
                })

            if after["flagged"]:
                failed_recheck += 1
                report["status"] = "failed_recheck"

            elif a.apply:
                backup = (
                    out / "backups"
                    / row["image"]
                )
                backup.parent.mkdir(
                    parents=True, exist_ok=True
                )

                shutil.copy2(
                    image_path, backup
                )

                replace_png(
                    image_path, repaired
                )

                # Verify the file actually written.
                saved = read_bgr(image_path)

                final_check = audit_image(
                    saved, vascular, mask
                )

                if final_check["flagged"]:
                    shutil.copy2(
                        backup, image_path
                    )
                    failed_recheck += 1
                    report["status"] = (
                        "restored_after_failed_check"
                    )
                else:
                    repaired_count += 1
                    report["status"] = "repaired"

            else:
                report["status"] = "repair_preview_ready"

        except Exception as exc:
            errors += 1
            report["status"] = "error"
            report["error"] = str(exc)

        results.append(report)

        if i % 100 == 0:
            print(
                f"Examined {i}/{len(selected)}; "
                f"flagged={flagged}; "
                f"repaired={repaired_count}; "
                f"errors={errors}",
                flush=True
            )

    report_path = out / "texture_audit_report.csv"

    columns = list(dict.fromkeys(
        key
        for record in results
        for key in record
    ))

    with report_path.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=columns
        )
        writer.writeheader()
        writer.writerows(results)

    gallery_path = out / "flagged_gallery.png"

    create_gallery(
        gallery_items,
        gallery_path
    )

    print("\nAudit complete")
    print(f"Examined: {len(selected)}")
    print(f"Flagged: {flagged}")
    print(f"Repairs applied: {repaired_count}")
    print(f"Failed recheck: {failed_recheck}")
    print(f"Errors: {errors}")
    print(f"Report: {report_path}")

    if gallery_items:
        print(f"Gallery: {gallery_path}")

    if not a.apply:
        print(
            "\nDRY RUN: no dataset images were modified."
        )


if __name__ == "__main__":
    main()
