#!/usr/bin/env python3
"""Paired spectral BioSkin reconstructions for 256x256 Hands skin patches.

See SYNTHETIC_ERYTHEMA.md for physiology, assumptions, schema, and examples.
Haemoglobin and oxygenation interventions use BioSkin physical coordinates.
Optional procedural surface textures are separate additive linear-BGR residuals.
The healthy reference is always the unmodified spectral reconstruction.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import multiprocessing as mp
from collections import defaultdict
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import sys

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps


BASE_COLUMNS = [
    "set_id", "image", "label", "mask", "patient_id", "body_region",
    "source_photo", "source_mask", "patch_x", "patch_y", "split",
    "has_annotation", "erythema_fraction", "skin_fraction", "ita", "ita_valid",
    "healthy_reference", "pair_id", "source_image", "parameters",
    "synthetic_intervention", "visible_erythema_proxy", "intervention_effective",
]

TEXTURE_PATTERNS = ("scaly", "flaky", "cracked", "peeling", "rough", "lichenified")
TEXTURE_ALIASES = {"fine_scale": "scaly", "linear": "lichenified", "mottled": "rough"}


def correlated_noise(rng, shape, sigma):
    noise = rng.normal(size=shape).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), max(float(sigma), 0.4))
    return (noise - noise.mean()) / max(float(noise.std()), 1e-6)


def smooth_support(field, taper_px=None):
    """Broad C2 taper within existing support; never expands the lesion mask."""
    mask = field > 0
    # Padding also gently fades lesions that intersect an image edge.
    distance = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    width = 0.06 * min(field.shape) if taper_px is None else float(taper_px) * min(field.shape) / 256.0
    t = np.clip(distance / max(3.0, width), 0, 1)
    return (t ** 3 * (10 - 15 * t + 6 * t ** 2)).astype(np.float32)


def texture_residual(vascular, field, kind, rng, strength):
    """Shared gallery/training texture: signed additive *linear BGR* residual.

    Random geometry and strength do not depend on ITA, image color, or skin tone.
    Warped cellular plates, folds and intersecting furrows provide correlated
    surface relief; this is a procedural appearance model, not disease physics.
    Returns clipped image, realized residual, and requested residual.
    """
    kind = TEXTURE_ALIASES.get(kind, kind)
    require(kind in TEXTURE_PATTERNS, f"Unknown texture: {kind}")
    check_unit(vascular, "Vascular texture input")
    check_unit(field, "Texture field")
    require(np.isfinite(strength) and 0 <= strength <= 1, "Texture strength must be in [0,1]")
    h, w = field.shape
    scale = min(h, w) / 256.0
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    coarse = correlated_noise(rng, (h, w), 15 * scale)
    medium = correlated_noise(rng, (h, w), 4 * scale)
    fine = correlated_noise(rng, (h, w), 0.8 * scale)
    # Warped Voronoi cells form irregular plates and connected fissures.
    spacing = {"scaly": 10, "flaky": 19, "cracked": 24, "peeling": 34,
               "rough": 15, "lichenified": 20}[kind] * scale
    ux = xx + 3 * scale * correlated_noise(rng, (h, w), 10 * scale)
    uy = yy + 3 * scale * correlated_noise(rng, (h, w), 10 * scale)
    nearest = np.full((h, w), np.inf)
    second = nearest.copy()
    cell_value = np.zeros((h, w))
    for cy in np.arange(-spacing, h + spacing, spacing):
        for cx in np.arange(-spacing, w + spacing, spacing):
            px, py = cx + rng.uniform(-0.4, 0.4) * spacing, cy + rng.uniform(-0.4, 0.4) * spacing
            d = (ux - px) ** 2 + (uy - py) ** 2
            closer = d < nearest
            second = np.where(closer, nearest, np.minimum(second, d))
            nearest = np.minimum(nearest, d)
            cell_value = np.where(closer, rng.uniform(0, 1), cell_value)
    gap = (np.sqrt(second) - np.sqrt(nearest)).astype(np.float32)
    fissures = np.exp(-(gap / max(0.65 * scale, 0.4)) ** 2)
    plates = np.tanh(gap / max(2 * scale, 0.5))
    patchiness = 0.5 + 0.5 * np.tanh(0.8 * coarse + 0.3 * medium)
    angle = rng.uniform(0, np.pi)
    u = (np.cos(angle) * ux + np.sin(angle) * uy) / max(scale, 1e-6)
    v = (-np.sin(angle) * ux + np.cos(angle) * uy) / max(scale, 1e-6)
    furrows = np.exp(-((np.sin(u * 0.43 + 0.5 * medium)) / 0.2) ** 2)
    cross = np.exp(-((np.sin(v * 0.32 + 0.4 * coarse)) / 0.22) ** 2)
    if kind == "scaly":
        height = plates * (0.35 + 0.65 * cell_value) * patchiness
        relief = 0.65 * height - 0.25 * fissures + 0.06 * fine
    elif kind == "flaky":
        height = plates * (0.5 + 0.5 * np.tanh((cell_value - 0.45) * 9)) * patchiness
        relief = 0.9 * height - 0.18 * fissures + 0.05 * fine
    elif kind == "peeling":
        height = plates * (0.5 + 0.5 * np.tanh(2 * coarse + cell_value))
        curl = np.exp(-((gap - 2.5 * scale) / max(1.2 * scale, 0.5)) ** 2)
        relief = 0.5 * height + 0.5 * curl * patchiness - 0.4 * fissures
    elif kind == "cracked":
        height = plates * (0.6 + 0.15 * medium)
        relief = -0.8 * fissures + 0.15 * plates + 0.08 * medium
    elif kind == "lichenified":
        height = (1 - furrows) * (1 - cross)
        relief = 0.3 * height - 0.5 * furrows - 0.35 * cross + 0.07 * medium
    else:
        height = 0.3 * medium + 0.12 * fine + 0.1 * coarse
        relief = 0.2 * np.tanh(medium) + 0.12 * np.tanh(fine)
    # Directional highlights/shadows imply lifted edges and rough surface relief.
    gy, gx = np.gradient(cv2.GaussianBlur(height.astype(np.float32), (0, 0), max(0.5, 0.6 * scale)))
    shading = np.tanh(3 * scale * (0.8 * gx - 0.6 * gy))
    relief = np.clip(relief + 0.5 * shading, -1, 1)
    # Broader than vascular hotspots, but still fades to zero smoothly and stays
    # inside the original mask. No thresholded alpha edges and no RGB blur.
    envelope = np.sqrt(field.astype(np.float64)) * smooth_support(field)
    requested = np.repeat((0.28 * strength * relief * envelope)[..., None], 3, axis=2)
    proposed = vascular.astype(np.float64) + requested
    result = np.clip(proposed, 0, 1).astype(np.float32)
    realized = result.astype(np.float64) - vascular.astype(np.float64)
    require(np.isfinite(realized).all(), "Nonfinite texture residual")
    require(np.array_equal(result[field == 0], vascular[field == 0]), "Texture escaped lesion")
    return result, realized, requested


def sample_texture(seed, key, probability, pattern):
    """Separate RNG stream: toggling textures cannot change vascular pairs or ITA sampling."""
    require(np.isfinite(probability) and 0 <= probability <= 1, "Texture probability must be in [0,1]")
    rng = np.random.default_rng(int(stable_token(seed, key + "\0texture")[:16], 16))
    selected = bool(rng.random() < probability)
    pattern = TEXTURE_ALIASES.get(pattern, pattern)
    kind = str(rng.choice(TEXTURE_PATTERNS)) if pattern == "mixed" else pattern
    require(kind in TEXTURE_PATTERNS, f"Unknown texture: {kind}")
    return selected, kind, rng


def require(condition, message):
    # Unlike a bare assert, these data-integrity checks also run under python -O.
    if not condition:
        raise AssertionError(message)


def check_unit(values, name):
    if torch.is_tensor(values):
        valid = torch.isfinite(values).all() & (values >= 0).all() & (values <= 1).all()
        valid = bool(valid.item())
    else:
        valid = np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all()
    require(valid, f"{name}: expected finite values in [0, 1]; refusing corrupt outputs")


def parameter_indices(names, config):
    require(config.color_mode == "spectral", "Use spectral BioSkin (not BioSkinRGB)")
    require(getattr(config, "param_mode", None) == "linear", "Expected normalized linear parameters")
    require(not hasattr(config, "exposure_aware"), "This script expects the non-exposure-aware spectral model")
    require(len(names) >= config.D_skin, "SKIN_PROPS is shorter than D_skin")
    names = list(names[:config.D_skin])
    canonical = [re.sub(r"[^a-z0-9]", "", n.lower()) for n in names]
    matches = []
    for aliases in ({"haemoglobin", "hemoglobin"}, {"bloodoxygenation", "oxygenation"}):
        found = [i for i, name in enumerate(canonical) if name in aliases]
        require(len(found) == 1, f"Cannot uniquely resolve {aliases} in SKIN_PROPS={names}")
        matches.append(found[0])
    return names, tuple(matches)


def run_batches(model, pixels, mode, channels, batch_size, device):
    """Explicit row coverage, including the final partial batch; CPU outputs."""
    require(pixels.ndim == 2 and len(pixels) > 0 and batch_size > 0, "Invalid batch input")
    check_unit(pixels, f"{mode} input")
    output = np.full((len(pixels), channels), np.nan, dtype=np.float32)
    coverage = np.zeros(len(pixels), dtype=np.uint8)
    with torch.no_grad():
        for start in range(0, len(pixels), batch_size):
            stop = min(start + batch_size, len(pixels))
            batch = torch.from_numpy(np.ascontiguousarray(pixels[start:stop])).to(device)
            prediction = model(batch, mode)
            require(tuple(prediction.shape) == (stop - start, channels), f"Bad {mode} output shape")
            check_unit(prediction, f"{mode} network output on {device}")
            prediction = prediction.detach().cpu().contiguous()
            check_unit(prediction, f"{mode} output after CPU transfer")
            output[start:stop] = prediction.numpy()
            coverage[start:stop] += 1
    require(np.all(coverage == 1), f"{mode}: not every pixel was processed exactly once")
    check_unit(output, f"{mode} NumPy output")
    return output


class BioSkinSpectral:
    def __init__(self, args):
        if args.bioskin_dir:
            sys.path.insert(0, str(Path(args.bioskin_dir).resolve()))
        from bioskin.bioskin import BioSkinInference
        from bioskin.parameters.parameter import SKIN_PROPS
        from bioskin.parameters.params_io import hemoglobin_exp
        import bioskin.utils.io as skin_io
        from bioskin.spectrum.color_spectrum import ColorSpectrum

        model_path = Path(args.model)
        for suffix in (".json", ".pt"):
            if not Path(str(model_path) + suffix).is_file():
                raise FileNotFoundError(str(model_path) + suffix)
        self.device = torch.device(args.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; use --device cpu")
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        # CPU loading avoids the official loader's automatic multi-GPU wrapping.
        inference = BioSkinInference(str(model_path), device=torch.device("cpu"), batch_size=args.batch_size)
        self.names, self.indices = parameter_indices(SKIN_PROPS, inference.model_params)
        self.model = inference.model
        if isinstance(self.model, torch.nn.DataParallel):
            self.model = self.model.module
        self.model.to(self.device).eval()
        self.spectrum = ColorSpectrum(self.device, inference.visible_range_limit)
        self.visible_range_limit = inference.visible_range_limit
        self.model_params = inference.model_params
        self.io = skin_io
        self.batch_size = args.batch_size
        self.hb_power = float(hemoglobin_exp)
        self.info = {
            "model_config": vars(inference.model_params), "parameter_names": self.names,
            "hemoglobin_index": self.indices[0], "oxygenation_index": self.indices[1],
            "hemoglobin_warp_exponent": self.hb_power,
            "intervention_space": "physical",
            "decoder": "spectral_to_rgb",
            "visible_range_limit": self.visible_range_limit,
            "delta_units": "additive BioSkin physical Hb / oxygenation fractions",
            "model_source": inspect.getfile(type(self.model)), "io_source": skin_io.__file__,
            "torch_version": torch.__version__, "numpy_version": np.__version__,
            "cuda_build": torch.version.cuda,
        }
        print(f"BioSkin: {self.info['model_source']}; device={self.device}")
        print(f"Parameter order: {self.names}; Hb/O2 indices={self.indices}")
        print(f"Intervention units: physical Hb = normalized Hb ** {self.hb_power:g}; "
              "oxygenation is unwarped. CLI deltas are additive physical fractions.")

    def encode_image(self, path):
        # BioSkin's loader recognizes these lowercase suffixes for sRGB conversion.
        require(path.suffix in {".jpg", ".jpeg", ".png"}, "Use a lowercase .jpg, .jpeg, or .png suffix")
        image = self.io.load_image(str(path), verbose=False)
        require(image is not None and image.ndim == 3 and image.shape[2] == 3, "Expected a color image")
        check_unit(image, "Loaded linear BGR image")
        h, w = image.shape[:2]
        pixels = self.io.vectorize_image(image, device=torch.device("cpu"))
        require(tuple(pixels.shape) == (h * w, 3), "Vectorization changed the pixel count")
        pixels = pixels.numpy()
        require(np.array_equal(pixels, image.reshape(-1, 3)), "Vectorization changed pixel values/order")
        theta = run_batches(self.model, pixels, "reflectance2skin", len(self.names), self.batch_size, self.device)
        return image, theta.reshape(h, w, -1)

    def decode(self, theta):
        """Decode spectra and convert visible wavelengths to BGR in bounded batches."""
        h, w, channels = theta.shape
        require(channels == len(self.names), "Incorrect number of parameter channels")
        pixels = np.ascontiguousarray(theta.reshape(-1, channels), dtype=np.float32)
        check_unit(pixels, "Normalized skin parameters")
        result = np.full((len(pixels), 3), np.nan, dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(pixels), self.batch_size):
                stop = min(start + self.batch_size, len(pixels))
                batch = torch.from_numpy(pixels[start:stop]).to(self.device)
                spectra = self.model(batch, "skin2reflectance")
                require(tuple(spectra.shape) == (stop - start, self.model_params.D_spec),
                        f"Unexpected spectral output shape: {tuple(spectra.shape)}")
                check_unit(spectra, "Spectral reflectance")
                visible = spectra[:, :self.visible_range_limit]
                bgr = self.spectrum.spectrum_to_rgb(visible)
                require(tuple(bgr.shape) == (stop - start, 3), "Spectral-to-RGB output shape mismatch")
                require(bool(torch.isfinite(bgr).all().item()), "Non-finite spectral RGB")
                result[start:stop] = bgr.float().cpu().numpy()
        require(bool(np.isfinite(result).all()), "Missing/non-finite decoded pixels")
        # Spectral-to-RGB can leave the display gamut; fail rather than silently clip.
        check_unit(result, "Decoded linear BGR (display gamut)")
        return result.reshape(h, w, 3)

    def save_rgb(self, image, path):
        check_unit(image, "Image before saving")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.io.save_image(image, str(path), verbose=False)
        stored = cv2.imread(str(path), cv2.IMREAD_COLOR)
        require(stored is not None and stored.shape == image.shape, f"Failed to save {path}")
        return stored  # BGR uint8, used only for diagnostics.


def lesion_field(shape, rng, mode, radius_range, taper_px=24.0):
    """Fourier-irregular blobs with smooth compact support and Gaussian texture.

    The compact bump exp(1 - 1/(1-rho**2)) has all derivatives zero at
    rho=1. There is no threshold-and-blur seam or hard-edged RGB drawing.
    Coordinates/radii are relative to the shorter image dimension.
    """
    h, w = shape
    scale = min(h, w)
    yy, xx = np.mgrid[:h, :w].astype(np.float64) / scale
    envelope = np.zeros(shape, dtype=np.float64)
    for _ in range(int(rng.integers(1, 4))):
        cx, cy = rng.uniform(0.15, 0.85) * w / scale, rng.uniform(0.15, 0.85) * h / scale
        radius, aspect, angle = rng.uniform(*radius_range), rng.uniform(0.55, 1.45), rng.uniform(0, 2 * np.pi)
        dx, dy = xx - cx, yy - cy
        u = (np.cos(angle) * dx + np.sin(angle) * dy) / radius
        v = (-np.sin(angle) * dx + np.cos(angle) * dy) / (radius * aspect)
        phi = np.arctan2(v, u)
        boundary = np.ones(shape)
        for harmonic, amplitude in ((2, 0.16), (3, 0.10), (5, 0.05)):
            boundary += rng.uniform(0.5, 1) * amplitude * np.sin(harmonic * phi + rng.uniform(0, 2 * np.pi))
        rho2 = (u * u + v * v) / boundary ** 2
        inside = rho2 < 1
        bump = np.zeros(shape)
        bump[inside] = np.exp(1 - 1 / (1 - rho2[inside]))
        envelope = 1 - (1 - envelope) * (1 - bump)

    centers = np.argwhere(envelope > 0.15 * envelope.max())
    require(len(centers) > 0, "Lesion has no pixels; use a larger patch or radius")
    count = int(rng.integers(35, 81) if mode == "speckled" else rng.integers(1, 5))
    sigma_range = (0.008, 0.035) if mode == "speckled" else (0.04, 0.12)
    texture = np.zeros(shape)
    for _ in range(count):
        cy, cx = centers[int(rng.integers(len(centers)))] / scale
        sigma = rng.uniform(*sigma_range)
        aspect, angle = rng.uniform(0.6, 1.6), rng.uniform(0, 2 * np.pi)
        dx, dy = xx - cx, yy - cy
        u = (np.cos(angle) * dx + np.sin(angle) * dy) / sigma
        v = (-np.sin(angle) * dx + np.cos(angle) * dy) / (sigma * aspect)
        texture += rng.uniform(0.3, 1) * np.exp(-0.5 * (u * u + v * v))
    texture /= texture.max()
    field = envelope * (0.08 + 0.92 * texture)
    peak = float(field.max())
    require(np.isfinite(peak) and peak > 0, "Invalid lesion field normalization")
    field = (field / field.max()).astype(np.float32)
    field *= smooth_support(field, taper_px=taper_px)
    require(np.isfinite(field).all(), "Nonfinite lesion field")
    # Eliminate harmless float32 excursions outside [0,1].
    field = np.clip(field, 0.0, 1.0)
    check_unit(field, "Spatial intervention field")
    # This is the full nonzero support, NOT a W>0.5 core that omits edited tails.
    return field, field > 0


def vascular_physical_maps(theta, indices, hb_power):
    """Return physical [Hb, O2] maps without round-tripping any other channel."""
    maps = theta[..., list(indices)].astype(np.float64)
    maps[..., 0] **= hb_power
    # BioSkin's warp leaves blood oxygenation unchanged.
    return maps


def safe_amplitude(values, field, requested):
    """Local additive amplitudes: each pixel can use 99% of its own headroom."""
    active = field > 0
    amplitude = np.zeros(values.shape, dtype=np.float64)
    if requested == 0 or not active.any():
        return amplitude
    headroom = 1 - values[active].astype(np.float64) if requested > 0 else values[active].astype(np.float64)
    # Never let one nearly saturated pixel restrict any other pixel. The actual
    # step is sign(delta) * min(abs(delta) * W, 0.99 * local_headroom).
    limit = 0.99 * headroom / field[active].astype(np.float64)
    amplitude[active] = np.copysign(np.minimum(abs(requested), limit), requested)
    return amplitude


def intervene(theta, field, indices, requested, hb_power=4.0):
    check_unit(theta, "Baseline parameters")
    check_unit(field, "Intervention field")
    require(theta.shape[:2] == field.shape, "Field and parameter dimensions differ")
    require(np.isfinite(hb_power) and hb_power > 0, "Invalid BioSkin hemoglobin warp exponent")
    mask = field > 0
    edited = theta.copy()
    metrics = {}
    effective = []
    for name, index, delta in zip(("hb", "o2"), indices, requested):
        power = hb_power if name == "hb" else 1.0
        physical = theta[..., index].astype(np.float64) ** power
        amplitude = safe_amplitude(physical, field, delta)
        # Preserve the existing scalar CSV/archive fields as spatial summaries.
        # They are no longer global amplitudes that can be multiplied by W.
        mean_amplitude = float(amplitude[mask].mean()) if mask.any() else 0.0
        effective.append(mean_amplitude)
        proposal = physical + amplitude * field.astype(np.float64)
        raw_request = physical + delta * field.astype(np.float64)
        clipped = (proposal < 0) | (proposal > 1)
        # Decode normalized maps, never physical Hb directly. Assign only changed
        # pixels so a fourth-power/root round trip cannot alter null/outside pixels.
        changed = proposal != physical
        edited[..., index][changed] = np.clip(proposal[changed], 0, 1) ** (1.0 / power)
        change = edited[..., index].astype(np.float64) - theta[..., index]
        realized_physical = edited[..., index].astype(np.float64) ** power
        physical_change = realized_physical - physical
        metrics.update({
            f"{name}_requested_delta": delta, f"{name}_effective_delta": mean_amplitude,
            f"{name}_headroom_limited_fraction": float((np.abs(amplitude[mask]) < abs(delta)).mean()) if mask.any() else 0.0,
            f"{name}_requested_clipping_fraction": float(((raw_request < 0) | (raw_request > 1))[mask].mean()) if mask.any() else 0.0,
            f"{name}_clipping_fraction": float(clipped[mask].mean()) if mask.any() else 0.0,
            f"{name}_actual_mean_inside": float(change[mask].mean()) if mask.any() else 0.0,
            f"{name}_actual_min": float(change.min()), f"{name}_actual_max": float(change.max()),
            f"{name}_physical_mean_change_inside": float(physical_change[mask].mean()) if mask.any() else 0.0,
            f"{name}_physical_min_change": float(physical_change.min()),
            f"{name}_physical_max_change": float(physical_change.max()),
            f"{name}_subtraction_inverse_max_error": float(np.max(np.abs(
                realized_physical - amplitude * field.astype(np.float64) - physical))),
        })
        require(not clipped.any(), "Local headroom limiting failed to prevent clipping")
    untouched = [i for i in range(theta.shape[2]) if i not in indices]
    require(np.array_equal(edited[..., untouched], theta[..., untouched]), "A nonvascular parameter changed")
    require(np.array_equal(edited[~mask], theta[~mask]), "Parameters changed outside the support mask")
    check_unit(edited, "Intervened parameters")
    if all(delta == 0 for delta in requested):
        require(np.array_equal(edited, theta), "Zero intervention changed parameters")
    return edited, tuple(effective), metrics


def reverse_intervention(theta_prime, theta_original, indices):
    """Exact stateful inverse, avoiding floating-point subtraction roundoff."""
    restored = theta_prime.copy()
    for index in indices:
        restored[..., index] = theta_original[..., index]
    return restored


def stable_token(seed, key):
    return hashlib.sha256(f"{seed}\0{key}".encode()).hexdigest()


def source_key(row):
    return "\0".join(row.get(k, "") for k in ("split", "patient_id", "set_id", "image"))


def select_sources(args):
    if args.image:
        path = Path(args.image).resolve()
        require(path.is_file(), f"Missing image: {path}")
        print("Single-image mode: assuming the supplied patch is healthy; health is not verified.")
        row = dict(image=path.name, label="0", patient_id="single_image", set_id="single_image",
                   split=args.split or "unspecified", body_region="", source_photo=str(path))
        return path.parent, [row]
    manifest = Path(args.manifest) if args.manifest else Path(args.data_root) / "XXXX-34"
    with manifest.open(newline="") as handle:
        reader = csv.DictReader(handle)
        require({"image", "label", "patient_id", "split"}.issubset(reader.fieldnames or []),
                "XXXX-34 must include image,label,patient_id,split")
        rows = list(reader)
    # Check the ENTIRE manifest before filtering, so --split cannot conceal leakage.
    patient_splits = {}
    for row in rows:
        patient, split = row["patient_id"], row["split"]
        require(bool(patient.strip()) and bool(split.strip()), "Metadata patient_id/split must be nonempty")
        require(patient not in patient_splits or patient_splits[patient] == split,
                f"Patient {patient} appears in multiple splits; fix the source metadata")
        patient_splits[patient] = split
    selected = [r for r in rows if int(r["label"]) == 0 and (args.split is None or r["split"] == args.split)]
    require(len({source_key(r) for r in selected}) == len(selected), "Duplicate healthy metadata rows")
    selected.sort(key=lambda r: stable_token(args.seed, source_key(r)))
    if args.n is not None:
        selected = selected[:args.n]
    require(bool(selected), "No label==0 patches match the selection")
    root = manifest.resolve().parent
    return root, selected


def mean_inside(values, mask):
    return float(values[mask].mean()) if mask.any() else 0.0


def measure_pair(original, healthy, counterfactual, healthy_u8, counter_u8, theta, edited,
                 field, indices, hb_power, min_delta_a):
    mask = field > 0
    difference = np.abs(counterfactual - healthy)
    display_difference = np.abs(counter_u8.astype(np.float32) - healthy_u8.astype(np.float32))
    healthy_lab = cv2.cvtColor(healthy_u8.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    counter_lab = cv2.cvtColor(counter_u8.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    delta_a = mean_inside(counter_lab[..., 1] - healthy_lab[..., 1], mask)
    display_mae = mean_inside(display_difference, mask)
    hb, o2 = indices
    physical_hb = theta[..., hb].astype(np.float64) ** hb_power
    edited_hb = edited[..., hb].astype(np.float64) ** hb_power
    # A model-coordinate proxy, not a calibrated tissue concentration measurement.
    oxy_change = edited_hb * edited[..., o2] - physical_hb * theta[..., o2]
    visible = delta_a >= min_delta_a and display_mae >= 1.0
    return {
        "inside_pixels": int(mask.sum()), "outside_pixels": int((~mask).sum()),
        "rgb_linear_mae_inside": mean_inside(difference, mask),
        "rgb_linear_mae_outside": mean_inside(difference, ~mask),
        "rgb_linear_max_outside": float(difference[~mask].max()) if (~mask).any() else 0.0,
        "rgb_8bit_mae_inside": display_mae,
        "rgb_8bit_mae_outside": mean_inside(display_difference, ~mask),
        "delta_lab_a_mean_inside": delta_a,
        "changed_display_pixel_fraction_inside": mean_inside(np.any(display_difference > 0, axis=2), mask),
        "hb_warped_mean_change_inside": mean_inside(edited_hb - physical_hb, mask),
        "oxyhemoglobin_proxy_mean_change_inside": mean_inside(oxy_change, mask),
        "baseline_reconstruction_linear_mae": float(np.abs(healthy - original).mean()),
        "visible_erythema_proxy": int(visible),
        "visibility_status": "redder_by_heuristic" if visible else "no_visible_erythema_by_heuristic",
        "intervention_effective": int(not np.array_equal(theta, edited)),
    }


def safe_component(value):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", value).strip(".") or "unspecified"


def calculate_ita(bgr_u8, eligible_mask, size=256):
    """Chardon ITA from mean L* and b* of eligible pixels (D65 sRGB).

    Mirrors the supplied ITA code: resize RGB and nearest-neighbor mask to
    size x size, then atan2(mean(L*)-50, mean(b*)+1e-4) in degrees.
    """
    rgb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    eligible = cv2.resize(eligible_mask.astype(np.uint8), (size, size),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
    if int(eligible.sum()) <= 64:
        return "", 0
    x = rgb.astype(np.float64) / 255.0
    linear = np.where(x <= 0.04045, x / 12.92,
                      ((x + 0.055) / 1.055) ** 2.4)
    matrix = np.array([[0.4124, 0.3576, 0.1805],
                       [0.2126, 0.7152, 0.0722],
                       [0.0193, 0.1192, 0.9505]], dtype=np.float64)
    xyz = linear @ matrix.T
    xyz /= np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(np.maximum(xyz, 0)),
                 7.787 * xyz + 16.0 / 116.0)
    lightness = 116.0 * f[..., 1] - 16.0
    blue_yellow = 200.0 * (f[..., 1] - f[..., 2])
    lm = float(lightness[eligible].mean())
    bm = float(blue_yellow[eligible].mean())
    ita = np.degrees(np.arctan2(lm - 50.0, bm + 1e-4))
    return f"{ita:.6f}", 1


def image_identity(row, pair_id):
    """Readable, collision-resistant identity preserving original patch ID."""
    patient = safe_component(row.get("patient_id", "unknown"))
    region = safe_component(row.get("body_region", "unknown_region"))
    stem = safe_component(Path(row["image"]).stem)
    # Retain the unique pair token to avoid collisions.
    return f"{patient}_{region}_{stem[:65]}_{pair_id[:10]}"


def load_patch_skin_mask(row, root, shape, args):
    """Hands patches were accepted only when fully inside an eroded SAM mask.

    With a completed manifest, require its skin_fraction==1.0. For previews
    during extraction, completed 256x256 patches lack a manifest; use the
    extractor's documented guarantee, not a newly inferred mask.
    """
    h, w = shape
    require((h, w) == (256, 256), "Hands input must be 256x256")
    if row.get("skin_fraction", "") != "":
        require(abs(float(row["skin_fraction"]) - 1.0) < 1e-9,
                "Hands patch must have 100% conservative skin-mask coverage")
    return np.ones((h, w), dtype=bool)


def generate_pair(backend, row, root, out, args, make_disease=True):
    key = source_key(row)
    token = stable_token(args.seed, key)
    pair_id = token[:20]
    pair_seed = int(token[:16], 16)
    rng = np.random.default_rng(pair_seed)
    mode = str(rng.choice(["speckled", "concentrated"])) if args.mode == "mixed" else args.mode
    require((root / row["image"]).is_file(), f"Missing source: {row['image']}")
    original, theta = backend.encode_image(root / row["image"])
    skin_mask = load_patch_skin_mask(row, root, original.shape[:2], args)
    # Every source is encoded and reconstructed by BioSkin, including healthy-only.
    if not make_disease:
        healthy = backend.decode(theta)
        subdir = Path(safe_component(row.get("split", ""))) / safe_component(row["patient_id"])
        healthy_path = Path("images") / subdir / f"{pair_id}_healthy.png"
        healthy_u8 = backend.save_rgb(healthy, out / healthy_path)
        ita, valid = calculate_ita(healthy_u8, skin_mask, size=getattr(args, "ita_size", 256))
        healthy_row = {**row, "label": 0, "image": healthy_path.as_posix(),
                       "mask": "", "has_annotation": 0, "erythema_fraction": 0.0,
                       "pair_id": pair_id, "source_image": row["image"],
                       "parameters": "", "synthetic_intervention": 0,
                       "healthy_reference": "", "vascular_reference": "",
                       "texture_applied": 0, "texture_pattern": "none",
                       "texture_strength": 0.0, "texture_effective": 0,
                       "total_intervention_effective": 0,
                       "total_visible_erythema_proxy": 0,
                       "visible_erythema_proxy": 0, "intervention_effective": 0,
                       "ita": ita, "ita_valid": valid}
        return [healthy_row], None

    field, mask = lesion_field(original.shape[:2], rng, mode, args.radius,
                               taper_px=getattr(args, "vascular_taper_px", 24.0))
    field *= skin_mask.astype(np.float32)
    mask = field > 0
    requested = (args.severity * rng.uniform(*args.delta_hb), args.severity * rng.uniform(*args.delta_o2))
    edited, effective, edit_metrics = intervene(theta, field, backend.indices, requested, backend.hb_power)

    healthy = backend.decode(theta)
    vascular = backend.decode(edited)
    selected, texture_kind, texture_rng = sample_texture(
        args.seed, key, args.texture_prob, args.texture_pattern)
    counterfactual = vascular.copy()
    texture_requested = np.zeros_like(vascular, dtype=np.float64)
    texture_actual = np.zeros_like(vascular, dtype=np.float64)
    if selected:
        counterfactual, texture_actual, texture_requested = texture_residual(
            vascular, field, texture_kind, texture_rng, args.texture_strength)
    zero, _, _ = intervene(theta, field, backend.indices, (0.0, 0.0), backend.hb_power)
    zero_rgb = backend.decode(zero)
    require(np.array_equal(zero_rgb, healthy), "Zero intervention did not decode identically")
    require(np.array_equal(vascular[~mask], healthy[~mask]), "Decoder changed pixels outside the mask")
    require(np.array_equal(counterfactual[~mask], healthy[~mask]), "Texture changed pixels outside the mask")
    restored = reverse_intervention(edited, theta, backend.indices)
    require(np.array_equal(restored, theta), "Parameter inverse was not exact")

    # Neutral, randomly assigned filename slots avoid a label-specific naming rule.
    slots = ["a", "b"]
    rng.shuffle(slots)
    subdir = Path(safe_component(row.get("split", ""))) / safe_component(row["patient_id"])
    # Affected healthy reference is saved, but excluded from dataset metadata.
    image_paths = [Path("references") / subdir / f"{pair_id}_{slots[0]}.png",
                   Path("images") / subdir / f"{pair_id}_{slots[1]}.png"]
    mask_paths = [Path("masks") / subdir / f"{pair_id}_{slot}.png" for slot in slots]
    stored = [backend.save_rgb(image, out / path)
              for image, path in zip((healthy, counterfactual), image_paths)]
    vascular_path = Path("vascular") / subdir / f"{pair_id}.png"
    vascular_u8 = backend.save_rgb(vascular, out / vascular_path)
    vascular_residual = vascular.astype(np.float64) - healthy.astype(np.float64)
    total_residual = counterfactual.astype(np.float64) - healthy.astype(np.float64)
    total_png_residual = stored[1].astype(np.int16) - stored[0].astype(np.int16)
    texture_png_residual = stored[1].astype(np.int16) - vascular_u8.astype(np.int16)
    require(np.array_equal((counterfactual.astype(np.float64) - total_residual).astype(np.float32), healthy),
            "Linear total residual reversal failed")
    require(np.array_equal((counterfactual.astype(np.float64) - texture_actual).astype(np.float32), vascular),
            "Linear texture reversal failed")
    require(np.array_equal(stored[1].astype(np.int16) - total_png_residual, stored[0].astype(np.int16)),
            "PNG residual reversal failed")
    require(np.array_equal(stored[1].astype(np.int16) - texture_png_residual, vascular_u8.astype(np.int16)),
            "PNG texture reversal failed")
    require(np.array_equal(stored[0][~mask], stored[1][~mask]), "Saved PNGs differ outside the mask")
    for label, path in enumerate(mask_paths):
        (out / path).parent.mkdir(parents=True, exist_ok=True)
        binary = mask if label else np.zeros(mask.shape, dtype=bool)
        Image.fromarray(binary.astype(np.uint8) * 255).save(out / path)

    # Parameter archives intentionally disabled.
    # Existing metrics retain their vascular-only meaning. Texture-inclusive
    # image metrics are additive columns prefixed total_, never replacements.
    metrics = measure_pair(original, healthy, vascular, stored[0], vascular_u8, theta, edited, field,
                           backend.indices, backend.hb_power, args.min_delta_a)
    total_metrics = measure_pair(original, healthy, counterfactual, *stored, theta, edited, field,
                                 backend.indices, backend.hb_power, args.min_delta_a)
    total_metrics['intervention_effective'] = int(not np.array_equal(counterfactual, healthy))
    metrics.update({"total_" + k: v for k, v in total_metrics.items()})
    clipped = (vascular.astype(np.float64) + texture_requested < 0) | (vascular.astype(np.float64) + texture_requested > 1)
    metrics.update(texture_applied=int(selected), texture_pattern=texture_kind if selected else "none",
                   texture_strength=args.texture_strength if selected else 0.0,
                   texture_effective=int(np.any(texture_actual != 0)),
                   texture_linear_mae_inside=mean_inside(np.abs(texture_actual), mask),
                   texture_png_mae_inside=mean_inside(np.abs(texture_png_residual), mask),
                   texture_clipping_fraction_inside=mean_inside(clipped, mask),
                   total_residual_reversible=1, png_residual_reversible=1)
    metrics.update(edit_metrics)
    metrics.update(pair_id=pair_id, source_image=row["image"], patient_id=row["patient_id"],
                   split=row.get("split", ""), mode=mode, pair_seed=pair_seed,
                   encoded_pixels=int(mask.size), decoded_pixels_per_pass=int(mask.size),
                   batches_per_pass=(mask.size + args.batch_size - 1) // args.batch_size,
                   zero_intervention_identical=1, exact_parameter_restore=1)
    output_rows = []
    for label in (0, 1):
        output_rows.append({**row, "label": label, "image": image_paths[label].as_posix(),
                            "mask": mask_paths[label].as_posix(), "has_annotation": 1,
                            "erythema_fraction": float(mask.mean()) if label else 0.0,
                            "pair_id": pair_id, "source_image": row["image"],
                             "parameters": "", "synthetic_intervention": label,
                             "healthy_reference": image_paths[0].as_posix(),
                             "vascular_reference": vascular_path.as_posix(),
                             "texture_applied": int(selected) if label else 0,
                             "texture_pattern": texture_kind if label and selected else "none",
                             "texture_strength": args.texture_strength if label and selected else 0.0,
                             "texture_effective": metrics["texture_effective"] if label else 0,
                             "total_intervention_effective": total_metrics["intervention_effective"] if label else 0,
                             "total_visible_erythema_proxy": total_metrics["visible_erythema_proxy"] if label else 0,
                            "visible_erythema_proxy": metrics["visible_erythema_proxy"] if label else 0,
                            "intervention_effective": metrics["intervention_effective"] if label else 0})
    # Row order is also independent of label; use pair_id and label to join pairs.
    rng.shuffle(output_rows)
    for output_row in output_rows:
        with Image.open(out / output_row['image']) as image_file:
            bgr = cv2.cvtColor(np.asarray(image_file.convert('RGB')), cv2.COLOR_RGB2BGR)
        eligible = skin_mask if int(output_row['label']) == 0 else (skin_mask & ~mask)
        ita, valid = calculate_ita(bgr, eligible, size=getattr(args, "ita_size", 256))
        output_row['ita'] = ita
        output_row['ita_valid'] = valid
    require({int(r['label']) for r in output_rows} == {0, 1}, "Pair labels changed")
    for output_row in output_rows:
        require(output_row['patient_id'] == row['patient_id'] and
                output_row.get('split', '') == row.get('split', ''), "Patient/split changed")
        require(output_row['healthy_reference'] == image_paths[0].as_posix(), "Wrong healthy reference")
        for path_key in ('image', 'mask', 'healthy_reference', 'vascular_reference'):
            require((out / output_row[path_key]).is_file(), f"Missing metadata output: {path_key}")
    print(f"{pair_id} {mode}: mean delta a*={metrics['delta_lab_a_mean_inside']:.3f}, "
          f"RGB change={metrics['rgb_8bit_mae_inside']:.3f}/255; "
          f"physical Hb/O2 mean changes={metrics['hb_physical_mean_change_inside']:.4g}/"
          f"{metrics['o2_physical_mean_change_inside']:.4g}; {metrics['visibility_status']}")
    return [next(r for r in output_rows if int(r["label"]) == 1)], metrics


def write_csv(path, rows, preferred=()):
    columns = list(dict.fromkeys([*preferred, *(key for row in rows for key in row)]))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="One user-supplied healthy patch")
    source.add_argument("--data-root", help="Dataset directory containing XXXX-34")
    source.add_argument("--manifest", help="Explicit XXXX-34 path (fake_disease.py compatibility)")
    parser.add_argument("--split", help="Keep only this existing metadata split")
    parser.add_argument("--n", type=int, help="Maximum number of healthy source patches; default all")
    parser.add_argument("--n-prop", type=float, default=0.30,
                        help="Fraction of source patches replaced by erythema, separately per split (default 0.30)")
    parser.add_argument("--ita-size", type=int, default=256,
                        help="Resize side length for ITA calculation, matching supplied reference (default 256)")
    parser.add_argument("--out", default="synthetic_erythema", help="New/empty output dataset directory")
    parser.add_argument("--bioskin-dir", default="XXXX-27/XXXX-1/skin_init_2/BioSkin")
    parser.add_argument("--model", help="Checkpoint prefix without .json/.pt; default spectral BioSkin under --bioskin-dir")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=60000)
    parser.add_argument("--resume", action="store_true",
                        help="Resume an interrupted run using verified per-source checkpoints")
    parser.add_argument("--workers", type=int, default=1,
                        help="Independent BioSkin worker processes (default 1)")
    parser.add_argument("--threads-per-worker", type=int, default=1,
                        help="PyTorch CPU threads per worker (default 1)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", choices=("speckled", "concentrated", "mixed"), default="mixed")
    parser.add_argument("--vascular-taper-px", type=float, default=24.0,
                        help="Hb/O2 lesion edge taper width in pixels at 256x256 (default 24)")
    parser.add_argument("--texture-prob", type=float, default=0.5)
    parser.add_argument("--texture-pattern", choices=("mixed", *TEXTURE_PATTERNS, *TEXTURE_ALIASES), default="mixed")
    parser.add_argument("--texture-strength", type=float, default=0.6,
                        help="Tone-independent surface residual amplitude in [0,1]")
    parser.add_argument("--delta-hb", nargs=2, type=float, default=(0.5, 0.99), metavar=("MIN", "MAX"),
                        help="Additive PHYSICAL Hb-fraction increments, NOT normalized Hb increments or clinical thresholds")
    parser.add_argument("--delta-o2", nargs=2, type=float, default=(0.5, 0.99), metavar=("MIN", "MAX"),
                         help="Additive blood-oxygenation fraction increments (unwarped)")
    parser.add_argument("--severity", type=float, default=1.0, help="Simulation amplitude multiplier in [0,1]; 0 is a null pair")
    parser.add_argument("--radius", nargs=2, type=float, default=(0.2, 0.6), metavar=("MIN", "MAX"),
                        help="Blob radius range relative to the shorter image dimension")
    parser.add_argument("--min-delta-a", type=float, default=1.0,
                        help="Arbitrary mean Lab a* increase for the visibility heuristic, not a clinical threshold")
    args = parser.parse_args()
    if args.model is None:
        args.model = str(Path(args.bioskin_dir) / "pretrained_models" / "BioSkin")
    for name, bounds, lower, upper in (("delta-hb", args.delta_hb, 0, 1),
                                       ("delta-o2", args.delta_o2, -1, 1),
                                       ("radius", args.radius, 0.01, 1)):
        if not lower <= bounds[0] <= bounds[1] <= upper:
            parser.error(f"--{name} requires {lower} <= MIN <= MAX <= {upper}")
    if not np.isfinite(args.vascular_taper_px) or args.vascular_taper_px <= 0:
        parser.error("--vascular-taper-px must be positive and finite")
    if not np.isfinite(args.n_prop) or not 0 <= args.n_prop <= 1:
        parser.error("--n-prop must be in [0,1]")
    if args.workers < 1 or args.threads_per_worker < 1:
        parser.error("--workers and --threads-per-worker must be positive")
    if args.ita_size <= 0:
        parser.error("--ita-size must be positive")
    if not 0 <= args.texture_prob <= 1 or not 0 <= args.texture_strength <= 1:
        parser.error("--texture-prob and --texture-strength must be in [0,1]")
    if not 0 <= args.severity <= 1 or args.batch_size <= 0 or (args.n is not None and args.n <= 0):
        parser.error("Require severity in [0,1], batch-size > 0, and n > 0")
    if not np.isfinite(args.min_delta_a) or args.min_delta_a <= 0:
        parser.error("--min-delta-a must be finite and positive")
    return args



# Each spawned process loads its own spectral BioSkin instance once.
_WORKER_BACKEND = None
_WORKER_ARGS = None
_WORKER_ROOT = None
_WORKER_OUT = None

def _init_worker(config, root, out):
    global _WORKER_BACKEND, _WORKER_ARGS, _WORKER_ROOT, _WORKER_OUT
    from types import SimpleNamespace
    _WORKER_ARGS = SimpleNamespace(**config)
    _WORKER_ROOT = Path(root)
    _WORKER_OUT = Path(out)
    os.environ["OMP_NUM_THREADS"] = str(_WORKER_ARGS.threads_per_worker)
    os.environ["MKL_NUM_THREADS"] = str(_WORKER_ARGS.threads_per_worker)
    os.environ["OPENBLAS_NUM_THREADS"] = str(_WORKER_ARGS.threads_per_worker)
    cv2.setNumThreads(1)
    torch.set_num_threads(_WORKER_ARGS.threads_per_worker)
    _WORKER_BACKEND = BioSkinSpectral(_WORKER_ARGS)

def _process_source(task):
    source, make_disease = task
    rows, metrics = generate_pair(_WORKER_BACKEND, source, _WORKER_ROOT,
                                  _WORKER_OUT, _WORKER_ARGS,
                                  make_disease=make_disease)
    return rows, metrics


# Fixed schema: source fields first, followed by every possible synthetic field.
EXTRA_METADATA_COLUMNS = [
    "texture_applied", "texture_pattern", "texture_strength", "texture_effective",
    "total_intervention_effective", "total_visible_erythema_proxy",
    "vascular_reference",
]


def atomic_json(path, obj):
    """Publish a complete checkpoint only after its image files exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def required_output_paths(row):
    keys = ["image"]
    if int(row["label"]) == 1:
        keys += ["mask", "healthy_reference"]
    return [row.get(k, "") for k in keys]


def valid_checkpoint(record, source, selected, out):
    """Fast resume: verify identity and nonempty required files, never parameter archives."""
    if record.get("source_key") != source_key(source):
        return False
    row = record.get("row", {})
    if not isinstance(row, dict):
        return False
    try:
        if int(row.get("label", -1)) != int(selected):
            return False
    except (TypeError, ValueError):
        return False
    if any(row.get(k, "") != source.get(k, "") for k in
           ("patient_id", "set_id", "body_region", "split")):
        return False
    if row.get("source_image") != source["image"]:
        return False
    if row.get("pair_id") != stable_token(CURRENT_SEED, source_key(source))[:20]:
        return False
    for rel in required_output_paths(row):
        if not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
            return False
        path = out / rel
        try:
            if not path.is_file() or path.stat().st_size == 0:
                return False
        except OSError:
            return False
    return True


CURRENT_SEED = 0


def write_manifest_atomic(path, rows, columns):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    args = parse_args()
    global CURRENT_SEED
    CURRENT_SEED = args.seed
    root, sources = select_sources(args)
    by_split = defaultdict(list)
    for source in sources:
        by_split[source.get("split", "unspecified")].append(source)
    affected = set()
    for split, group in sorted(by_split.items()):
        target = round(len(group) * args.n_prop)
        ranked = sorted(group, key=lambda r: stable_token(args.seed + 1, source_key(r)))
        affected.update(source_key(r) for r in ranked[:target])
        print(f"{split}: {len(group)} sources; {target} assigned erythema", flush=True)

    out = Path(args.out).resolve()
    config_path = out / "run_config.json"
    checkpoint_dir = out / "checkpoints"
    # Worker counts may change on resume, but generation inputs must not.
    excluded = {"workers", "threads_per_worker", "resume", "out", "device", "batch_size"}
    generation_args = {k: v for k, v in vars(args).items() if k not in excluded}
    source_keys = [source_key(r) for r in sources]
    fingerprint = hashlib.sha256(json.dumps({
        "generation_args": generation_args,
        "source_keys": source_keys,
        "affected": sorted(affected),
    }, sort_keys=True, default=str).encode()).hexdigest()

    if args.resume:
        require(config_path.is_file(), "--resume requires existing run_config.json")
        old = json.loads(config_path.read_text())
        require(old.get("resume_fingerprint") == fingerprint,
                "Resume configuration/source list differs; use original settings or a new output")
    else:
        require(not out.exists() or (out.is_dir() and not any(out.iterdir())),
                "Use a new/empty output or --resume")
        out.mkdir(parents=True, exist_ok=True)
        atomic_json(config_path, {"arguments": vars(args),
                                  "resume_fingerprint": fingerprint,
                                  "checkpoint_format": 1})

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys([*BASE_COLUMNS,
        *(key for row in sources for key in row), *EXTRA_METADATA_COLUMNS]))
    completed = {}
    for index, source in enumerate(sources):
        key = source_key(source)
        checkpoint = checkpoint_dir / (stable_token(args.seed, key) + ".json")
        if not checkpoint.is_file():
            continue
        try:
            record = json.loads(checkpoint.read_text())
            if valid_checkpoint(record, source, key in affected, out):
                record["row"]["parameters"] = ""
                completed[index] = record
            else:
                print(f"Invalid checkpoint, reprocessing: {source['image']}", flush=True)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Corrupt checkpoint, reprocessing: {source['image']}: {exc}", flush=True)

    def publish_manifests():
        ordered = [completed[i] for i in sorted(completed)]
        write_manifest_atomic(out / "XXXX-34", [r["row"] for r in ordered], columns)
        metric_rows = [r["metrics"] for r in ordered if r["metrics"] is not None]
        # Metrics keys are fixed by generate_pair(); use union to tolerate versioned rows.
        metric_columns = list(dict.fromkeys(k for r in metric_rows for k in r))
        write_manifest_atomic(out / "metrics.csv", metric_rows, metric_columns)

    publish_manifests()  # Repair manifests from checkpoints before resuming.
    pending = [(i, sources[i], source_key(sources[i]) in affected)
               for i in range(len(sources)) if i not in completed]
    print(f"Recovered {len(completed)} complete sources; pending {len(pending)}", flush=True)
    if not pending:
        return

    backend = None
    if args.workers == 1:
        cv2.setNumThreads(1)
        torch.set_num_threads(args.threads_per_worker)
        backend = BioSkinSpectral(args)

    def store(index, rows, metrics):
        require(len(rows) == 1, "Expected one metadata row per source")
        source = sources[index]
        row = rows[0]
        require(int(row["label"]) == int(source_key(source) in affected),
                "Incorrect replacement label")
        unexpected = set(row) - set(columns)
        require(not unexpected, f"Unexpected metadata fields: {unexpected}")
        record = {"source_key": source_key(source), "row": row, "metrics": metrics}
        require(valid_checkpoint(record, source, source_key(source) in affected, out),
                "Worker returned missing or corrupt output files")
        checkpoint = checkpoint_dir / (stable_token(args.seed, source_key(source)) + ".json")
        atomic_json(checkpoint, record)
        completed[index] = record
        # Keep manifests updated; checkpoint is authoritative after a crash.
        # Rebuild periodically rather than rewriting the full CSV for every patch.
        if len(completed) % 25 == 0 or len(completed) == len(sources):
            publish_manifests()
        if len(completed) % 10 == 0:
            disease = sum(int(r["row"]["label"]) for r in completed.values())
            print(f"Completed {len(completed)}/{len(sources)}; "
                  f"healthy={len(completed)-disease}; erythema={disease}", flush=True)

    try:
        if args.workers == 1:
            for i, source, selected in pending:
                rows, metrics = generate_pair(backend, source, root, out, args,
                                              make_disease=selected)
                store(i, rows, metrics)
        else:
            with ProcessPoolExecutor(
                max_workers=args.workers, mp_context=mp.get_context("spawn"),
                initializer=_init_worker,
                initargs=(vars(args), str(root), str(out))) as pool:
                iterator = iter(pending)
                inflight = {}

                def enqueue():
                    try:
                        i, source, selected = next(iterator)
                    except StopIteration:
                        return False
                    future = pool.submit(_process_source, (source, selected))
                    inflight[future] = i
                    return True

                for _ in range(min(len(pending), args.workers * 2)):
                    enqueue()
                while inflight:
                    ready, _ = wait(inflight, return_when=FIRST_COMPLETED)
                    for future in ready:
                        i = inflight.pop(future)
                        rows, metrics = future.result()
                        store(i, rows, metrics)
                        enqueue()
    finally:
        publish_manifests()
    disease = sum(int(r["row"]["label"]) for r in completed.values())
    print(f"Done: {len(completed)-disease} healthy, {disease} erythema; "
          f"{len(completed)} dataset rows", flush=True)


if __name__ == "__main__":
    main()