"""Classical image processing operators, degradations, restoration filters, and metrics.

Connects CENG471 syllabus concepts directly to the mouth-sequence input pipeline:
- Week 3 & 5-6: Intensity normalization, piecewise-linear contrast stretching, gamma transform.
- Week 4: Two-image subtraction (temporal frame differencing) and spatial resampling.
- Week 6-7: Global Histogram Equalization (HE) and adaptive local equalization (CLAHE).
- Week 8-9: Spatial smoothing/restoration (Gaussian vs. Median filtering) and Unsharp Masking.
- Guidelines Sec. 8: Synthetic degradations and quantitative quality measures (MSE, PSNR, SSIM).
"""

from __future__ import annotations

import math
from typing import Callable

import cv2
import numpy as np


PREPROCESS_METHODS = ("raw", "contrast_stretch", "hist_eq", "clahe", "gamma_bright", "gamma_dark", "unsharp")
DEGRADATION_METHODS = (
    "none",
    "gaussian_noise",
    "salt_pepper",
    "gaussian_blur",
    "motion_blur",
    "low_contrast",
    "dark_illumination",
)
RESTORATION_METHODS = ("none", "gaussian_3x3", "median_3x3", "median_5x5", "clahe_restore")


def ensure_uint8_sequence(frames: np.ndarray) -> np.ndarray:
    """Validate a `(T, H, W)` grayscale frame sequence and return `uint8` array."""
    array = np.asarray(frames)
    if array.ndim != 3:
        raise ValueError(f"Expected 3D grayscale sequence (T, H, W), got shape {array.shape}")
    if array.shape[0] < 1:
        raise ValueError("Frame sequence must contain at least one frame")
    if array.dtype == np.uint8:
        return array
    return np.clip(np.rint(array), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. Intensity & Spatial Preprocessing Operators (Weeks 5-9)
# ---------------------------------------------------------------------------

def contrast_stretch_sequence(
    frames: np.ndarray,
    low_percentile: float = 2.0,
    high_percentile: float = 98.0,
) -> np.ndarray:
    """Piecewise-linear contrast stretching computed consistently across the whole clip.

    Computing percentiles across all frames of the word clip preserves relative
    frame-to-frame brightness cues while expanding the narrow mid-gray lip histogram
    to the full `[0, 255]` dynamic range.
    """
    seq = ensure_uint8_sequence(frames).astype(np.float32)
    low = float(np.percentile(seq, low_percentile))
    high = float(np.percentile(seq, high_percentile))
    if high - low < 1e-3:
        return ensure_uint8_sequence(frames).copy()
    stretched = (seq - low) * (255.0 / (high - low))
    return np.clip(np.rint(stretched), 0, 255).astype(np.uint8)


def histogram_equalize_sequence(frames: np.ndarray) -> np.ndarray:
    """Apply standard Global Histogram Equalization (CDF mapping) per frame."""
    seq = ensure_uint8_sequence(frames)
    return np.stack([cv2.equalizeHist(frame) for frame in seq], axis=0)


def clahe_sequence(
    frames: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (4, 4),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) per frame.

    A 4x4 grid over 64x96 mouth crops creates 16x24 tiles, enhancing local lip
    contours, teeth, and inner-mouth cavity darkness without over-amplifying
    smooth cheek background noise.
    """
    seq = ensure_uint8_sequence(frames)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return np.stack([clahe.apply(frame) for frame in seq], axis=0)


def gamma_sequence(frames: np.ndarray, gamma: float = 0.7) -> np.ndarray:
    """Power-law intensity transformation `s = 255 * (r / 255) ** gamma`."""
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    seq = ensure_uint8_sequence(frames)
    indices = np.arange(256, dtype=np.float32) / 255.0
    lut = np.clip(np.rint(255.0 * np.power(indices, gamma)), 0, 255).astype(np.uint8)
    return cv2.LUT(seq, lut)


def unsharp_mask_sequence(
    frames: np.ndarray,
    sigma: float = 1.0,
    amount: float = 1.0,
) -> np.ndarray:
    """Spatial sharpening via unsharp masking: `I_sharp = I + amount * (I - G_sigma * I)`."""
    seq = ensure_uint8_sequence(frames)
    outputs = []
    for frame in seq:
        blurred = cv2.GaussianBlur(frame, (0, 0), sigmaX=sigma)
        sharpened = cv2.addWeighted(frame, 1.0 + amount, blurred, -amount, 0.0)
        outputs.append(sharpened)
    return np.stack(outputs, axis=0)


def apply_preprocessing(frames: np.ndarray, method: str = "raw") -> np.ndarray:
    """Apply a named classical image processing preset to a `(T, H, W)` `uint8` clip."""
    seq = ensure_uint8_sequence(frames)
    if method == "raw":
        return seq.copy()
    if method == "contrast_stretch":
        return contrast_stretch_sequence(seq)
    if method == "hist_eq":
        return histogram_equalize_sequence(seq)
    if method == "clahe":
        return clahe_sequence(seq)
    if method == "gamma_bright":
        return gamma_sequence(seq, gamma=0.65)
    if method == "gamma_dark":
        return gamma_sequence(seq, gamma=1.5)
    if method == "unsharp":
        return unsharp_mask_sequence(seq, sigma=1.0, amount=1.2)
    raise ValueError(f"Unknown preprocessing method {method!r}. Expected one of {PREPROCESS_METHODS}")


# ---------------------------------------------------------------------------
# 2. Two-Image Temporal Operations & Edge Representations (Weeks 4 & 8-9)
# ---------------------------------------------------------------------------

def compute_frame_difference(frames_float: np.ndarray, signed: bool = False) -> np.ndarray:
    """Compute consecutive frame difference along time for `(T, H, W)` float32 in `[0, 1]`.

    Week 4 two-image subtraction: static skin/cheek texture cancels toward zero
    while moving lip boundaries stand out. Frame 0 has zero motion difference.
    - If `signed=False`, returns absolute difference `|I_t - I_{t-1}|` in `[0, 1]`.
    - If `signed=True`, returns `(I_t - I_{t-1}) * 0.5 + 0.5` centered at `0.5`.
    """
    if frames_float.ndim != 3:
        raise ValueError(f"Expected 3D float array (T, H, W), got {frames_float.shape}")
    diff = np.zeros_like(frames_float, dtype=np.float32)
    if frames_float.shape[0] > 1:
        delta = frames_float[1:] - frames_float[:-1]
        diff[1:] = delta * 0.5 + 0.5 if signed else np.abs(delta)
    elif signed:
        diff[0] = 0.5
    return diff


def compute_sobel_magnitude(frames: np.ndarray) -> np.ndarray:
    """Compute normalized Sobel gradient magnitude per frame (`uint8`, `[0, 255]`)."""
    seq = ensure_uint8_sequence(frames)
    edges = []
    for frame in seq:
        gx = cv2.Sobel(frame, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(frame, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        peak = float(mag.max())
        scaled = (mag * (255.0 / peak)) if peak > 1e-6 else mag
        edges.append(np.clip(np.rint(scaled), 0, 255).astype(np.uint8))
    return np.stack(edges, axis=0)


# ---------------------------------------------------------------------------
# 3. Synthetic Degradations & Spatial Restoration Filters (Guidelines Sec. 8)
# ---------------------------------------------------------------------------

def apply_degradation(
    frames: np.ndarray,
    method: str = "none",
    rng: np.random.Generator | None = None,
    severity: float = 1.0,
) -> np.ndarray:
    """Simulate challenging acquisition conditions on a `(T, H, W)` `uint8` clip."""
    seq = ensure_uint8_sequence(frames)
    if method == "none":
        return seq.copy()
    generator = rng if rng is not None else np.random.default_rng(42)

    if method == "gaussian_noise":
        sigma = 18.0 * severity
        noisy = seq.astype(np.float32) + generator.normal(0.0, sigma, size=seq.shape).astype(np.float32)
        return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)

    if method == "salt_pepper":
        prob = min(0.25, 0.04 * severity)
        out = seq.copy()
        draw = generator.random(seq.shape)
        out[draw < (prob / 2.0)] = 0
        out[draw > (1.0 - prob / 2.0)] = 255
        return out

    if method == "gaussian_blur":
        ksize = max(3, int(round(3 + 2 * severity)) | 1)
        sigma = 1.2 * severity
        return np.stack([cv2.GaussianBlur(f, (ksize, ksize), sigmaX=sigma) for f in seq], axis=0)

    if method == "motion_blur":
        ksize = max(3, int(round(5 * severity)) | 1)
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        kernel[ksize // 2, :] = 1.0 / ksize
        return np.stack([cv2.filter2D(f, -1, kernel) for f in seq], axis=0)

    if method == "low_contrast":
        alpha = max(0.2, 0.45 / max(severity, 0.5))
        compressed = (seq.astype(np.float32) - 128.0) * alpha + 128.0
        return np.clip(np.rint(compressed), 0, 255).astype(np.uint8)

    if method == "dark_illumination":
        return gamma_sequence(seq, gamma=1.8 * max(severity, 0.5))

    raise ValueError(f"Unknown degradation {method!r}. Expected one of {DEGRADATION_METHODS}")


def apply_restoration(frames: np.ndarray, method: str = "none") -> np.ndarray:
    """Apply spatial denoising or local contrast restoration to a degraded clip."""
    seq = ensure_uint8_sequence(frames)
    if method == "none":
        return seq.copy()
    if method == "gaussian_3x3":
        return np.stack([cv2.GaussianBlur(f, (3, 3), sigmaX=0.8) for f in seq], axis=0)
    if method == "median_3x3":
        return np.stack([cv2.medianBlur(f, 3) for f in seq], axis=0)
    if method == "median_5x5":
        return np.stack([cv2.medianBlur(f, 5) for f in seq], axis=0)
    if method == "clahe_restore":
        return clahe_sequence(seq, clip_limit=2.0, tile_grid_size=(4, 4))
    raise ValueError(f"Unknown restoration {method!r}. Expected one of {RESTORATION_METHODS}")


# ---------------------------------------------------------------------------
# 4. Clip-Consistent Training Augmentation
# ---------------------------------------------------------------------------

def augment_clip_consistent(
    frames: np.ndarray,
    rng: np.random.Generator,
    flip_prob: float = 0.5,
    max_shift_px: int = 3,
    intensity_jitter: float = 0.08,
) -> np.ndarray:
    """Apply identical spatial and intensity jitter to every frame of a training clip.

    Consistent parameters across all frames in an utterance word avoid injecting
    artificial frame-to-frame motion artefacts.
    """
    seq = ensure_uint8_sequence(frames)
    out = seq.copy()

    if rng.random() < flip_prob:
        out = out[:, :, ::-1].copy()

    if max_shift_px > 0:
        dx = int(rng.integers(-max_shift_px, max_shift_px + 1))
        dy = int(rng.integers(-max_shift_px, max_shift_px + 1))
        if dx != 0 or dy != 0:
            _, height, width = out.shape
            matrix = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
            out = np.stack(
                [
                    cv2.warpAffine(
                        frame,
                        matrix,
                        (width, height),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REFLECT_101,
                    )
                    for frame in out
                ],
                axis=0,
            )

    if intensity_jitter > 0:
        alpha = float(rng.uniform(1.0 - intensity_jitter, 1.0 + intensity_jitter))
        beta = float(rng.uniform(-intensity_jitter * 25.0, intensity_jitter * 25.0))
        adjusted = out.astype(np.float32) * alpha + beta
        out = np.clip(np.rint(adjusted), 0, 255).astype(np.uint8)

    return out


# ---------------------------------------------------------------------------
# 5. Quantitative Image Quality Metrics (MSE, PSNR, SSIM — Guidelines Sec. 8)
# ---------------------------------------------------------------------------

def compute_mse(reference: np.ndarray, target: np.ndarray) -> float:
    """Mean Squared Error between two `uint8` images or sequences."""
    ref = np.asarray(reference, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    if ref.shape != tgt.shape:
        raise ValueError(f"Shape mismatch in MSE: {ref.shape} vs {tgt.shape}")
    return float(np.mean((ref - tgt) ** 2))


def compute_psnr(reference: np.ndarray, target: np.ndarray, max_val: float = 255.0) -> float:
    """Peak Signal-to-Noise Ratio (dB) between two images or frame sequences."""
    mse = compute_mse(reference, target)
    if mse <= 1e-12:
        return float("inf")
    return float(10.0 * math.log10((max_val ** 2) / mse))


def _ssim_single_frame(ref_frame: np.ndarray, tgt_frame: np.ndarray) -> float:
    """Windowed Structural Similarity Index (Wang et al., 2004) for 2D `uint8` grayscale."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    x = ref_frame.astype(np.float64)
    y = tgt_frame.astype(np.float64)

    mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x2
    sigma_y2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y2
    sigma_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy

    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    return float(np.mean(numerator / denominator))


def compute_ssim(reference: np.ndarray, target: np.ndarray) -> float:
    """Mean SSIM across a 2D grayscale image or 3D `(T, H, W)` grayscale sequence."""
    ref = np.asarray(reference)
    tgt = np.asarray(target)
    if ref.shape != tgt.shape:
        raise ValueError(f"Shape mismatch in SSIM: {ref.shape} vs {tgt.shape}")
    if ref.ndim == 2:
        return _ssim_single_frame(ref, tgt)
    if ref.ndim == 3:
        return float(np.mean([_ssim_single_frame(r, t) for r, t in zip(ref, tgt)]))
    raise ValueError(f"Expected 2D or 3D grayscale input, got shape {ref.shape}")


def build_tensor_channels(
    frames_uint8: np.ndarray,
    include_frame_diff: bool = False,
    mean: tuple[float, ...] | None = None,
    std: tuple[float, ...] | None = None,
) -> np.ndarray:
    """Convert `(T, H, W)` `uint8` clip to `(T, C, H, W)` `float32` normalized array."""
    base = frames_uint8.astype(np.float32) / 255.0
    if include_frame_diff:
        diff = compute_frame_difference(base, signed=False)
        stacked = np.stack([base, diff], axis=1)  # (T, 2, H, W)
    else:
        stacked = base[:, np.newaxis, :, :]  # (T, 1, H, W)

    if mean is not None and std is not None:
        mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, -1, 1, 1)
        std_arr = np.maximum(np.asarray(std, dtype=np.float32).reshape(1, -1, 1, 1), 1e-6)
        stacked = (stacked - mean_arr) / std_arr
    return stacked.astype(np.float32)
