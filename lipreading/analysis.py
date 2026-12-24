"""CENG471 Image Processing Analysis & Visualization Module.

Generates publication-grade figures directly from processed GRID mouth clips
and experiment outputs for both the written technical report and presentation:
1. Intensity Transformations & Histogram/CDF Analysis (Weeks 5-7)
2. Temporal Frame Differencing |I_t - I_{t-1}|, Sobel Edges & Unsharp Masking (Weeks 4, 8-9)
3. Otsu Thresholding + Morphological Opening/Closing & Mouth Aperture Waveform A(t) (Weeks 6, 11)
4. Synthetic Degradations & Spatial Restoration Visual Panel with PSNR/SSIM (Weeks 8-9)
5. Model Architecture & Preprocessing Ablation Comparison Chart
6. Robustness Recovery Benchmark Chart (Accuracy, Macro F1, PSNR, SSIM)
7. Per-Class F1 Performance Across All 26 GRID Vocabulary Words
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lipreading.transforms import (  # noqa: E402
    apply_degradation,
    apply_preprocessing,
    apply_restoration,
    compute_frame_difference,
    compute_psnr,
    compute_sobel_magnitude,
    compute_ssim,
)


# Cohesive publication palette
NAVY = "#0F172A"
BLUE = "#2563EB"
TEAL = "#0D9488"
AMBER = "#D97706"
CORAL = "#DC2626"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
        }
    )


def _find_clip_for_word(processed_root: Path, speaker: str, word: str, min_frames: int = 7) -> Path:
    word_dir = processed_root / speaker / "arrays" / word
    candidates = sorted(word_dir.glob("*.npz"))
    if not candidates:
        raise FileNotFoundError(f"No clips found for {speaker}/{word} in {word_dir}")
    best = candidates[0]
    for path in candidates[:60]:
        with np.load(path) as data:
            n_frames = int(data["frames"].shape[0])
        if n_frames >= min_frames:
            return path
        if n_frames > 0:
            best = path
    return best


def _load_clip(path: Path) -> np.ndarray:
    with np.load(path) as data:
        return data["frames"].astype(np.uint8)


def extract_mouth_aperture_sequence(clip: np.ndarray) -> tuple[list[np.ndarray], list[float]]:
    """Segment the dark inner-mouth cavity across a clip using a clip-consistent threshold + morphology.

    Using a single clip-level dark threshold (derived from global Otsu & 18th percentile across all
    frames of the utterance) preserves true temporal opening/closing dynamics `A(t)`.
    """
    clahe_frames = apply_preprocessing(clip, method="clahe")
    h, w = clahe_frames.shape[1:]
    y0, y1 = int(h * 0.22), int(h * 0.78)
    x0, x1 = int(w * 0.18), int(w * 0.82)

    blurred_rois = [cv2.GaussianBlur(f[y0:y1, x0:x1], (3, 3), sigmaX=0.8) for f in clahe_frames]
    stacked = np.stack(blurred_rois, axis=0)
    otsu_t, _ = cv2.threshold(stacked.ravel(), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    fixed_t = min(int(otsu_t), int(np.percentile(stacked, 22)))

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 3))

    masks: list[np.ndarray] = []
    areas: list[float] = []
    for roi in blurred_rois:
        _, binary = cv2.threshold(roi, fixed_t, 255, cv2.THRESH_BINARY_INV)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_close)
        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[y0:y1, x0:x1] = cleaned
        masks.append(full_mask)
        areas.append(float(np.count_nonzero(cleaned)) / float(cleaned.size))
    return masks, areas


def plot_intensity_histogram_cdf(clip: np.ndarray, output_path: Path, clip_label: str) -> None:
    """Figure 1: Intensity transformations with paired histograms and CDF curves."""
    _set_style()
    mid_idx = len(clip) // 2
    methods = [
        ("raw", "Original (Raw)"),
        ("contrast_stretch", "Contrast Stretch\n(2%–98%)"),
        ("gamma_bright", "Gamma Transform\n($\\gamma = 0.7$)"),
        ("hist_eq", "Global Hist. Eq.\n(HE)"),
        ("clahe", "Local Adaptive\n(CLAHE 4×4)"),
    ]

    fig, axes = plt.subplots(2, len(methods), figsize=(14.5, 5.2), gridspec_kw={"height_ratios": [1.0, 1.15]})
    fig.suptitle(
        f"Intensity Transformations, Normalized Histograms & CDFs — Unseen Test Speaker s1 ('{clip_label}')",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )

    for col, (method, title) in enumerate(methods):
        proc = apply_preprocessing(clip, method=method)
        frame = proc[mid_idx]

        ax_img = axes[0, col]
        ax_img.imshow(frame, cmap="gray", vmin=0, vmax=255)
        ax_img.set_title(title, fontsize=10, fontweight="bold", color=NAVY, pad=6)
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        ax_img.set_xlabel(f"μ={frame.mean():.1f}, σ={frame.std():.1f}", fontsize=8.5, color=SLATE)

        ax_hist = axes[1, col]
        hist, _ = np.histogram(frame.ravel(), bins=64, range=(0, 256), density=True)
        bins = np.linspace(0, 255, 64)
        cdf = np.cumsum(hist)
        cdf = cdf / (cdf[-1] + 1e-12)

        ax_hist.fill_between(bins, hist, color=BLUE, alpha=0.35, label="Hist.")
        ax_hist.plot(bins, hist, color=BLUE, linewidth=1.2)
        ax_hist.set_xlim(0, 255)
        ax_hist.set_xlabel("Intensity (0–255)", fontsize=8.5, color=SLATE)
        if col == 0:
            ax_hist.set_ylabel("Density", fontsize=8.5, color=BLUE)
        ax_hist.tick_params(labelsize=7.5)
        ax_hist.grid(True, alpha=0.5)

        ax_cdf = ax_hist.twinx()
        ax_cdf.plot(bins, cdf, color=CORAL, linewidth=1.5, linestyle="-", label="CDF")
        ax_cdf.set_ylim(0, 1.05)
        if col == len(methods) - 1:
            ax_cdf.set_ylabel("CDF", fontsize=8.5, color=CORAL)
        else:
            ax_cdf.set_yticklabels([])
        ax_cdf.tick_params(labelsize=7.5, colors=CORAL)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_temporal_diff_sobel_unsharp(clip: np.ndarray, output_path: Path, clip_label: str) -> None:
    """Figure 2: Temporal frame sequence showing CLAHE, |I_t - I_{t-1}|, Sobel, and Unsharp."""
    _set_style()
    n_show = min(6, len(clip))
    indices = np.linspace(0, len(clip) - 1, n_show).round().astype(int)

    clahe_seq = apply_preprocessing(clip, method="clahe")
    diff_seq = np.clip(
        np.rint(compute_frame_difference(clahe_seq.astype(np.float32) / 255.0) * 255.0),
        0,
        255,
    ).astype(np.uint8)
    sobel_seq = compute_sobel_magnitude(clahe_seq)
    unsharp_seq = apply_preprocessing(clip, method="unsharp")

    rows_data = [
        (clahe_seq, "CLAHE Frame $I_t$", "gray"),
        (diff_seq, "Frame Diff $|I_t - I_{t-1}|$", "inferno"),
        (sobel_seq, "Sobel Gradient $|\\nabla I_t|$", "magma"),
        (unsharp_seq, "Unsharp Masking", "gray"),
    ]

    fig, axes = plt.subplots(len(rows_data), n_show, figsize=(13.5, 6.2))
    fig.suptitle(
        f"Spatiotemporal Lip Representations Across Utterance Frames — Speaker s1 ('{clip_label}')",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )

    for r_idx, (seq, row_title, cmap) in enumerate(rows_data):
        for c_idx, frame_idx in enumerate(indices):
            ax = axes[r_idx, c_idx]
            vmax = 255 if cmap == "gray" else max(40, int(np.percentile(seq, 99)))
            ax.imshow(seq[frame_idx], cmap=cmap, vmin=0, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(f"t = {frame_idx} ({frame_idx * 40} ms)", fontsize=9.5, fontweight="bold", color=NAVY)
            if c_idx == 0:
                ax.set_ylabel(row_title, fontsize=9.5, fontweight="bold", color=NAVY, rotation=0, ha="right", va="center", labelpad=12)

    fig.tight_layout(rect=[0.12, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_morphology_aperture_waveform(
    clip_a: np.ndarray,
    label_a: str,
    clip_b: np.ndarray,
    label_b: str,
    output_path: Path,
) -> None:
    """Figure 3: Morphological mouth-cavity segmentation and aperture waveform A(t)."""
    _set_style()
    masks_a, areas_a = extract_mouth_aperture_sequence(clip_a)
    masks_b, areas_b = extract_mouth_aperture_sequence(clip_b)

    fig = plt.figure(figsize=(13.5, 5.4))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 1.35], hspace=0.38, wspace=0.14)
    fig.suptitle(
        "Thresholding & Morphological Mouth-Aperture Extraction — Opening/Closing + Area Waveform A(t)",
        fontsize=12.5,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )

    # Top row: 3 frames of word A (frame + mask overlay) and 3 frames of word B
    for offset, (clip, masks, lbl, color) in enumerate(
        [(clip_a, masks_a, label_a, BLUE), (clip_b, masks_b, label_b, TEAL)]
    ):
        idxs = np.linspace(0, len(clip) - 1, 3).round().astype(int)
        for k, f_idx in enumerate(idxs):
            ax = fig.add_subplot(gs[0, offset * 3 + k])
            rgb = cv2.cvtColor(apply_preprocessing(clip[f_idx : f_idx + 1], "clahe")[0], cv2.COLOR_GRAY2RGB)
            overlay = rgb.copy()
            mask = masks[f_idx] > 0
            overlay[mask] = [239, 68, 68] if offset == 0 else [13, 148, 136]
            blended = cv2.addWeighted(rgb, 0.55, overlay, 0.45, 0)
            ax.imshow(blended)
            ax.set_title(f"'{lbl}' t={f_idx}", fontsize=9.5, fontweight="bold", color=color)
            ax.set_xticks([])
            ax.set_yticks([])

    # Bottom row: A(t) normalized aperture curve
    ax_wave = fig.add_subplot(gs[1, :])
    t_a = np.linspace(0.0, 1.0, len(areas_a))
    t_b = np.linspace(0.0, 1.0, len(areas_b))
    ax_wave.plot(t_a, [a * 100 for a in areas_a], marker="o", linewidth=2.4, color=BLUE, label=f"Word '{label_a}' ({len(areas_a)} frames)")
    ax_wave.fill_between(t_a, [a * 100 for a in areas_a], color=BLUE, alpha=0.12)
    ax_wave.plot(t_b, [b * 100 for b in areas_b], marker="s", linewidth=2.4, color=TEAL, label=f"Word '{label_b}' ({len(areas_b)} frames)")
    ax_wave.fill_between(t_b, [b * 100 for b in areas_b], color=TEAL, alpha=0.12)
    ax_wave.set_xlabel("Normalized Utterance Time (0 = Word Start, 1 = Word End)", fontsize=10, color=NAVY)
    ax_wave.set_ylabel("Mouth Cavity Area A(t) [% of ROI]", fontsize=10, color=NAVY)
    ax_wave.set_title("Temporal Mouth-Opening Dynamics Extracted via Otsu + Morphological Opening/Closing", fontsize=10.5, fontweight="bold", color=NAVY)
    ax_wave.grid(True, alpha=0.6)
    ax_wave.legend(frameon=True, fontsize=9.5)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.89, bottom=0.11)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_degradation_restoration_panel(clip: np.ndarray, output_path: Path, clip_label: str) -> None:
    """Figure 4: Visual grid of synthetic degradations and spatial filter restorations with PSNR/SSIM."""
    _set_style()
    mid = len(clip) // 2
    clean_frame = clip[mid]
    rng = np.random.default_rng(42)

    sp_clip = apply_degradation(clip, "salt_pepper", rng=rng, severity=1.0)
    sp_gauss = apply_restoration(sp_clip, "gaussian_3x3")
    sp_med = apply_restoration(sp_clip, "median_3x3")

    gn_clip = apply_degradation(clip, "gaussian_noise", rng=np.random.default_rng(43), severity=1.0)
    gn_gauss = apply_restoration(gn_clip, "gaussian_3x3")

    lc_clip = apply_degradation(clip, "low_contrast", rng=np.random.default_rng(44), severity=1.0)
    lc_clahe = apply_restoration(lc_clip, "clahe_restore")

    panels = [
        (clean_frame, "Clean Original", None),
        (sp_clip[mid], "Salt & Pepper\n(Degraded)", clean_frame),
        (sp_gauss[mid], "S&P + Gaussian 3×3\n(Linear Filter)", clean_frame),
        (sp_med[mid], "S&P + Median 3×3\n(Non-Linear Best)", clean_frame),
        (gn_clip[mid], "Gaussian Noise\n(σ = 18)", clean_frame),
        (gn_gauss[mid], "Gauss + Gaussian 3×3\n(Linear Best)", clean_frame),
        (lc_clip[mid], "Low Contrast\n(α = 0.45)", clean_frame),
        (lc_clahe[mid], "Low Contrast + CLAHE\n(Local Recovery)", clean_frame),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.4))
    fig.suptitle(
        f"Synthetic Degradations & Classical Spatial Restoration — Speaker s1 ('{clip_label}')",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )

    for ax, (img, title, ref) in zip(axes.flat, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=9.5, fontweight="bold", color=NAVY, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        if ref is None:
            ax.set_xlabel("Reference (SSIM = 1.000)", fontsize=8.8, color=TEAL, fontweight="bold", labelpad=5)
        else:
            psnr = compute_psnr(ref, img)
            ssim = compute_ssim(ref, img)
            color = TEAL if ssim >= 0.90 else (AMBER if ssim >= 0.65 else CORAL)
            ax.set_xlabel(f"PSNR={psnr:.1f} dB | SSIM={ssim:.3f}", fontsize=8.8, color=color, fontweight="bold", labelpad=5)

    fig.subplots_adjust(left=0.03, right=0.98, top=0.87, bottom=0.07, hspace=0.48, wspace=0.12)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_model_comparison(runs_root: Path, output_path: Path) -> None:
    """Figure 5: Grouped bar chart comparing the 3 trained models on unseen test speaker s1."""
    _set_style()
    entries = [
        ("CNN Baseline\n(Raw Pixels)", runs_root / "cnn_baseline_raw" / "test_report.json"),
        ("CNN–LSTM\n(Raw Pixels)", runs_root / "cnn_lstm_raw" / "test_report.json"),
        ("CNN–LSTM\n(CLAHE + |ΔI|)", runs_root / "cnn_lstm_clahe_diff" / "test_report.json"),
    ]
    names, accs, top3s, f1s = [], [], [], []
    for label, path in entries:
        r = json.loads(path.read_text(encoding="utf-8"))
        names.append(label)
        accs.append(r["test_accuracy"] * 100.0)
        top3s.append(r["test_top3_accuracy"] * 100.0)
        f1s.append(r["test_macro_f1"] * 100.0)

    x = np.arange(len(names))
    w = 0.24
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    b1 = ax.bar(x - w, accs, width=w, color=BLUE, label="Top-1 Accuracy (%)")
    b2 = ax.bar(x, top3s, width=w, color=TEAL, label="Top-3 Accuracy (%)")
    b3 = ax.bar(x + w, f1s, width=w, color=AMBER, label="Macro F1 (×100)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=NAVY)

    ax.axhline(100.0 / 26.0, color=CORAL, linestyle=":", linewidth=1.4, label="Random Chance (3.85%)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10.5, fontweight="bold", color=NAVY)
    ax.set_ylabel("Score (%) — Unseen Test Speaker s1", fontsize=10.5, color=NAVY)
    ax.set_ylim(0, 74)
    ax.set_title("Impact of Temporal Modeling (LSTM) & Classical Image Processing (CLAHE + Frame Diff)", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax.grid(axis="y", alpha=0.6)
    ax.legend(frameon=True, fontsize=9.5, loc="upper left")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_robustness_recovery(robustness_csv: Path, output_path: Path) -> None:
    """Figure 6: Grouped comparison of degradation impact and spatial filter recovery."""
    _set_style()
    rows = list(csv.DictReader(robustness_csv.open("r", encoding="utf-8")))
    by_key = {(r["degradation"], r["restoration"]): r for r in rows}

    groups = [
        ("Salt & Pepper", [("No Filter", "salt_pepper", "none", CORAL), ("Gaussian 3×3", "salt_pepper", "gaussian_3x3", AMBER), ("Median 3×3", "salt_pepper", "median_3x3", TEAL)]),
        ("Gaussian Noise", [("No Filter", "gaussian_noise", "none", CORAL), ("Median 3×3", "gaussian_noise", "median_3x3", AMBER), ("Gaussian 3×3", "gaussian_noise", "gaussian_3x3", BLUE)]),
        ("Low Contrast", [("No Filter", "low_contrast", "none", CORAL), ("CLAHE Restore", "low_contrast", "clahe_restore", TEAL)]),
        ("Dark Lighting", [("Built-in CLAHE", "dark_illumination", "none", BLUE), ("Double CLAHE", "dark_illumination", "clahe_restore", CORAL)]),
    ]
    clean_acc = float(by_key[("none", "none")]["accuracy"]) * 100.0

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.3), sharey=True)
    fig.suptitle(
        "Robustness to Visual Degradations & Classical Spatial Filter Recovery (Unseen Test Speaker s1)",
        fontsize=12.5,
        fontweight="bold",
        color=NAVY,
        y=0.99,
    )

    for ax, (title, items) in zip(axes, groups):
        labels = [it[0] for it in items]
        vals = [float(by_key[(it[1], it[2])]["accuracy"]) * 100.0 for it in items]
        psnrs = [by_key[(it[1], it[2])]["psnr_db"] for it in items]
        colors = [it[3] for it in items]

        bars = ax.bar(range(len(items)), vals, color=colors, width=0.58)
        ax.axhline(clean_acc, color=NAVY, linestyle="--", linewidth=1.2, alpha=0.75, label=f"Clean ({clean_acc:.1f}%)")
        for bar, v, p in zip(bars, vals, psnrs):
            p_str = f"\n{float(p):.1f} dB" if p not in ("", "None", None) else ""
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}%{p_str}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=NAVY)
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels(labels, fontsize=8.8, fontweight="bold", color=NAVY, rotation=10)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=NAVY)
        ax.set_ylim(0, 54)
        ax.grid(axis="y", alpha=0.5)

    axes[0].set_ylabel("Test Top-1 Accuracy (%)", fontsize=10, color=NAVY)
    axes[0].legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_per_class_f1(per_class_csv: Path, output_path: Path) -> None:
    """Figure 7: Horizontal bar chart of per-class F1 scores across all 26 GRID words."""
    _set_style()
    rows = list(csv.DictReader(per_class_csv.open("r", encoding="utf-8")))
    rows.sort(key=lambda r: float(r["f1"]), reverse=True)

    labels = [r["label"] for r in rows]
    f1s = [float(r["f1"]) for r in rows]
    colors = [TEAL if v >= 0.50 else (BLUE if v >= 0.25 else (AMBER if v >= 0.10 else CORAL)) for v in f1s]

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    bars = ax.bar(range(len(labels)), f1s, color=colors, width=0.72)
    ax.axhline(float(np.mean(f1s)), color=NAVY, linestyle="--", linewidth=1.3, label=f"Macro F1 Mean ({np.mean(f1s):.3f})")

    for bar, v in zip(bars, f1s):
        if v >= 0.10:
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color=NAVY, fontweight="bold")

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=42, ha="right", fontsize=9.2, fontweight="bold", color=NAVY)
    ax.set_ylabel("Test F1-Score (Unseen Speaker s1)", fontsize=10, color=NAVY)
    ax.set_ylim(0, 0.96)
    ax.set_title("Per-Word F1-Score Breakdown Across 26 GRID Vocabulary Words (CNN–LSTM CLAHE + |ΔI|)", fontsize=11.5, fontweight="bold", color=NAVY)
    ax.grid(axis="y", alpha=0.5)
    ax.legend(frameon=True, fontsize=9.5)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def generate_all_figures(
    processed_root: Path = Path("data/processed"),
    runs_root: Path = Path("runs"),
    output_dir: Path = Path("figures"),
    speaker: str = "s1",
) -> dict[str, str]:
    """Generate the complete CENG471 analysis figure suite."""
    output_dir.mkdir(parents=True, exist_ok=True)
    blue_path = _find_clip_for_word(processed_root, speaker, "blue", min_frames=7)
    please_path = _find_clip_for_word(processed_root, speaker, "please", min_frames=8)
    blue_clip = _load_clip(blue_path)
    please_clip = _load_clip(please_path)

    outputs: dict[str, Path] = {
        "fig1_intensity_histogram_cdf": output_dir / "fig1_intensity_histogram_cdf.png",
        "fig2_temporal_diff_sobel_unsharp": output_dir / "fig2_temporal_diff_sobel_unsharp.png",
        "fig3_morphology_aperture_waveform": output_dir / "fig3_morphology_aperture_waveform.png",
        "fig4_degradation_restoration_panel": output_dir / "fig4_degradation_restoration_panel.png",
        "fig5_model_comparison": output_dir / "fig5_model_comparison.png",
        "fig6_robustness_recovery": output_dir / "fig6_robustness_recovery.png",
        "fig7_per_class_f1": output_dir / "fig7_per_class_f1.png",
    }

    plot_intensity_histogram_cdf(blue_clip, outputs["fig1_intensity_histogram_cdf"], clip_label="blue")
    plot_temporal_diff_sobel_unsharp(please_clip, outputs["fig2_temporal_diff_sobel_unsharp"], clip_label="please")
    plot_morphology_aperture_waveform(blue_clip, "blue", please_clip, "please", outputs["fig3_morphology_aperture_waveform"])
    plot_degradation_restoration_panel(blue_clip, outputs["fig4_degradation_restoration_panel"], clip_label="blue")

    if (runs_root / "cnn_baseline_raw" / "test_report.json").is_file() and (runs_root / "cnn_lstm_clahe_diff" / "test_report.json").is_file():
        plot_model_comparison(runs_root, outputs["fig5_model_comparison"])
    if (runs_root / "cnn_lstm_clahe_diff" / "robustness_results.csv").is_file():
        plot_robustness_recovery(runs_root / "cnn_lstm_clahe_diff" / "robustness_results.csv", outputs["fig6_robustness_recovery"])
    if (runs_root / "cnn_lstm_clahe_diff" / "per_class_metrics.csv").is_file():
        plot_per_class_f1(runs_root / "cnn_lstm_clahe_diff" / "per_class_metrics.csv", outputs["fig7_per_class_f1"])

    return {k: str(v.resolve()) for k, v in outputs.items() if v.is_file()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CENG471 image processing analysis figures.")
    parser.add_argument("--processed-root", type=Path, default=Path("data/processed"))
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    parser.add_argument("--speaker", default="s1")
    args = parser.parse_args()

    generated = generate_all_figures(
        processed_root=args.processed_root,
        runs_root=args.runs_root,
        output_dir=args.output_dir,
        speaker=args.speaker,
    )
    print(json.dumps(generated, indent=2))


if __name__ == "__main__":
    main()
