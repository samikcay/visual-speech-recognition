"""LipSense — Continuous Live Camera Lip Reading & CENG471 Presentation Demo.

Default view: Simple, continuous hands-free camera lip reading.
- Tracks lips continuously and resamples variable night/indoor webcam frame rates onto an exact 25.0 fps grid.
- Strips leading/trailing closed-mouth frames so GRID's sentence-final silence bias ('now'/'again') is eliminated.
- Tightens lip ROI to exclude nostrils/beard margins and suppresses webcam sensor grain before CLAHE.
- Includes 1-click Personal Lip Calibration (few-shot 256-D CNN-LSTM temporal embedding prototypes) so a new
  speaker with facial hair or room lighting can adapt the recognizer to their own face in ~30 seconds.

Launch:
    python demo.py
Open:
    http://localhost:8501
"""

from __future__ import annotations

import atexit
import base64
from collections import deque
import io
import json
import math
from pathlib import Path
import tempfile
import threading
import time
from typing import Any

import cv2
from flask import Flask, Response, jsonify, render_template_string, request, send_from_directory
import numpy as np
from PIL import Image
import torch
from torch.nn.utils.rnn import pack_padded_sequence

from lipreading.analysis import extract_mouth_aperture_sequence
from lipreading.engine import _load_clip_frames, resolve_device
from lipreading.models import create_model, encode_valid_frames
from lipreading.transforms import (
    apply_degradation,
    apply_preprocessing,
    apply_restoration,
    build_tensor_channels,
    compute_frame_difference,
    compute_psnr,
    compute_ssim,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data" / "processed"
RAW_VIDEO_ROOT = PROJECT_ROOT / "data" / "raw" / "video"
LANDMARKER_PATH = PROJECT_ROOT / "data" / "models" / "face_landmarker.task"
CALIBRATION_PATH = PROJECT_ROOT / "data" / "live_calibration.json"
RUNS_ROOT = PROJECT_ROOT / "runs"
FIG_ROOT = PROJECT_ROOT / "figures"

MODEL_REGISTRY = [
    ("BiCNN–LSTM (CLAHE + |ΔI|)", "Proposed IP", RUNS_ROOT / "cnn_lstm_clahe_diff" / "best.pt", "#2563EB"),
    ("BiCNN–LSTM (Raw Video)", "Temporal", RUNS_ROOT / "cnn_lstm_raw" / "best.pt", "#0284C7"),
    ("CNN Baseline (Static Avg)", "Baseline", RUNS_ROOT / "cnn_baseline_raw" / "best.pt", "#D97706"),
]

DEGRADATION_PILLS = [
    ("none", "Temiz"),
    ("salt_pepper", "Tuz-Biber Gürültüsü"),
    ("gaussian_noise", "Gauss Gürültüsü"),
    ("low_contrast", "Düşük Kontrast"),
    ("dark_illumination", "Karanlık Işık"),
]

RESTORATION_PILLS = [
    ("none", "Filtresiz"),
    ("median_3x3", "Medyan 3×3"),
    ("gaussian_3x3", "Gauss 3×3"),
    ("clahe_restore", "CLAHE İyileştirme"),
]

STORY_STEPS = [
    {
        "id": "please_ip",
        "num": "1",
        "label": "Unseen Speaker (please)",
        "word": "please",
        "sample_idx": 1,
        "degradation": "none",
        "restoration": "none",
    },
    {
        "id": "sp_attack",
        "num": "2",
        "label": "Salt & Pepper Attack",
        "word": "please",
        "sample_idx": 1,
        "degradation": "salt_pepper",
        "restoration": "none",
    },
    {
        "id": "sp_rescue",
        "num": "3",
        "label": "Median 3×3 Rescue",
        "word": "please",
        "sample_idx": 1,
        "degradation": "salt_pepper",
        "restoration": "median_3x3",
    },
    {
        "id": "lstm_set",
        "num": "4",
        "label": "Temporal + IP (set)",
        "word": "set",
        "sample_idx": 0,
        "degradation": "none",
        "restoration": "none",
    },
    {
        "id": "low_contrast",
        "num": "5",
        "label": "Contrast Fix (CLAHE)",
        "word": "place",
        "sample_idx": 2,
        "degradation": "low_contrast",
        "restoration": "clahe_restore",
    },
]

RECOMMENDED_LIVE_WORDS = [
    "blue", "white", "please", "seven", "zero", "green",
    "place", "soon", "three", "eight", "nine", "again",
]
QUICK_CALIBRATION_WORDS = ["blue", "white", "please", "seven", "zero", "green", "place", "lay"]
OTHER_LIVE_WORDS = [
    "lay", "bin", "set", "red", "four", "five",
    "six", "one", "two", "now", "with", "by", "in", "at",
]
ALL_VOCAB_WORDS = sorted(RECOMMENDED_LIVE_WORDS + OTHER_LIVE_WORDS)

SENSITIVITY_PRESETS = {
    "low": {"onset": 0.92, "offset": 0.50},
    "normal": {"onset": 0.58, "offset": 0.32},
    "high": {"onset": 0.40, "offset": 0.22},
}

app = Flask(__name__)

MODELS: list[dict[str, Any]] = []
CLIPS_BY_WORD: dict[str, list[Path]] = {}
INFER_LOCK = threading.Lock()


def load_resources() -> None:
    global MODELS, CLIPS_BY_WORD
    device = resolve_device("auto")
    MODELS = []
    for name, role, ckpt_path, accent in MODEL_REGISTRY:
        if not ckpt_path.is_file():
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        vocab = ckpt["vocab"]
        id_to_label = {int(v): k for k, v in vocab.items()}
        model = create_model(
            arch=cfg["arch"],
            num_classes=len(vocab),
            in_channels=2 if cfg.get("include_frame_diff", False) else 1,
            embedding_dim=int(cfg["embedding_dim"]),
            hidden_dim=int(cfg["hidden_dim"]),
            num_layers=int(cfg["num_layers"]),
            bidirectional=bool(cfg.get("bidirectional", False)),
            dropout=float(cfg["dropout"]),
        ).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        MODELS.append(
            {
                "name": name,
                "role": role,
                "accent": accent,
                "model": model,
                "config": cfg,
                "vocab": vocab,
                "id_to_label": id_to_label,
                "mean": tuple(ckpt["normalization"]["mean"]),
                "std": tuple(ckpt["normalization"]["std"]),
                "device": device,
            }
        )

    arrays_root = DATA_ROOT / "s6" / "arrays"
    if not arrays_root.is_dir():
        arrays_root = DATA_ROOT / "s10" / "arrays"
    CLIPS_BY_WORD = {}
    if arrays_root.is_dir():
        all_dirs = {p.name: sorted(p.glob("*.npz"))[:40] for p in sorted(arrays_root.iterdir()) if p.is_dir()}
        for w in sorted(all_dirs):
            if all_dirs[w]:
                CLIPS_BY_WORD[w] = all_dirs[w]


@torch.no_grad()
def _forward_bundle(bundle: dict[str, Any], frames_uint8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(softmax_probs, l2_normalized_penultimate_embedding)` for one clip."""
    cfg = bundle["config"]
    processed = apply_preprocessing(frames_uint8, method=cfg["preprocess"])
    channels = build_tensor_channels(
        processed,
        include_frame_diff=bool(cfg.get("include_frame_diff", False)),
        mean=bundle["mean"],
        std=bundle["std"],
    )
    device = bundle["device"]
    tensor = torch.from_numpy(channels).unsqueeze(0).to(device)
    lengths = torch.tensor([channels.shape[0]], dtype=torch.long, device=device)
    mask = torch.ones((1, channels.shape[0]), dtype=torch.bool, device=device)

    model = bundle["model"]
    with INFER_LOCK:
        seq_features = encode_valid_frames(model.encoder, tensor, mask)
        if cfg["arch"] == "cnn_lstm":
            packed = pack_padded_sequence(seq_features, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, (h_n, _) = model.lstm(packed)
            feat = torch.cat([h_n[-2], h_n[-1]], dim=-1) if getattr(model, "bidirectional", False) else h_n[-1]
            logits = model.classifier(feat)
        else:
            denom = lengths.to(dtype=seq_features.dtype).clamp_min(1.0).unsqueeze(1)
            feat = seq_features.sum(dim=1) / denom
            logits = model.classifier(feat)

    probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
    emb = feat.squeeze(0).cpu().numpy().astype(np.float32)
    emb /= max(1e-8, float(np.linalg.norm(emb)))
    return probs, emb


@torch.no_grad()
def infer_model(bundle: dict[str, Any], frames_uint8: np.ndarray, top_k: int = 4) -> list[dict[str, Any]]:
    probs, _ = _forward_bundle(bundle, frames_uint8)
    top_indices = np.argsort(probs)[::-1][:top_k]
    return [{"word": bundle["id_to_label"][int(i)], "prob": round(float(probs[int(i)]), 4)} for i in top_indices]


@torch.no_grad()
def extract_live_features_and_zero_shot(frames_uint8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract 256-D joint LSTM unit embedding + balanced zero-shot probabilities on webcam input.

    Applies mild 3x3 Gaussian pre-smoothing (`sigma=0.65`) to suppress webcam sensor grain and
    high-frequency facial-hair aliasing before CLAHE, and balances CLAHE+|ΔI| LSTM (50%) with
    Raw grayscale LSTM (50%) across native and time-normalized durations.
    """
    smoothed = np.stack([cv2.GaussianBlur(f, (3, 3), sigmaX=0.65) for f in frames_uint8], axis=0)

    variants = [smoothed]
    if smoothed.shape[0] >= 11:
        # Also evaluate an 8-frame resampled view matching GRID's mid-sentence word duration (6-9 frames)
        idx = np.linspace(0, smoothed.shape[0] - 1, 8).round().astype(int)
        variants.append(smoothed[idx])

    primary = MODELS[0]
    secondary = next((m for m in MODELS[1:] if m["config"]["arch"] == "cnn_lstm"), None)

    accum_probs = np.zeros(len(primary["id_to_label"]), dtype=np.float64)
    emb_parts: list[np.ndarray] = []

    for v_idx, clip_var in enumerate(variants):
        p_main, e_main = _forward_bundle(primary, clip_var)
        if secondary is not None:
            p_sec, e_sec = _forward_bundle(secondary, clip_var)
            blended = 0.50 * p_main + 0.50 * p_sec
            if v_idx == 0:
                emb_parts.extend([e_main, e_sec])
        else:
            blended = p_main
            if v_idx == 0:
                emb_parts.append(e_main)
        accum_probs += blended

    zero_shot_probs = (accum_probs / len(variants)).astype(np.float64)
    joint_emb = np.concatenate(emb_parts, axis=0).astype(np.float32)
    joint_emb /= max(1e-8, float(np.linalg.norm(joint_emb)))
    return zero_shot_probs, joint_emb


class SpeakerCalibrationStore:
    """Few-shot personal lip prototype adapter stored locally in `data/live_calibration.json`."""

    def __init__(self, path: Path = CALIBRATION_PATH) -> None:
        self.path = path
        self.prototypes: dict[str, list[np.ndarray]] = {}
        self.load()

    def load(self) -> None:
        if not self.path.is_file():
            self.prototypes = {}
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            loaded: dict[str, list[np.ndarray]] = {}
            for word, vecs in raw.get("prototypes", {}).items():
                arrs = [np.asarray(v, dtype=np.float32) for v in vecs if len(v) > 0]
                if arrs:
                    loaded[word] = arrs
            self.prototypes = loaded
        except Exception:
            self.prototypes = {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "prototypes": {w: [v.tolist() for v in vecs[-6:]] for w, vecs in sorted(self.prototypes.items())},
        }
        self.path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    def add_sample(self, word: str, embedding: np.ndarray) -> None:
        vec = np.asarray(embedding, dtype=np.float32)
        vec /= max(1e-8, float(np.linalg.norm(vec)))
        self.prototypes.setdefault(word, []).append(vec)
        if len(self.prototypes[word]) > 6:
            self.prototypes[word] = self.prototypes[word][-6:]
        self.save()

    def clear(self) -> None:
        self.prototypes = {}
        if self.path.is_file():
            self.path.unlink(missing_ok=True)

    def calibrated_counts(self) -> dict[str, int]:
        return {w: len(vecs) for w, vecs in self.prototypes.items() if vecs}

    def score_with_calibration(
        self,
        zero_shot_probs: np.ndarray,
        embedding: np.ndarray,
        vocab: dict[str, int],
    ) -> tuple[np.ndarray, bool]:
        """Combine zero-shot probabilities with personal cosine-similarity prototypes."""
        active = {w: vecs for w, vecs in self.prototypes.items() if vecs and w in vocab}
        if not active:
            return zero_shot_probs, False

        emb = np.asarray(embedding, dtype=np.float32)
        emb /= max(1e-8, float(np.linalg.norm(emb)))

        # verify embedding dimension compatibility
        first_vec = next(iter(active.values()))[0]
        if first_vec.shape != emb.shape:
            return zero_shot_probs, False

        sims: dict[str, float] = {}
        for word, vecs in active.items():
            mat = np.stack(vecs, axis=0)
            dots = mat @ emb
            sims[word] = float(0.65 * dots.max() + 0.35 * dots.mean())

        best_sim = max(sims.values())
        if best_sim < 0.42:
            return zero_shot_probs, False

        # Temperature-scaled prototype softmax + pretrained prior
        logits = np.full(len(vocab), -1e4, dtype=np.float64)
        for word, sim_val in sims.items():
            idx = vocab[word]
            prior = math.log(float(zero_shot_probs[idx]) + 1e-3)
            logits[idx] = (sim_val / 0.065) + 0.22 * prior

        # Allow uncalibrated words a mild chance only if prototype match is weak
        if len(active) < len(vocab) and best_sim < 0.68:
            uncal_boost = math.log(max(1e-4, 1.0 - best_sim))
            for word, idx in vocab.items():
                if word not in active:
                    logits[idx] = (0.55 / 0.065) + math.log(float(zero_shot_probs[idx]) + 1e-4) + uncal_boost

        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        return probs, True


def trim_active_speech_window(
    mouths: np.ndarray,
    min_frames: int = 7,
    max_frames: int = 15,
) -> tuple[int, int]:
    """Isolate the active spoken-word window from a longer 25-fps webcam/video capture."""
    total = int(mouths.shape[0])
    if total <= max_frames:
        return 0, total

    h, w = mouths.shape[1:]
    roi = mouths[:, int(h * 0.18) : int(h * 0.82), int(w * 0.16) : int(w * 0.84)].astype(np.float32)
    diffs = np.abs(roi[1:] - roi[:-1]).mean(axis=(1, 2))
    energy = np.concatenate([[diffs[0]], diffs])
    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
    smooth = np.convolve(energy, kernel, mode="same")

    low_e = float(np.percentile(smooth, 15))
    high_e = float(smooth.max())
    if high_e - low_e < 0.35:
        mid = total // 2
        half = min(total, 10) // 2
        return max(0, mid - half), min(total, mid - half + 10)

    thr = low_e + 0.28 * (high_e - low_e)
    peak = int(np.argmax(smooth))
    left = peak
    while left > 0 and smooth[left - 1] >= thr:
        left -= 1
    right = peak + 1
    while right < total and smooth[right] >= thr:
        right += 1

    start = max(0, left - 1)
    end = min(total, right + 1)

    if end - start > max_frames:
        best_s = start
        best_score = -1.0
        for s in range(start, end - max_frames + 1):
            score = float(smooth[s : s + max_frames].sum())
            if score > best_score:
                best_score = score
                best_s = s
        start, end = best_s, best_s + max_frames
    elif end - start < min_frames:
        target = min(total, min_frames)
        center = (start + end) // 2
        start = max(0, min(center - target // 2, total - target))
        end = start + target

    return int(start), int(end)


def compute_utterance_mouth_crop(
    gray_frames: list[np.ndarray],
    lip_points_seq: list[np.ndarray],
) -> np.ndarray:
    """Crop `(T, 64, 96)` mouth sequence excluding upper nostrils while preserving full jaw opening."""
    height, width = gray_frames[0].shape[:2]
    points = np.concatenate(lip_points_seq, axis=0)
    low, high = points.min(axis=0), points.max(axis=0)

    # Size primarily from horizontal lip span (1.48x) and tighter vertical bound (1.65x)
    # so wide isolated mouth openings do not zoom out into nostrils and chin beard.
    span_x = float(high[0] - low[0])
    span_y = float(high[1] - low[1])
    center_x = float((low[0] + high[0]) * 0.5)
    center_y = float((low[1] + high[1]) * 0.5 + 0.04 * span_y)

    raw_w = max(48.0, span_x * 1.48, span_y * 1.65)
    crop_width = min(width, int(math.ceil(raw_w / 3.0) * 3))
    crop_height = min(height, max(32, (crop_width * 2) // 3))

    left = min(max(round(center_x - crop_width / 2.0), 0), width - crop_width)
    top = min(max(round(center_y - crop_height / 2.0), 0), height - crop_height)

    return np.stack(
        [
            cv2.resize(
                frame[top : top + crop_height, left : left + crop_width],
                (96, 64),
                interpolation=cv2.INTER_AREA,
            )
            for frame in gray_frames
        ],
        axis=0,
    )


def _trim_and_resample_25fps(
    captured: list[tuple[float, np.ndarray, np.ndarray, float]],
) -> tuple[list[np.ndarray], list[np.ndarray], float]:
    """Strip leading/trailing closed-mouth frames and resample onto an exact 25.0 fps timeline.

    Eliminates both:
    1) GRID sentence-final silence bias ('now'/'again') caused by closed-mouth tail frames, and
    2) Night/indoor webcam auto-exposure slowdown (12-15 fps -> resampled to exact 40ms steps).
    """
    acts = np.array([item[3] for item in captured], dtype=np.float32)
    peak = float(acts.max())
    active_idx = np.flatnonzero(acts >= max(0.35, 0.30 * peak))
    if active_idx.size >= 2:
        first = max(0, int(active_idx[0]))
        last = min(len(captured) - 1, int(active_idx[-1]))
        trimmed = captured[first : last + 1]
    else:
        trimmed = captured

    if len(trimmed) < 3:
        trimmed = captured

    t0 = trimmed[0][0]
    t1 = trimmed[-1][0]
    duration = t1 - t0

    # If timestamps come from synthetic fast unit tests (duration < 0.08s), keep native frames
    if duration < 0.08:
        return [x[1] for x in trimmed], [x[2] for x in trimmed], len(trimmed) * 0.04

    num_25fps = max(5, min(16, int(round(duration * 25.0)) + 1))
    sample_times = np.linspace(t0, t1, num_25fps)
    src_times = np.array([x[0] for x in trimmed], dtype=np.float64)

    gray_out: list[np.ndarray] = []
    pts_out: list[np.ndarray] = []
    for st in sample_times:
        nearest = int(np.argmin(np.abs(src_times - st)))
        gray_out.append(trimmed[nearest][1])
        pts_out.append(trimmed[nearest][2])

    return gray_out, pts_out, float(duration)


def _to_gif_uri(
    rgb_frames: list[np.ndarray],
    fps: int = 16,
    size: tuple[int, int] = (240, 160),
    end_pause_ms: int = 550,
) -> str:
    pil_frames = [Image.fromarray(cv2.resize(f, size, interpolation=cv2.INTER_CUBIC)) for f in rgb_frames]
    frame_ms = max(40, int(round(1000.0 / max(1, fps))))
    durations = [frame_ms] * len(pil_frames)
    if end_pause_ms > 0 and len(durations) > 1:
        durations[-1] = end_pause_ms
    buf = io.BytesIO()
    pil_frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations,
        loop=0,
    )
    return "data:image/gif;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _draw_clean_reticle(frame_bgr_or_rgb: np.ndarray, box_xywh: list[int]) -> np.ndarray:
    out = frame_bgr_or_rgb.copy()
    x, y, w, h = [int(v) for v in box_xywh]
    main_color = (235, 99, 37)
    soft_color = (191, 140, 96)
    cv2.rectangle(out, (x, y), (x + w, y + h), soft_color, 1)
    c = max(7, min(w, h) // 4)
    for p1, p2 in (
        ((x, y), (x + c, y)),
        ((x, y), (x, y + c)),
        ((x + w, y), (x + w - c, y)),
        ((x + w, y), (x + w, y + c)),
        ((x, y + h), (x + c, y + h)),
        ((x, y + h), (x, y + h - c)),
        ((x + w, y + h), (x + w - c, y + h)),
        ((x + w, y + h), (x + w, y + h - c)),
    ):
        cv2.line(out, p1, p2, main_color, 2)
    return out


class LiveLipReaderEngine:
    """Continuous camera, Visual VAD, and Personal Calibration engine."""

    def __init__(self, calibration_path: Path = CALIBRATION_PATH) -> None:
        self._lock = threading.RLock()
        self._running = False
        self._paused = False
        self._camera_mode = "initializing"
        self._thread: threading.Thread | None = None
        self._cap: cv2.VideoCapture | None = None
        self._detector: Any = None
        self._lip_indices: list[int] = []

        self.calibration = SpeakerCalibrationStore(path=calibration_path)
        self.teach_queue: deque[str] = deque()
        self.teach_target: str | None = None
        self.teach_total: int = 0
        self.teach_done: int = 0

        self.sensitivity = "normal"
        self.state = "initializing"
        self.activity_level = 0.0
        self.latest_jpeg: bytes | None = None
        self.last_prediction: dict[str, Any] | None = None
        self.history: deque[dict[str, Any]] = deque(maxlen=10)
        self.prediction_seq = 0

        self._prev_norm_lips: np.ndarray | None = None
        self._rest_open = 0.025
        self._rest_width = 0.56
        self._noise_vel = 0.005
        self._smooth_activity = 0.0
        self._onset_streak = 0
        self._quiet_streak = 0
        self._cooldown = 0
        self._missed_face = 0
        self._peak_activity = 0.0
        self._preroll: deque[tuple[float, np.ndarray, np.ndarray, float]] = deque(maxlen=2)
        self._speech_frames: list[tuple[float, np.ndarray, np.ndarray, float]] = []

    def _ensure_landmarker(self) -> bool:
        if self._detector is not None:
            return True
        if not LANDMARKER_PATH.is_file():
            return False
        import mediapipe as mp
        from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarksConnections

        self._lip_indices = sorted(
            {
                idx
                for conn in FaceLandmarksConnections.FACE_LANDMARKS_LIPS
                for idx in (conn.start, conn.end)
            }
        )
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER_PATH.resolve())),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1,
        )
        self._detector = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        return True

    def start_background_camera(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
        self._thread = threading.Thread(target=self._camera_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._detector is not None:
            self._detector.close()
            self._detector = None

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = paused
            if paused:
                self.state = "paused"
                self.activity_level = 0.0
                self._speech_frames.clear()
                self._preroll.clear()
                self._prev_norm_lips = None

    def set_sensitivity(self, level: str) -> None:
        if level in SENSITIVITY_PRESETS:
            with self._lock:
                self.sensitivity = level

    def clear_history(self) -> None:
        with self._lock:
            self.history.clear()
            self.last_prediction = None

    def start_calibration_wizard(self, words: list[str], reps: int = 2) -> None:
        valid = [w for w in words if w in ALL_VOCAB_WORDS]
        if not valid:
            return
        sequence: list[str] = []
        for w in valid:
            sequence.extend([w] * max(1, reps))
        with self._lock:
            self.teach_queue = deque(sequence[1:])
            self.teach_target = sequence[0]
            self.teach_total = len(sequence)
            self.teach_done = 0

    def cancel_calibration_wizard(self) -> None:
        with self._lock:
            self.teach_queue.clear()
            self.teach_target = None
            self.teach_total = 0
            self.teach_done = 0

    def reset_calibration_data(self) -> None:
        with self._lock:
            self.cancel_calibration_wizard()
            self.calibration.clear()

    def _open_webcam(self) -> cv2.VideoCapture | None:
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if hasattr(cv2, "CAP_DSHOW") else [cv2.CAP_ANY]
        for cam_idx in (0, 1):
            for backend in backends:
                cap = cv2.VideoCapture(cam_idx, backend)
                if not cap.isOpened():
                    cap.release()
                    continue
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    return cap
                cap.release()
        return None

    def _camera_loop(self) -> None:
        self._ensure_landmarker()
        cap = self._open_webcam()
        if cap is None:
            with self._lock:
                self._camera_mode = "browser"
                self.state = "listening"
            return

        self._cap = cap
        with self._lock:
            self._camera_mode = "opencv"

        target_dt = 0.036
        while True:
            with self._lock:
                if not self._running:
                    break
                paused = self._paused

            t0 = time.monotonic()
            if paused:
                time.sleep(0.08)
                continue

            ok, bgr = cap.read()
            if not ok or bgr is None:
                time.sleep(0.04)
                continue

            self.process_bgr_frame(bgr, timestamp=t0)
            elapsed = time.monotonic() - t0
            if elapsed < target_dt:
                time.sleep(target_dt - elapsed)

    def _center_crop_4_3(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        target_aspect = 4.0 / 3.0
        cur_aspect = w / float(max(1, h))
        if cur_aspect > target_aspect + 0.03:
            new_w = int(round(h * target_aspect))
            x0 = (w - new_w) // 2
            bgr = bgr[:, x0 : x0 + new_w]
        elif cur_aspect < target_aspect - 0.03:
            new_h = int(round(w / target_aspect))
            y0 = (h - new_h) // 2
            bgr = bgr[y0 : y0 + new_h, :]
        if bgr.shape[1] != 480 or bgr.shape[0] != 360:
            bgr = cv2.resize(bgr, (480, 360), interpolation=cv2.INTER_AREA)
        return bgr

    def _extract_landmarks(self, bgr_4_3: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float] | None:
        if not self._ensure_landmarker():
            return None
        import mediapipe as mp

        rgb = cv2.cvtColor(bgr_4_3, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._detector.detect(mp_img)
        if not res.face_landmarks:
            return None

        lms = res.face_landmarks[0]
        h, w = bgr_4_3.shape[:2]
        lip_px = np.array([(lms[i].x * w, lms[i].y * h) for i in self._lip_indices], dtype=np.float32)

        anchor = np.array([lms[168].x * w, lms[168].y * h], dtype=np.float32)
        left_eye = np.array([lms[33].x * w, lms[33].y * h], dtype=np.float32)
        right_eye = np.array([lms[263].x * w, lms[263].y * h], dtype=np.float32)
        eye_vec = right_eye - left_eye
        eye_dist = max(12.0, float(np.hypot(eye_vec[0], eye_vec[1])))
        angle = float(math.atan2(eye_vec[1], eye_vec[0]))
        cos_a, sin_a = math.cos(-angle), math.sin(-angle)
        rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)

        norm_lips = ((lip_px - anchor) @ rot.T) / eye_dist

        p_up = np.array([lms[13].x * w, lms[13].y * h], dtype=np.float32)
        p_dn = np.array([lms[14].x * w, lms[14].y * h], dtype=np.float32)
        p_lc = np.array([lms[61].x * w, lms[61].y * h], dtype=np.float32)
        p_rc = np.array([lms[291].x * w, lms[291].y * h], dtype=np.float32)
        mouth_open = float(np.hypot(*(p_dn - p_up))) / eye_dist
        mouth_width = float(np.hypot(*(p_rc - p_lc))) / eye_dist
        return lip_px, norm_lips, mouth_open, mouth_width

    def process_bgr_frame(
        self,
        bgr_raw: np.ndarray,
        override_landmarks: tuple[np.ndarray, np.ndarray, float, float] | None = None,
        timestamp: float | None = None,
    ) -> None:
        if self._paused:
            return

        now_ts = time.monotonic() if timestamp is None else timestamp
        bgr = self._center_crop_4_3(bgr_raw)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        lm_out = override_landmarks if override_landmarks is not None else self._extract_landmarks(bgr)

        trigger_clip: list[tuple[float, np.ndarray, np.ndarray, float]] | None = None
        display_bgr = cv2.flip(bgr, 1)

        if lm_out is None:
            self._missed_face += 1
            self._prev_norm_lips = None
            if self._missed_face >= 4:
                self._speech_frames.clear()
                self._preroll.clear()
                self._onset_streak = 0
                with self._lock:
                    self.state = "no_face"
                    self.activity_level = 0.0
        else:
            self._missed_face = 0
            lip_px, norm_lips, mouth_open, mouth_width = lm_out

            if self._prev_norm_lips is None:
                lip_vel = 0.0
            else:
                lip_vel = float(np.linalg.norm(norm_lips - self._prev_norm_lips, axis=1).mean())
            self._prev_norm_lips = norm_lips

            preset = SENSITIVITY_PRESETS.get(self.sensitivity, SENSITIVITY_PRESETS["normal"])
            onset_thr = preset["onset"]
            offset_thr = preset["offset"]

            vel_excess = max(0.0, lip_vel - 1.35 * self._noise_vel) / 0.013
            open_excess = max(0.0, abs(mouth_open - self._rest_open) - 0.014) / 0.036
            width_excess = max(0.0, abs(mouth_width - self._rest_width) - 0.016) / 0.042
            raw_act = 0.56 * vel_excess + 0.29 * open_excess + 0.15 * width_excess
            self._smooth_activity = 0.62 * raw_act + 0.38 * self._smooth_activity
            act = self._smooth_activity

            if self._cooldown > 0:
                self._cooldown -= 1

            is_speaking = len(self._speech_frames) > 0
            frame_item = (now_ts, gray, lip_px, act)

            if not is_speaking:
                if lip_vel < 0.014:
                    self._rest_open = 0.93 * self._rest_open + 0.07 * mouth_open
                    self._rest_width = 0.93 * self._rest_width + 0.07 * mouth_width
                    self._noise_vel = min(0.012, max(0.003, 0.95 * self._noise_vel + 0.05 * lip_vel))

                if self._cooldown == 0 and act >= onset_thr:
                    self._onset_streak += 1
                else:
                    self._onset_streak = 0

                if self._onset_streak >= 2:
                    # Keep at most 1 pre-roll transition frame (no dead closed-mouth prefix!)
                    self._speech_frames = list(self._preroll)[-1:] + [frame_item]
                    self._quiet_streak = 0
                    self._peak_activity = act
                    self._onset_streak = 0
                    is_speaking = True
                else:
                    self._preroll.append(frame_item)
            else:
                self._speech_frames.append(frame_item)
                self._peak_activity = max(self._peak_activity, act)
                if act < offset_thr:
                    self._quiet_streak += 1
                else:
                    self._quiet_streak = 0

                elapsed_speech = now_ts - self._speech_frames[0][0]
                enough_quiet = self._quiet_streak >= 4 and len(self._speech_frames) >= 6
                hit_cap = len(self._speech_frames) >= 22 or elapsed_speech >= 1.05
                if enough_quiet or hit_cap:
                    captured = list(self._speech_frames)
                    if self._quiet_streak > 0 and len(captured) > self._quiet_streak + 3:
                        captured = captured[: -self._quiet_streak]
                    self._speech_frames.clear()
                    self._preroll.clear()
                    self._quiet_streak = 0
                    is_speaking = False

                    if len(captured) >= 4 and self._peak_activity >= onset_thr * 0.98:
                        trigger_clip = captured
                        self._cooldown = 4

            w_img = bgr.shape[1]
            low_px, high_px = lip_px.min(axis=0), lip_px.max(axis=0)
            cx, cy = (low_px + high_px) / 2.0
            bw = int(max(50.0, float(high_px[0] - low_px[0]) * 1.48))
            bh = int(bw * 2 // 3)
            mirrored_cx = (w_img - 1.0) - float(cx)
            rx = max(0, min(w_img - bw, int(round(mirrored_cx - bw / 2.0))))
            ry = max(0, min(bgr.shape[0] - bh, int(round(float(cy) - bh / 2.0))))
            box_color = (85, 195, 34) if is_speaking else (235, 110, 37)
            cv2.rectangle(display_bgr, (rx, ry), (rx + bw, ry + bh), box_color, 2)

            ui_meter = min(100.0, round((act / max(0.3, onset_thr)) * 55.0, 1))
            with self._lock:
                self.state = "speaking" if is_speaking else "listening"
                self.activity_level = ui_meter

        ok_jpg, enc = cv2.imencode(".jpg", display_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        if ok_jpg:
            with self._lock:
                self.latest_jpeg = enc.tobytes()

        if trigger_clip is not None:
            self._finalize_word(trigger_clip)

    def _finalize_word(self, captured: list[tuple[float, np.ndarray, np.ndarray, float]]) -> None:
        if not MODELS:
            return

        gray_seq, pts_seq, real_duration = _trim_and_resample_25fps(captured)
        mouth_clip = compute_utterance_mouth_crop(gray_seq, pts_seq)
        zero_probs, joint_emb = extract_live_features_and_zero_shot(mouth_clip)

        primary = MODELS[0]
        vocab = primary["vocab"]
        id_to_label = primary["id_to_label"]

        with self._lock:
            teaching_word = self.teach_target

        if teaching_word is not None:
            self.calibration.add_sample(teaching_word, joint_emb)
            with self._lock:
                self.teach_done += 1
                if self.teach_queue:
                    self.teach_target = self.teach_queue.popleft()
                else:
                    self.teach_target = None
                    self.teach_total = 0
                    self.teach_done = 0
            final_probs = np.zeros(len(vocab), dtype=np.float64)
            final_probs[vocab[teaching_word]] = 1.0
            used_cal = True
            mode_note = "Kalibrasyona kaydedildi"
        else:
            final_probs, used_cal = self.calibration.score_with_calibration(zero_probs, joint_emb, vocab)
            mode_note = "Kişisel kalibrasyon aktif" if used_cal else "Ham model"

        top_indices = np.argsort(final_probs)[::-1][:4]
        preds = [{"word": id_to_label[int(i)], "prob": round(float(final_probs[int(i)]), 4)} for i in top_indices]

        clahe_mouth = apply_preprocessing(mouth_clip, method="clahe")
        rgb_mouth = [cv2.cvtColor(f[:, ::-1], cv2.COLOR_GRAY2RGB) for f in clahe_mouth]
        mouth_gif = _to_gif_uri(rgb_mouth, fps=9, size=(192, 128))

        record = {
            "word": preds[0]["word"],
            "prob": preds[0]["prob"],
            "candidates": preds,
            "num_frames": int(mouth_clip.shape[0]),
            "duration_sec": f"{real_duration:.2f} sn",
            "time": time.strftime("%H:%M:%S"),
            "mouth_gif": mouth_gif,
            "mode_note": mode_note,
            "taught": teaching_word is not None,
        }
        with self._lock:
            self.prediction_seq += 1
            record["seq"] = self.prediction_seq
            self.last_prediction = record
            if teaching_word is None:
                self.history.appendleft(record)

    def snapshot_status(self) -> dict[str, Any]:
        with self._lock:
            cal_counts = self.calibration.calibrated_counts()
            return {
                "camera_mode": self._camera_mode,
                "state": self.state,
                "paused": self._paused,
                "sensitivity": self.sensitivity,
                "activity": self.activity_level,
                "teach_target": self.teach_target,
                "teach_done": self.teach_done,
                "teach_total": self.teach_total,
                "calibrated_words": cal_counts,
                "prediction_seq": self.prediction_seq,
                "last_prediction": self.last_prediction,
                "history": [
                    {
                        "seq": h["seq"],
                        "word": h["word"],
                        "prob": h["prob"],
                        "time": h["time"],
                    }
                    for h in self.history
                ],
            }


LIVE_ENGINE = LiveLipReaderEngine()
atexit.register(LIVE_ENGINE.stop)


# ---------------------------------------------------------------------------
# Presentation Lab Pipeline (5 CENG471 Professor Scenarios)
# ---------------------------------------------------------------------------

def _load_fullface(clip_path: Path | None) -> list[np.ndarray] | None:
    if clip_path is None:
        return None
    parts = clip_path.stem.split("_")
    if len(parts) < 4:
        return None
    spk = parts[0]
    utt_id = parts[1]
    rec_path = DATA_ROOT / spk / "records" / f"{utt_id}.json"
    vid_path = RAW_VIDEO_ROOT / spk / f"{utt_id}.mpg"
    if not rec_path.is_file() or not vid_path.is_file():
        return None
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    row = next((r for r in rec.get("rows", []) if r.get("sample_id") == clip_path.stem), None)
    if row is None:
        return None
    s_f, e_f = int(row["start_frame"]), int(row["end_frame_exclusive"])
    box = rec["mouth_box_xywh"]
    cap = cv2.VideoCapture(str(vid_path))
    out: list[np.ndarray] = []
    idx = 0
    try:
        while idx < e_f:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx >= s_f:
                out.append(_draw_clean_reticle(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), box))
            idx += 1
    finally:
        cap.release()
    return out if out else None


def _colorize(seq: np.ndarray, cmap: int | None = None, vmax: int = 255) -> list[np.ndarray]:
    out = []
    for f in seq:
        if cmap is None:
            out.append(cv2.cvtColor(f, cv2.COLOR_GRAY2RGB))
        else:
            scaled = np.clip(f.astype(np.float32) * (255.0 / max(1, vmax)), 0, 255).astype(np.uint8)
            out.append(cv2.cvtColor(cv2.applyColorMap(scaled, cmap), cv2.COLOR_BGR2RGB))
    return out


def run_stage_pipeline(
    clean_frames: np.ndarray,
    true_label: str | None,
    clip_path: Path | None,
    degradation: str,
    restoration: str,
    fps: int,
) -> dict[str, Any]:
    working = clean_frames.copy()
    if degradation != "none":
        working = apply_degradation(working, method=degradation, rng=np.random.default_rng(42), severity=1.0)
    if restoration != "none":
        working = apply_restoration(working, method=restoration)

    psnr = compute_psnr(clean_frames, working)
    ssim = compute_ssim(clean_frames, working)

    clahe_seq = apply_preprocessing(working, method="clahe")
    diff_seq = np.clip(
        np.rint(compute_frame_difference(clahe_seq.astype(np.float32) / 255.0) * 255.0),
        0,
        255,
    ).astype(np.uint8)
    masks, _ = extract_mouth_aperture_sequence(working)

    fullface = _load_fullface(clip_path)
    v_face = fullface if fullface else _colorize(working)
    v_clahe = _colorize(clahe_seq)
    vmax_diff = max(40, int(np.percentile(diff_seq, 99)))
    v_diff = _colorize(diff_seq, cmap=cv2.COLORMAP_INFERNO, vmax=vmax_diff)
    v_morph = []
    for f_cl, m in zip(clahe_seq, masks):
        rgb = cv2.cvtColor(f_cl, cv2.COLOR_GRAY2RGB)
        ov = rgb.copy()
        ov[m > 0] = [37, 99, 235]
        v_morph.append(cv2.addWeighted(rgb, 0.56, ov, 0.44, 0))

    lenses = [
        {"key": "face", "label": "Kamera / Yüz" if fullface else "Ağız Kırpımı", "gif": _to_gif_uri(v_face, fps=fps, size=(300, 210))},
        {"key": "clahe", "label": "CLAHE Kontrast", "gif": _to_gif_uri(v_clahe, fps=fps, size=(288, 192))},
        {"key": "motion", "label": "Kare Farkı |ΔI|", "gif": _to_gif_uri(v_diff, fps=fps, size=(288, 192))},
        {"key": "mouth", "label": "Morfolojik Ağız", "gif": _to_gif_uri(v_morph, fps=fps, size=(288, 192))},
    ]

    model_results = []
    for idx_m, bundle in enumerate(MODELS):
        preds = infer_model(bundle, working, top_k=4)
        model_results.append(
            {
                "name": bundle["name"],
                "role": bundle["role"],
                "accent": bundle["accent"],
                "is_best": idx_m == 0,
                "top_word": preds[0]["word"],
                "top_prob": preds[0]["prob"],
                "correct": (true_label is not None and preds[0]["word"] == true_label),
                "preds": preds,
            }
        )

    return {
        "true_label": true_label,
        "duration_sec": f"{len(clean_frames) * 0.04:.2f} sn",
        "num_frames": int(len(clean_frames)),
        "psnr": "Temiz" if np.isinf(psnr) else f"{psnr:.1f} dB",
        "psnr_num": None if np.isinf(psnr) else round(psnr, 1),
        "ssim": f"{ssim:.3f}",
        "ssim_num": round(ssim, 3),
        "lenses": lenses,
        "models": model_results,
    }


# ---------------------------------------------------------------------------
# Flask Routes
# ---------------------------------------------------------------------------

@app.route("/assets/figures/<path:filename>")
def serve_figure(filename: str):
    return send_from_directory(FIG_ROOT, filename)


@app.route("/api/live_stream")
def api_live_stream():
    LIVE_ENGINE.start_background_camera()

    def generate():
        while True:
            jpg = LIVE_ENGINE.latest_jpeg
            if jpg is not None:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.04)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/live_status")
def api_live_status():
    return jsonify(LIVE_ENGINE.snapshot_status())


@app.route("/api/live_control", methods=["POST"])
def api_live_control():
    payload = request.get_json(force=True)
    if "paused" in payload:
        LIVE_ENGINE.set_paused(bool(payload["paused"]))
    if "sensitivity" in payload:
        LIVE_ENGINE.set_sensitivity(str(payload["sensitivity"]))
    if payload.get("clear_history"):
        LIVE_ENGINE.clear_history()
    if payload.get("start_quick_calibration"):
        LIVE_ENGINE.start_calibration_wizard(QUICK_CALIBRATION_WORDS, reps=2)
    if "teach_word" in payload and payload["teach_word"]:
        LIVE_ENGINE.start_calibration_wizard([str(payload["teach_word"])], reps=1)
    if payload.get("cancel_calibration"):
        LIVE_ENGINE.cancel_calibration_wizard()
    if payload.get("reset_calibration"):
        LIVE_ENGINE.reset_calibration_data()
    return jsonify(LIVE_ENGINE.snapshot_status())


@app.route("/api/live_frame", methods=["POST"])
def api_live_frame():
    payload = request.get_json(force=True)
    item = payload.get("frame", "")
    if not item:
        return jsonify({"error": "Empty frame"}), 400
    raw = item.split(",", 1)[1] if "," in item else item
    arr = np.frombuffer(base64.b64decode(raw), dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is not None:
        LIVE_ENGINE.process_bgr_frame(bgr)
    return jsonify(LIVE_ENGINE.snapshot_status())


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    payload = request.get_json(force=True)
    word = payload.get("word", "please")
    sample_idx = int(payload.get("sample_idx", 0))
    degradation = payload.get("degradation", "none")
    restoration = payload.get("restoration", "none")
    fps = int(payload.get("fps", 16))

    clips = CLIPS_BY_WORD.get(word, [])
    if not clips:
        return jsonify({"error": f"No clips for word {word}"}), 404
    sample_idx = sample_idx % len(clips)
    clip_path = clips[sample_idx]
    with np.load(clip_path) as arch:
        clean_frames = arch["frames"].astype(np.uint8)

    result = run_stage_pipeline(
        clean_frames=clean_frames,
        true_label=word,
        clip_path=clip_path,
        degradation=degradation,
        restoration=restoration,
        fps=fps,
    )
    result["sample_idx"] = sample_idx
    result["max_sample_idx"] = len(clips) - 1
    return jsonify(result)


@app.route("/api/upload", methods=["POST"])
def api_upload():
    file = request.files.get("file")
    if not file or not file.filename:
        return jsonify({"error": "Dosya seçilmedi"}), 400
    degradation = request.form.get("degradation", "none")
    restoration = request.form.get("restoration", "none")
    fps = int(payload_fps) if (payload_fps := request.form.get("fps")) else 6

    suffix = Path(file.filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        file.save(tmp.name)
        tmp_path = Path(tmp.name)
    try:
        clean_frames = _load_clip_frames(tmp_path, landmarker_model=LANDMARKER_PATH)
        s_idx, e_idx = trim_active_speech_window(clean_frames)
        clean_frames = clean_frames[s_idx:e_idx]
        result = run_stage_pipeline(
            clean_frames=clean_frames,
            true_label=None,
            clip_path=None,
            degradation=degradation,
            restoration=restoration,
            fps=fps,
        )
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400
    finally:
        tmp_path.unlink(missing_ok=True)


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>LipSense — Canlı Dudak Okuma</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #F7F8FA;
    --surface: #FFFFFF;
    --subtle: #F1F5F9;
    --border: #E2E8F0;
    --ink: #0F172A;
    --ink-2: #475569;
    --blue: #2563EB;
    --blue-tint: #EFF6FF;
    --green: #059669;
    --green-tint: #ECFDF5;
    --amber: #B45309;
    --amber-tint: #FFFBEB;
    --red: #DC2626;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  ::selection { background: #DBEAFE; color: var(--ink); }
  body {
    font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.5;
    font-variant-numeric: tabular-nums;
    min-height: 100vh;
  }
  button, select { font-family: inherit; }
  button:focus-visible, select:focus-visible {
    outline: 2px solid var(--blue);
    outline-offset: 2px;
  }

  .shell {
    max-width: 1120px;
    margin: 0 auto;
    padding: 20px 24px 36px;
  }

  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding-bottom: 18px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 24px;
    flex-wrap: wrap;
  }
  .brand { display: flex; align-items: baseline; gap: 10px; }
  .brand h1 { font-size: 1.25rem; font-weight: 800; letter-spacing: -0.02em; }
  .brand span { font-size: 0.9rem; color: var(--ink-2); font-weight: 500; }

  .mode-switch {
    display: inline-flex;
    background: var(--subtle);
    padding: 4px;
    border-radius: 999px;
    border: 1px solid var(--border);
  }
  .mode-btn {
    border: none;
    background: transparent;
    color: var(--ink-2);
    font-size: 0.875rem;
    font-weight: 600;
    padding: 7px 16px;
    border-radius: 999px;
    cursor: pointer;
  }
  .mode-btn.active {
    background: var(--surface);
    color: var(--ink);
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
  }

  .view { display: none; }
  .view.active { display: block; }

  .live-grid {
    display: grid;
    grid-template-columns: 1.22fr 1fr;
    gap: 24px;
    align-items: start;
  }
  @media (max-width: 860px) {
    .live-grid { grid-template-columns: 1fr; }
  }

  .stage-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 16px;
  }
  .cam-viewport {
    position: relative;
    width: 100%;
    aspect-ratio: 4 / 3;
    background: #0F172A;
    border-radius: 12px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .cam-viewport img,
  .cam-viewport video {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }
  .cam-viewport video { transform: scaleX(-1); }

  .teach-banner {
    position: absolute;
    left: 14px;
    right: 14px;
    top: 14px;
    background: rgba(15, 23, 42, 0.92);
    color: #FFFFFF;
    padding: 12px 16px;
    border-radius: 12px;
    display: none;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .teach-banner strong {
    font-size: 1.35rem;
    color: #60A5FA;
    margin-left: 6px;
  }
  .teach-cancel {
    border: 1px solid rgba(255, 255, 255, 0.25);
    background: transparent;
    color: #FFFFFF;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 5px 11px;
    border-radius: 999px;
    cursor: pointer;
  }

  .status-pill {
    position: absolute;
    left: 14px;
    bottom: 14px;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 7px 13px;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 600;
    background: rgba(255, 255, 255, 0.94);
    color: var(--ink);
    border: 1px solid rgba(15, 23, 42, 0.08);
  }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--blue); flex-shrink: 0; }
  .status-pill.speaking { background: var(--green-tint); color: var(--green); border-color: #A7F3D0; }
  .status-pill.speaking .dot { background: var(--green); }
  .status-pill.warn { background: var(--amber-tint); color: var(--amber); border-color: #FDE68A; }
  .status-pill.warn .dot { background: var(--amber); }

  .pause-btn {
    position: absolute;
    right: 14px;
    bottom: 14px;
    border: 1px solid rgba(15, 23, 42, 0.12);
    background: rgba(255, 255, 255, 0.92);
    color: var(--ink);
    font-size: 0.8rem;
    font-weight: 600;
    padding: 6px 12px;
    border-radius: 999px;
    cursor: pointer;
  }

  .meter-bar {
    margin-top: 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    flex-wrap: wrap;
  }
  .meter-wrap { flex: 1; min-width: 180px; display: flex; align-items: center; gap: 10px; }
  .meter-label { font-size: 0.82rem; color: var(--ink-2); font-weight: 600; white-space: nowrap; }
  .meter-track { position: relative; flex: 1; height: 8px; background: var(--subtle); border-radius: 999px; overflow: hidden; }
  .meter-fill { height: 100%; width: 0%; background: var(--blue); border-radius: 999px; transition: width 90ms ease-out; }
  .meter-threshold { position: absolute; left: 55%; top: 0; bottom: 0; width: 2px; background: #94A3B8; }

  .sens-group { display: inline-flex; align-items: center; gap: 4px; font-size: 0.8rem; color: var(--ink-2); }
  .sens-btn {
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink-2);
    font-size: 0.78rem;
    font-weight: 600;
    padding: 4px 9px;
    border-radius: 999px;
    cursor: pointer;
  }
  .sens-btn.active { background: var(--blue-tint); color: var(--blue); border-color: #BFDBFE; }

  .result-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 22px;
    display: flex;
    flex-direction: column;
    gap: 18px;
  }
  .result-title { font-size: 0.9rem; font-weight: 600; color: var(--ink-2); }
  .empty-hint { padding: 12px 0; color: var(--ink-2); font-size: 0.94rem; max-width: 44ch; }

  .word-display { display: flex; align-items: center; justify-content: space-between; gap: 16px; }
  .spoken-word { font-size: 3.2rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.05; }
  .spoken-conf {
    display: inline-block;
    margin-top: 6px;
    font-size: 0.85rem;
    font-weight: 700;
    color: var(--green);
    background: var(--green-tint);
    padding: 3px 10px;
    border-radius: 999px;
  }
  .mouth-thumb { text-align: right; flex-shrink: 0; }
  .mouth-thumb img { width: 126px; height: 84px; object-fit: cover; border-radius: 10px; border: 1px solid var(--border); display: block; }
  .mouth-thumb span { display: block; margin-top: 4px; font-size: 0.75rem; color: var(--ink-2); }

  .candidates-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .cand-label { font-size: 0.82rem; color: var(--ink-2); }
  .cand-chip { font-size: 0.82rem; font-weight: 600; background: var(--subtle); padding: 4px 10px; border-radius: 999px; }

  /* Calibration Box inside Right Panel */
  .cal-bar {
    background: var(--subtle);
    border-radius: 12px;
    padding: 12px 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }
  .cal-info { font-size: 0.83rem; color: var(--ink-2); max-width: 34ch; }
  .cal-info strong { color: var(--ink); display: block; font-size: 0.88rem; }
  .cal-btn {
    border: none;
    background: var(--blue);
    color: #FFFFFF;
    font-size: 0.83rem;
    font-weight: 700;
    padding: 8px 14px;
    border-radius: 999px;
    cursor: pointer;
    white-space: nowrap;
  }
  .cal-reset {
    border: none;
    background: transparent;
    color: var(--ink-2);
    font-size: 0.78rem;
    font-weight: 600;
    cursor: pointer;
    text-decoration: underline;
  }

  .history-section { border-top: 1px solid var(--border); padding-top: 14px; }
  .history-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; }
  .clear-link { border: none; background: transparent; color: var(--ink-2); font-size: 0.8rem; font-weight: 600; cursor: pointer; }
  .history-list { display: flex; flex-wrap: wrap; gap: 8px; }
  .hist-item { display: inline-flex; align-items: baseline; gap: 6px; padding: 6px 12px; border-radius: 10px; background: var(--subtle); font-size: 0.88rem; font-weight: 700; }
  .hist-item small { font-size: 0.76rem; font-weight: 500; color: var(--ink-2); }

  .vocab-guide {
    margin-top: 22px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 18px 20px;
  }
  .vocab-guide h2 { font-size: 0.95rem; font-weight: 700; margin-bottom: 4px; }
  .vocab-guide p { font-size: 0.84rem; color: var(--ink-2); margin-bottom: 14px; max-width: 75ch; }
  .word-group { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }
  .word-group:last-child { margin-bottom: 0; }
  .group-tag { font-size: 0.8rem; font-weight: 700; color: var(--ink-2); min-width: 155px; }
  .w-pill {
    border: 1px solid transparent;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.86rem;
    font-weight: 600;
    background: var(--blue-tint);
    color: var(--blue);
    cursor: pointer;
  }
  .w-pill.secondary { background: var(--subtle); color: var(--ink-2); font-weight: 500; }
  .w-pill.calibrated { background: var(--green-tint); color: var(--green); border-color: #A7F3D0; }
  .w-pill:hover { border-color: var(--blue); }

  /* Secondary Presentation Lab */
  .story-bar { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 18px; }
  .story-btn { border: 1px solid var(--border); background: var(--surface); color: var(--ink); padding: 8px 14px; border-radius: 999px; font-size: 0.85rem; font-weight: 600; cursor: pointer; }
  .story-btn.active { background: var(--ink); color: #FFFFFF; border-color: var(--ink); }
  .lab-layout { display: grid; grid-template-columns: 1.15fr 1fr; gap: 20px; align-items: start; }
  @media (max-width: 860px) { .lab-layout { grid-template-columns: 1fr; } }
  .lens-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .lens-card { background: var(--subtle); border-radius: 12px; overflow: hidden; border: 1px solid var(--border); }
  .lens-card img { width: 100%; aspect-ratio: 3 / 2; object-fit: cover; display: block; }
  .lens-card div { padding: 7px 10px; font-size: 0.8rem; font-weight: 600; background: var(--surface); }
  .pill-row { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; margin-bottom: 14px; }
  .ctrl-pill { border: 1px solid var(--border); background: var(--surface); color: var(--ink-2); padding: 6px 12px; border-radius: 999px; font-size: 0.82rem; font-weight: 600; cursor: pointer; }
  .ctrl-pill.active { background: var(--blue-tint); color: var(--blue); border-color: #93C5FD; }
  .metric-line { display: flex; gap: 16px; font-size: 0.86rem; padding: 10px 12px; background: var(--subtle); border-radius: 10px; margin-bottom: 16px; }
  .model-row { padding: 10px 12px; border: 1px solid var(--border); border-radius: 12px; margin-bottom: 8px; }
  .model-top { display: flex; justify-content: space-between; font-size: 0.88rem; font-weight: 700; margin-bottom: 6px; }
  .bar-bg { height: 6px; background: var(--subtle); border-radius: 999px; overflow: hidden; }
  .bar-fg { height: 100%; border-radius: 999px; }
  details.fig-drawer { margin-top: 22px; background: var(--surface); border: 1px solid var(--border); border-radius: 16px; padding: 16px 20px; }
  details.fig-drawer summary { font-weight: 700; font-size: 0.95rem; cursor: pointer; }
  .fig-grid { margin-top: 16px; display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 860px) { .fig-grid { grid-template-columns: 1fr; } }
  .fig-grid img { width: 100%; border-radius: 10px; border: 1px solid var(--border); }
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand">
      <h1>LipSense</h1>
      <span>Canlı Dudak Okuma Sistemi</span>
    </div>
    <nav class="mode-switch" aria-label="Çalışma modu">
      <button class="mode-btn active" id="tabLab" onclick="switchMode('lab')">Sunum Deneyleri</button>
      <button class="mode-btn" id="tabLive" onclick="switchMode('live')">Canlı Kamera</button>
    </nav>
  </header>

  <!-- VIEW 1: CONTINUOUS LIVE CAMERA (starts only when tab is clicked!) -->
  <section id="view-live" class="view">
    <div class="live-grid">
      <div class="stage-box">
        <div class="cam-viewport">
          <img id="mjpegFeed" src="" alt="Canlı kamera görüntüsü"/>
          <video id="fallbackVideo" autoplay playsinline muted style="display:none;"></video>

          <div class="teach-banner" id="teachBanner">
            <div>
              <span id="teachStep" style="font-size:0.82rem; opacity:0.85;">Kalibrasyon</span> — Şimdi söyleyin:
              <strong id="teachWord">blue</strong>
            </div>
            <button class="teach-cancel" onclick="cancelCalibration()">İptal</button>
          </div>

          <div class="status-pill" id="statusPill">
            <span class="dot"></span>
            <span id="statusText">Kamera bağlanıyor...</span>
          </div>
          <button class="pause-btn" id="pauseBtn" onclick="togglePause()">Duraklat</button>
        </div>

        <div class="meter-bar">
          <div class="meter-wrap">
            <span class="meter-label">Dudak hareketi</span>
            <div class="meter-track" title="Çizgiyi geçtiğinde kelime kaydı otomatik başlar">
              <div class="meter-fill" id="meterFill"></div>
              <div class="meter-threshold"></div>
            </div>
          </div>
          <div class="sens-group">
            <span>Hassasiyet:</span>
            <button class="sens-btn" data-sens="low" onclick="setSensitivity('low')">Düşük</button>
            <button class="sens-btn active" data-sens="normal" onclick="setSensitivity('normal')">Normal</button>
            <button class="sens-btn" data-sens="high" onclick="setSensitivity('high')">Yüksek</button>
          </div>
        </div>
      </div>

      <div class="result-box">
        <div>
          <div class="result-title">Yakalanan Son Kelime</div>
          <div id="emptyState" class="empty-hint">
            Kameraya karşıdan bakın ve aşağıdaki kelimelerden <strong>tek birini</strong> söyleyin. Daha yüksek isabet için sağ alttan 30 saniyelik <strong>Yüzüme Kalibre Et</strong> adımını çalıştırabilirsiniz.
          </div>

          <div id="predictionCard" style="display:none; margin-top:10px;">
            <div class="word-display">
              <div>
                <div class="spoken-word" id="predWord">—</div>
                <span class="spoken-conf" id="predConf">%0 olasılık</span>
              </div>
              <div class="mouth-thumb">
                <img id="predGif" src="" alt="Okunan ağız hareketi"/>
                <span id="predMeta">0.00 sn</span>
              </div>
            </div>
            <div class="candidates-row" id="candRow" style="margin-top:14px;"></div>
          </div>
        </div>

        <div class="cal-bar">
          <div class="cal-info">
            <strong id="calTitle">Yüzüme ve Işığa Uyarla (Önerilen)</strong>
            <span id="calDesc">Model stüdyo konuşmacılarıyla eğitildiği için 8 temel kelimeyi 2'şer kez söyleyerek kendi dudak yapınıza tanıtın.</span>
          </div>
          <div style="display:flex; align-items:center; gap:10px;">
            <button class="cal-reset" id="calResetBtn" style="display:none;" onclick="resetCalibration()">Sıfırla</button>
            <button class="cal-btn" onclick="startQuickCalibration()">Yüzüme Kalibre Et</button>
          </div>
        </div>

        <div class="history-section">
          <div class="history-head">
            <span class="result-title">Okunan Kelimeler</span>
            <button class="clear-link" onclick="clearHistory()">Temizle</button>
          </div>
          <div class="history-list" id="historyList">
            <span style="font-size:0.84rem; color:var(--ink-2);">Henüz kayıt yok</span>
          </div>
        </div>
      </div>
    </div>

    <div class="vocab-guide">
      <h2>Modelin Bildiği 26 İngilizce Kelime</h2>
      <p>Kelimeleri tek tek söyleyin. İpucu: Aşağıdaki herhangi bir kelime kutucuğuna <strong>tıklayıp</strong> o kelimeyi 1 kez söyleyerek modele kendi dudak hareketinizi anında öğretebilirsiniz (öğretilen kelimeler yeşil olur).</p>
      <div class="word-group">
        <span class="group-tag">Önerilen net kelimeler:</span>
        {% for w in recommended_words %}
        <button class="w-pill" data-vocab="{{ w }}" onclick="teachSingleWord('{{ w }}')">{{ w }}</button>
        {% endfor %}
      </div>
      <div class="word-group">
        <span class="group-tag">Kısa / diğer kelimeler:</span>
        {% for w in other_words %}
        <button class="w-pill secondary" data-vocab="{{ w }}" onclick="teachSingleWord('{{ w }}')">{{ w }}</button>
        {% endfor %}
      </div>
    </div>
  </section>

  <!-- VIEW 2: PROFESSOR PRESENTATION LAB (Default landing screen) -->
  <section id="view-lab" class="view active">
    <div class="story-bar" id="storyBar">
      {% for s in stories %}
      <button class="story-btn {% if loop.first %}active{% endif %}" data-id="{{ s.id }}" onclick="applyStory('{{ s.id }}')">
        {{ s.num }}. {{ s.label }}
      </button>
      {% endfor %}
    </div>

    <div class="lab-layout">
      <div class="stage-box">
        <div class="lens-grid" id="labLenses"></div>
      </div>

      <div class="stage-box">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
          <strong style="font-size:0.95rem;">Görüntü İşleme ve Gürültü Testi</strong>
          <div style="display:flex; gap:8px; align-items:center;">
            <select id="labWordSelect" onchange="pickLabWord(this.value)" style="padding:5px 10px; border-radius:8px; border:1px solid var(--border); font-weight:600;">
              {% for w in words %}
              <option value="{{ w }}" {% if w == 'please' %}selected{% endif %}>{{ w }}</option>
              {% endfor %}
            </select>
            <button class="ctrl-pill" onclick="nextLabClip()">Başka Örnek</button>
          </div>
        </div>

        <div style="font-size:0.8rem; font-weight:600; color:var(--ink-2);">1. Bozulma Ekle</div>
        <div class="pill-row" id="degPills">
          {% for val, lbl in degradations %}
          <button class="ctrl-pill {% if val == 'none' %}active{% endif %}" data-val="{{ val }}" onclick="setLabDeg('{{ val }}')">{{ lbl }}</button>
          {% endfor %}
        </div>

        <div style="font-size:0.8rem; font-weight:600; color:var(--ink-2);">2. Klasik Uzamsal Filtre Uygula</div>
        <div class="pill-row" id="restPills">
          {% for val, lbl in restorations %}
          <button class="ctrl-pill {% if val == 'none' %}active{% endif %}" data-val="{{ val }}" onclick="setLabRest('{{ val }}')">{{ lbl }}</button>
          {% endfor %}
        </div>

        <div class="metric-line">
          <span>Gerçek kelime: <strong id="labTrue">—</strong></span>
          <span>PSNR: <strong id="labPsnr">—</strong></span>
          <span>SSIM: <strong id="labSsim">—</strong></span>
        </div>

        <div id="labModels"></div>
      </div>
    </div>

    <details class="fig-drawer">
      <summary>Rapor ve Deney Grafikleri (Histogram/CDF, Sobel, Morfoloji, PSNR/SSIM)</summary>
      <div class="fig-grid">
        <img src="/assets/figures/fig1_intensity_histogram_cdf.png" alt="Histogram ve CDF"/>
        <img src="/assets/figures/fig2_temporal_diff_sobel_unsharp.png" alt="Kare Farkı ve Sobel"/>
        <img src="/assets/figures/fig3_morphology_aperture_waveform.png" alt="Morfolojik Ağız Açıklığı"/>
        <img src="/assets/figures/fig4_degradation_restoration_panel.png" alt="Bozulma ve Onarım"/>
        <img src="/assets/figures/fig5_model_comparison.png" alt="Model Karşılaştırması"/>
        <img src="/assets/figures/fig6_robustness_recovery.png" alt="Gürültü Dayanıklılığı"/>
      </div>
    </details>
  </section>
</div>

<script>
const STORIES = {{ stories | tojson }};
let currentMode = 'lab';
let livePaused = false;
let lastSeq = 0;
let browserCamStarted = false;
let browserStream = null;
let labState = { word: 'please', sample_idx: 1, degradation: 'none', restoration: 'none' };

async function postControl(body) {
  const res = await fetch('/api/live_control', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body)
  });
  const st = await res.json();
  updateLiveUI(st);
}

async function switchMode(mode) {
  currentMode = mode;
  document.getElementById('tabLive').classList.toggle('active', mode === 'live');
  document.getElementById('tabLab').classList.toggle('active', mode === 'lab');
  document.getElementById('view-live').classList.toggle('active', mode === 'live');
  document.getElementById('view-lab').classList.toggle('active', mode === 'lab');

  const mjpeg = document.getElementById('mjpegFeed');
  if (mode === 'lab') {
    if (mjpeg) mjpeg.src = '';
    postControl({ paused: true }).catch(() => {});
    runLabAnalyze();
  } else {
    if (mjpeg && !browserCamStarted) mjpeg.src = '/api/live_stream?t=' + Date.now();
    if (!livePaused) postControl({ paused: false }).catch(() => {});
  }
}

async function togglePause() {
  livePaused = !livePaused;
  document.getElementById('pauseBtn').textContent = livePaused ? 'Devam Et' : 'Duraklat';
  await postControl({ paused: livePaused });
}

async function setSensitivity(level) {
  document.querySelectorAll('.sens-btn').forEach(b => b.classList.toggle('active', b.dataset.sens === level));
  await postControl({ sensitivity: level });
}

async function clearHistory() {
  lastSeq = 0;
  document.getElementById('predictionCard').style.display = 'none';
  document.getElementById('emptyState').style.display = 'block';
  await postControl({ clear_history: true });
}

async function startQuickCalibration() {
  if (livePaused) { livePaused = false; document.getElementById('pauseBtn').textContent = 'Duraklat'; }
  await postControl({ paused: false, start_quick_calibration: true });
}

async function teachSingleWord(word) {
  if (livePaused) { livePaused = false; document.getElementById('pauseBtn').textContent = 'Duraklat'; }
  await postControl({ paused: false, teach_word: word });
}

async function cancelCalibration() {
  await postControl({ cancel_calibration: true });
}

async function resetCalibration() {
  await postControl({ reset_calibration: true });
}

async function startBrowserFallbackCamera() {
  if (browserCamStarted) return;
  browserCamStarted = true;
  const video = document.getElementById('fallbackVideo');
  const mjpeg = document.getElementById('mjpegFeed');
  try {
    browserStream = await navigator.mediaDevices.getUserMedia({ video: { width: 480, height: 360 }, audio: false });
    video.srcObject = browserStream;
    mjpeg.style.display = 'none';
    video.style.display = 'block';

    const canvas = document.createElement('canvas');
    canvas.width = 480; canvas.height = 360;
    const ctx = canvas.getContext('2d');

    setInterval(async () => {
      if (currentMode !== 'live' || livePaused || video.videoWidth === 0) return;
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const dataUrl = canvas.toDataURL('image/jpeg', 0.82);
      try {
        const res = await fetch('/api/live_frame', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({ frame: dataUrl })
        });
        const st = await res.json();
        updateLiveUI(st);
      } catch (_) {}
    }, 45);
  } catch (_) {
    document.getElementById('statusText').textContent = 'Kamera izni reddedildi veya kamera bulunamadı';
  }
}

function updateLiveUI(st) {
  if (st.camera_mode === 'browser' && !browserCamStarted) {
    startBrowserFallbackCamera();
  }

  document.querySelectorAll('.sens-btn').forEach(b => b.classList.toggle('active', b.dataset.sens === st.sensitivity));

  // Calibration prompt banner & calibrated word badges
  const banner = document.getElementById('teachBanner');
  if (st.teach_target) {
    banner.style.display = 'flex';
    document.getElementById('teachWord').textContent = st.teach_target;
    const stepStr = st.teach_total > 1 ? `Adım ${st.teach_done + 1}/${st.teach_total}` : 'Tek Kelime Öğretme';
    document.getElementById('teachStep').textContent = stepStr;
  } else {
    banner.style.display = 'none';
  }

  const calMap = st.calibrated_words || {};
  const calCount = Object.keys(calMap).length;
  document.querySelectorAll('[data-vocab]').forEach(btn => {
    const w = btn.dataset.vocab;
    const n = calMap[w] || 0;
    btn.classList.toggle('calibrated', n > 0);
    btn.textContent = n > 0 ? `${w} ✓` : w;
  });

  if (calCount > 0) {
    document.getElementById('calTitle').textContent = `Kişisel Kalibrasyon Aktif (${calCount} kelime tanıtıldı)`;
    document.getElementById('calDesc').textContent = 'İstediğiniz kelimenin üzerine tıklayıp 1 kez daha söyleyerek doğruluğu artırabilirsiniz.';
    document.getElementById('calResetBtn').style.display = 'inline-block';
  } else {
    document.getElementById('calTitle').textContent = 'Yüzüme ve Işığa Uyarla (Önerilen)';
    document.getElementById('calDesc').textContent = '8 temel kelimeyi 2’şer kez söyleyerek modeli kendi dudak yapınıza ve oda ışığınıza tanıtın.';
    document.getElementById('calResetBtn').style.display = 'none';
  }

  const pill = document.getElementById('statusPill');
  const txt = document.getElementById('statusText');
  const fill = document.getElementById('meterFill');

  fill.style.width = Math.min(100, st.activity || 0) + '%';
  fill.style.backgroundColor = (st.state === 'speaking') ? 'var(--green)' : 'var(--blue)';

  pill.className = 'status-pill';
  if (st.paused || livePaused) {
    txt.textContent = 'Kamera duraklatıldı';
  } else if (st.state === 'speaking') {
    pill.classList.add('speaking');
    txt.textContent = 'Dudak hareketi okunuyor...';
  } else if (st.state === 'no_face') {
    pill.classList.add('warn');
    txt.textContent = 'Yüz algılanamadı — kameraya karşıdan bakın';
  } else if (st.teach_target) {
    txt.textContent = `"${st.teach_target}" kelimesini söylemeniz bekleniyor...`;
  } else {
    txt.textContent = 'Dinliyor — listeden bir kelime söyleyin';
  }

  if (st.last_prediction && st.last_prediction.seq !== lastSeq) {
    lastSeq = st.last_prediction.seq;
    const p = st.last_prediction;
    document.getElementById('emptyState').style.display = 'none';
    document.getElementById('predictionCard').style.display = 'block';
    document.getElementById('predWord').textContent = p.word;
    document.getElementById('predConf').textContent = p.taught
      ? 'Kalibrasyona kaydedildi ✓'
      : `%${Math.round(p.prob * 100)} olasılık · ${p.mode_note || ''}`;
    document.getElementById('predGif').src = p.mouth_gif;
    document.getElementById('predMeta').textContent = p.duration_sec + ' (' + p.num_frames + ' kare)';

    const others = p.taught ? [] : (p.candidates || []).slice(1, 4);
    document.getElementById('candRow').innerHTML = others.length
      ? '<span class="cand-label">Yakın tahminler:</span>' +
        others.map(c => `<span class="cand-chip">${c.word} %${Math.round(c.prob * 100)}</span>`).join('')
      : '';
  }

  const histEl = document.getElementById('historyList');
  if (!st.history || st.history.length === 0) {
    histEl.innerHTML = '<span style="font-size:0.84rem; color:var(--ink-2);">Henüz kayıt yok</span>';
  } else {
    histEl.innerHTML = st.history.map(h =>
      `<span class="hist-item">${h.word} <small>%${Math.round(h.prob * 100)}</small></span>`
    ).join('');
  }
}

let statusBusy = false;
setInterval(async () => {
  if (currentMode !== 'live' || browserCamStarted || statusBusy) return;
  statusBusy = true;
  try {
    const res = await fetch('/api/live_status');
    const st = await res.json();
    updateLiveUI(st);
  } catch (_) {} finally {
    statusBusy = false;
  }
}, 160);

// Release MJPEG socket cleanly on page reload/close so F5 never hangs!
window.addEventListener('beforeunload', () => {
  const img = document.getElementById('mjpegFeed');
  if (img) img.src = '';
});

/* Presentation Lab Functions */
function syncLabControls() {
  document.querySelectorAll('#degPills .ctrl-pill').forEach(b => b.classList.toggle('active', b.dataset.val === labState.degradation));
  document.querySelectorAll('#restPills .ctrl-pill').forEach(b => b.classList.toggle('active', b.dataset.val === labState.restoration));
  document.getElementById('labWordSelect').value = labState.word;
}

function applyStory(id) {
  const s = STORIES.find(x => x.id === id);
  if (!s) return;
  labState.word = s.word;
  labState.sample_idx = s.sample_idx;
  labState.degradation = s.degradation;
  labState.restoration = s.restoration;
  document.querySelectorAll('.story-btn').forEach(b => b.classList.toggle('active', b.dataset.id === id));
  syncLabControls();
  runLabAnalyze();
}

function setLabDeg(val) { labState.degradation = val; syncLabControls(); runLabAnalyze(); }
function setLabRest(val) { labState.restoration = val; syncLabControls(); runLabAnalyze(); }
function pickLabWord(w) { labState.word = w; labState.sample_idx = 0; syncLabControls(); runLabAnalyze(); }
function nextLabClip() { labState.sample_idx += 1; runLabAnalyze(); }

async function runLabAnalyze() {
  const res = await fetch('/api/analyze', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      word: labState.word,
      sample_idx: labState.sample_idx,
      degradation: labState.degradation,
      restoration: labState.restoration,
      fps: 16
    })
  });
  const data = await res.json();
  if (data.error) return;

  document.getElementById('labTrue').textContent = (data.true_label || '—');
  document.getElementById('labPsnr').textContent = data.psnr;
  document.getElementById('labSsim').textContent = data.ssim;

  document.getElementById('labLenses').innerHTML = data.lenses.map(l => `
    <div class="lens-card">
      <img src="${l.gif}" alt="${l.label}"/>
      <div>${l.label}</div>
    </div>
  `).join('');

  document.getElementById('labModels').innerHTML = data.models.map(m => {
    const pct = (m.top_prob * 100).toFixed(1);
    const color = m.correct ? 'var(--green)' : 'var(--red)';
    return `
      <div class="model-row">
        <div class="model-top">
          <span>${m.name}</span>
          <span style="color:${color};">${m.top_word} (%${pct})</span>
        </div>
        <div class="bar-bg"><div class="bar-fg" style="width:${Math.max(4, pct)}%; background:${color};"></div></div>
      </div>
    `;
  }).join('');
}

window.addEventListener('keydown', (e) => {
  if (currentMode !== 'lab' || e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
  const n = parseInt(e.key, 10);
  if (n >= 1 && n <= STORIES.length) applyStory(STORIES[n - 1].id);
});

// Load Presentation Lab immediately on startup (zero camera activation until clicked!)
syncLabControls();
runLabAnalyze();
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(
        HTML_TEMPLATE,
        words=list(CLIPS_BY_WORD.keys()),
        recommended_words=RECOMMENDED_LIVE_WORDS,
        other_words=OTHER_LIVE_WORDS,
        degradations=DEGRADATION_PILLS,
        restorations=RESTORATION_PILLS,
        stories=STORY_STEPS,
    )


if __name__ == "__main__":
    load_resources()
    print(f"LipSense hazir: http://localhost:8501 ({len(MODELS)} model aktif — Sunum Deneyleri varsayilan)")
    app.run(host="127.0.0.1", port=8501, debug=False, threaded=True)
