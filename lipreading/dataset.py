"""Dataset discovery, leakage-free splitting, and variable-length PyTorch Dataset.

Supports two partitioning strategies without code changes:
- `speaker`: Speaker-independent train/val/test split when >= 3 speakers are processed.
- `utterance`: Utterance-grouped stratified 80/10/10 split (zero video overlap across
  partitions) so single-speaker development on `s11` runs immediately with zero downloads.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from lipreading.transforms import (
    apply_degradation,
    apply_preprocessing,
    apply_restoration,
    augment_clip_consistent,
    build_tensor_channels,
)


SPLITS = ("train", "val", "test")


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def discover_speaker_manifests(processed_root: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load and validate all `s*/manifest.csv` and `s*/vocab.json` under `processed_root`."""
    root = Path(processed_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Processed data root not found: {root}")

    speaker_dirs = sorted(
        d for d in root.iterdir()
        if d.is_dir() and d.name.startswith("s") and d.name[1:].isdigit() and (d / "manifest.csv").is_file()
    )
    if not speaker_dirs:
        raise FileNotFoundError(f"No processed speaker manifests found under {root}")

    vocab: dict[str, int] | None = None
    all_rows: list[dict[str, Any]] = []

    for speaker_dir in speaker_dirs:
        vocab_path = speaker_dir / "vocab.json"
        if not vocab_path.is_file():
            raise FileNotFoundError(f"Missing vocab.json in {speaker_dir}")
        current_vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        if vocab is None:
            vocab = current_vocab
        elif current_vocab != vocab:
            raise ValueError(f"Vocabulary mismatch in {speaker_dir}")

        with (speaker_dir / "manifest.csv").open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                rel_array = f"{speaker_dir.name}/{row['array_path']}"
                rel_video = f"{speaker_dir.name}/{row['video_path']}"
                all_rows.append(
                    {
                        "sample_id": row["sample_id"],
                        "speaker_id": row["speaker_id"],
                        "utterance_id": row["utterance_id"],
                        "label": row["label"],
                        "label_id": int(row["label_id"]),
                        "split": row.get("split", "unassigned"),
                        "start_tick": int(row["start_tick"]),
                        "end_tick": int(row["end_tick"]),
                        "start_frame": int(row["start_frame"]),
                        "end_frame_exclusive": int(row["end_frame_exclusive"]),
                        "num_frames": int(row["num_frames"]),
                        "fps": int(row["fps"]),
                        "video_path": rel_video,
                        "array_path": rel_array,
                    }
                )

    assert vocab is not None
    return all_rows, vocab


def _assign_utterance_groups_stratified(
    rows: list[dict[str, Any]],
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> dict[tuple[str, str], str]:
    """Partition `(speaker_id, utterance_id)` groups into train/val/test without leakage.

    Uses rarity-ordered greedy group assignment so even rarer digit classes (100 clips
    per speaker) are distributed proportionally across train, val, and test.
    """
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    utterance_labels: dict[tuple[str, str], list[int]] = defaultdict(list)
    global_label_counts: Counter[int] = Counter()
    for row in rows:
        key = (row["speaker_id"], row["utterance_id"])
        label_id = int(row["label_id"])
        utterance_labels[key].append(label_id)
        global_label_counts[label_id] += 1

    groups = sorted(utterance_labels.keys())
    if len(groups) < 3:
        raise ValueError(f"Need at least 3 utterances to split train/val/test, found {len(groups)}")

    rng = np.random.default_rng(seed)
    shuffled = list(groups)
    rng.shuffle(shuffled)
    # Sort primarily by the rarest word contained in the utterance so rare words balance first.
    shuffled.sort(key=lambda g: min(global_label_counts[label_id] for label_id in utterance_labels[g]))

    total_groups = len(shuffled)
    target_val = max(1, int(round(total_groups * ratios[1])))
    target_test = max(1, int(round(total_groups * ratios[2])))
    target_train = total_groups - target_val - target_test
    if target_train < 1:
        raise ValueError("Not enough utterances for train split")

    group_targets = {"train": target_train, "val": target_val, "test": target_test}
    ratio_map = {"train": ratios[0], "val": ratios[1], "test": ratios[2]}
    assigned_group_counts = {"train": 0, "val": 0, "test": 0}
    split_label_counts: dict[str, Counter[int]] = {s: Counter() for s in SPLITS}
    assignment: dict[tuple[str, str], str] = {}

    for group in shuffled:
        labels_in_group = utterance_labels[group]
        candidates = [s for s in SPLITS if assigned_group_counts[s] < group_targets[s]]
        # Pick the split that is furthest below its proportional share for this utterance's labels.
        best_split = min(
            candidates,
            key=lambda s: (
                sum(
                    split_label_counts[s][lbl] / max(1.0, global_label_counts[lbl] * ratio_map[s])
                    for lbl in labels_in_group
                )
                / max(1, len(labels_in_group)),
                assigned_group_counts[s] / max(1, group_targets[s]),
            ),
        )
        assignment[group] = best_split
        assigned_group_counts[best_split] += 1
        for lbl in labels_in_group:
            split_label_counts[best_split][lbl] += 1

    return assignment


def _assign_speaker_groups(
    speakers: list[str],
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
    explicit_splits: dict[str, list[str]] | None = None,
) -> dict[str, str]:
    """Assign entire speakers to train/val/test without speaker overlap."""
    unique_speakers = sorted(set(speakers))
    if explicit_splits is not None:
        speaker_to_split: dict[str, str] = {}
        for split_name in SPLITS:
            for spk in explicit_splits.get(split_name, []):
                if spk in speaker_to_split:
                    raise ValueError(f"Speaker {spk} assigned to multiple splits")
                speaker_to_split[spk] = split_name
        missing = [s for s in unique_speakers if s not in speaker_to_split]
        if missing:
            raise ValueError(f"Explicit speaker splits missing speakers: {missing}")
        return speaker_to_split

    if len(unique_speakers) < 3:
        raise ValueError(
            f"Speaker-independent split requires at least 3 speakers, found {unique_speakers}. "
            "Use strategy='utterance' or strategy='auto' for single-speaker development."
        )

    rng = np.random.default_rng(seed)
    ordered = list(unique_speakers)
    rng.shuffle(ordered)
    n_total = len(ordered)
    n_val = max(1, int(round(n_total * ratios[1])))
    n_test = max(1, int(round(n_total * ratios[2])))
    n_train = n_total - n_val - n_test
    if n_train < 1:
        raise ValueError("Not enough speakers left for training split")

    mapping: dict[str, str] = {}
    for spk in ordered[:n_train]:
        mapping[spk] = "train"
    for spk in ordered[n_train : n_train + n_val]:
        mapping[spk] = "val"
    for spk in ordered[n_train + n_val :]:
        mapping[spk] = "test"
    return mapping


def build_dataset_splits(
    processed_root: Path = Path("data/processed"),
    strategy: str = "auto",
    ratios: tuple[float, float, float] | None = None,
    seed: int = 42,
    explicit_speaker_splits: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Create leakage-verified `dataset_manifest.csv`, `vocab.json`, and `splits.json`."""
    root = Path(processed_root).resolve()
    rows, vocab = discover_speaker_manifests(root)
    speakers = sorted({row["speaker_id"] for row in rows})

    resolved_strategy = strategy
    if resolved_strategy == "auto":
        resolved_strategy = "speaker" if len(speakers) >= 3 else "utterance"

    if resolved_strategy == "speaker":
        active_ratios = ratios or (0.7, 0.15, 0.15)
        spk_map = _assign_speaker_groups(speakers, ratios=active_ratios, seed=seed, explicit_splits=explicit_speaker_splits)
        for row in rows:
            row["split"] = spk_map[row["speaker_id"]]
        # Verify zero speaker overlap.
        split_speakers = {s: sorted({r["speaker_id"] for r in rows if r["split"] == s}) for s in SPLITS}
        if (
            set(split_speakers["train"]) & set(split_speakers["val"])
            or set(split_speakers["train"]) & set(split_speakers["test"])
            or set(split_speakers["val"]) & set(split_speakers["test"])
        ):
            raise AssertionError("Speaker leakage detected across splits")
    elif resolved_strategy == "utterance":
        active_ratios = ratios or (0.8, 0.1, 0.1)
        utt_map = _assign_utterance_groups_stratified(rows, ratios=active_ratios, seed=seed)
        for row in rows:
            row["split"] = utt_map[(row["speaker_id"], row["utterance_id"])]
        # Verify zero utterance overlap.
        split_utts = {
            s: {(r["speaker_id"], r["utterance_id"]) for r in rows if r["split"] == s}
            for s in SPLITS
        }
        if (
            split_utts["train"] & split_utts["val"]
            or split_utts["train"] & split_utts["test"]
            or split_utts["val"] & split_utts["test"]
        ):
            raise AssertionError("Utterance leakage detected across splits")
        split_speakers = {s: sorted({r["speaker_id"] for r in rows if r["split"] == s}) for s in SPLITS}
    else:
        raise ValueError(f"Unknown split strategy {strategy!r}. Expected 'auto', 'speaker', or 'utterance'")

    manifest_path = root / "dataset_manifest.csv"
    tmp_manifest = root / "dataset_manifest.csv.tmp"
    with tmp_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    tmp_manifest.replace(manifest_path)

    _atomic_write_json(root / "vocab.json", vocab)

    split_summary: dict[str, Any] = {}
    for split_name in SPLITS:
        subset = [r for r in rows if r["split"] == split_name]
        counts = dict(sorted(Counter(r["label"] for r in subset).items()))
        split_summary[split_name] = {
            "num_clips": len(subset),
            "num_utterances": len({(r["speaker_id"], r["utterance_id"]) for r in subset}),
            "speakers": split_speakers[split_name],
            "num_classes_present": len(counts),
            "class_counts": counts,
        }

    metadata = {
        "strategy": resolved_strategy,
        "seed": seed,
        "ratios": list(active_ratios),
        "discovered_speakers": speakers,
        "total_clips": len(rows),
        "vocabulary_size": len(vocab),
        "splits": split_summary,
    }
    _atomic_write_json(root / "splits.json", metadata)
    return metadata


def load_manifest_rows(
    processed_root: Path = Path("data/processed"),
    split: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load unified `dataset_manifest.csv` and `vocab.json` (building splits automatically if missing)."""
    root = Path(processed_root).resolve()
    manifest_path = root / "dataset_manifest.csv"
    vocab_path = root / "vocab.json"
    if not manifest_path.is_file() or not vocab_path.is_file():
        build_dataset_splits(processed_root=root, strategy="auto")

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if split is not None and row["split"] != split:
                continue
            rows.append(
                {
                    "sample_id": row["sample_id"],
                    "speaker_id": row["speaker_id"],
                    "utterance_id": row["utterance_id"],
                    "label": row["label"],
                    "label_id": int(row["label_id"]),
                    "split": row["split"],
                    "num_frames": int(row["num_frames"]),
                    "fps": int(row["fps"]),
                    "video_path": row["video_path"],
                    "array_path": row["array_path"],
                }
            )
    return rows, vocab


def compute_channel_stats(
    rows: list[dict[str, Any]],
    processed_root: Path,
    preprocess: str = "raw",
    include_frame_diff: bool = False,
    preloaded_preprocessed: list[np.ndarray] | None = None,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compute per-channel pixel mean and std strictly from training clips."""
    root = Path(processed_root).resolve()
    channels = 2 if include_frame_diff else 1
    pixel_sum = np.zeros(channels, dtype=np.float64)
    pixel_sq_sum = np.zeros(channels, dtype=np.float64)
    total_pixels = 0

    if preloaded_preprocessed is not None:
        iterator = preloaded_preprocessed
    else:
        iterator = None

    for idx, row in enumerate(rows):
        if iterator is not None:
            processed = iterator[idx]
        else:
            with np.load(root / row["array_path"]) as archive:
                frames = archive["frames"]
            processed = apply_preprocessing(frames, method=preprocess)
        tensor_np = build_tensor_channels(processed, include_frame_diff=include_frame_diff)  # (T, C, H, W)
        t, _, h, w = tensor_np.shape
        pixel_sum += tensor_np.sum(axis=(0, 2, 3), dtype=np.float64)
        pixel_sq_sum += np.square(tensor_np, dtype=np.float64).sum(axis=(0, 2, 3))
        total_pixels += t * h * w

    if total_pixels == 0:
        raise ValueError("Cannot compute normalization stats on empty training split")

    mean = pixel_sum / total_pixels
    variance = np.maximum(pixel_sq_sum / total_pixels - np.square(mean), 1e-8)
    std = np.sqrt(variance)
    return tuple(float(m) for m in mean), tuple(float(s) for s in std)


def compute_class_weights(rows: list[dict[str, Any]], num_classes: int) -> torch.Tensor:
    """Inverse-frequency balanced class weights normalized to mean `1.0`."""
    counts = Counter(int(r["label_id"]) for r in rows)
    weights = np.ones(num_classes, dtype=np.float32)
    total = max(1, len(rows))
    for class_idx in range(num_classes):
        count = counts.get(class_idx, 0)
        weights[class_idx] = total / (num_classes * count) if count > 0 else 1.0
    weights /= weights.mean()
    return torch.from_numpy(weights)


class LipReadingDataset(Dataset):
    """Variable-length grayscale mouth clip dataset with classical IP hooks."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        processed_root: Path = Path("data/processed"),
        preprocess: str = "raw",
        include_frame_diff: bool = False,
        augment: bool = False,
        mean: tuple[float, ...] | None = None,
        std: tuple[float, ...] | None = None,
        degradation: str = "none",
        degradation_severity: float = 1.0,
        restoration: str = "none",
        seed: int = 42,
        cache_in_memory: bool = False,
    ) -> None:
        if not rows:
            raise ValueError("LipReadingDataset initialized with zero rows")
        self.rows = rows
        self.processed_root = Path(processed_root).resolve()
        self.preprocess = preprocess
        self.include_frame_diff = include_frame_diff
        self.augment = augment
        self.mean = mean
        self.std = std
        self.degradation = degradation
        self.degradation_severity = degradation_severity
        self.restoration = restoration
        self.seed = seed
        self.cache_in_memory = cache_in_memory
        self._cache: list[np.ndarray] | None = None
        self._cache_is_preprocessed = False

        if cache_in_memory:
            self._preload_cache()

    def _preload_cache(self) -> None:
        clean_mode = self.degradation == "none" and self.restoration == "none"
        cached: list[np.ndarray] = []
        for idx in range(len(self.rows)):
            frames = self.load_raw_frames(idx)
            if clean_mode:
                frames = apply_preprocessing(frames, method=self.preprocess)
            cached.append(frames)
        self._cache = cached
        self._cache_is_preprocessed = clean_mode

    def __len__(self) -> int:
        return len(self.rows)

    def load_raw_frames(self, index: int) -> np.ndarray:
        row = self.rows[index]
        array_file = self.processed_root / row["array_path"]
        with np.load(array_file) as archive:
            return archive["frames"]

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        if self._cache is not None and self._cache_is_preprocessed:
            frames = self._cache[index]
        else:
            frames = self._cache[index] if self._cache is not None else self.load_raw_frames(index)

            if self.degradation != "none":
                det_rng = np.random.default_rng(self.seed + index * 9973)
                frames = apply_degradation(
                    frames,
                    method=self.degradation,
                    rng=det_rng,
                    severity=self.degradation_severity,
                )
            if self.restoration != "none":
                frames = apply_restoration(frames, method=self.restoration)

            frames = apply_preprocessing(frames, method=self.preprocess)

        if self.augment:
            # Draw from torch's worker-aware RNG so epochs & DataLoader workers vary reproducibly.
            aug_seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
            frames = augment_clip_consistent(frames, rng=np.random.default_rng(aug_seed))

        channels = build_tensor_channels(
            frames,
            include_frame_diff=self.include_frame_diff,
            mean=self.mean,
            std=self.std,
        )
        return {
            "frames": torch.from_numpy(channels),  # (T, C, H, W)
            "length": int(channels.shape[0]),
            "label": int(row["label_id"]),
            "sample_id": row["sample_id"],
        }


def collate_variable_length(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad `(T_i, C, H, W)` sequences to `(B, T_max, C, H, W)` and create boolean mask."""
    if not batch:
        raise ValueError("Empty batch passed to collate_variable_length")

    lengths = torch.tensor([item["length"] for item in batch], dtype=torch.long)
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    sample_ids = [item["sample_id"] for item in batch]

    max_len = int(lengths.max().item())
    _, channels, height, width = batch[0]["frames"].shape
    padded = batch[0]["frames"].new_zeros((len(batch), max_len, channels, height, width))
    mask = torch.zeros((len(batch), max_len), dtype=torch.bool)

    for idx, item in enumerate(batch):
        seq = item["frames"]
        seq_len = seq.shape[0]
        padded[idx, :seq_len] = seq
        mask[idx, :seq_len] = True

    return {
        "frames": padded,
        "lengths": lengths,
        "mask": mask,
        "labels": labels,
        "sample_ids": sample_ids,
    }
