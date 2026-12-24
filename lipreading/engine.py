"""Training, checkpointing, degradation/restoration robustness evaluation, and inference."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform
import random
import time
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from lipreading.dataset import (
    LipReadingDataset,
    build_dataset_splits,
    collate_variable_length,
    compute_channel_stats,
    compute_class_weights,
    load_manifest_rows,
)
from lipreading.metrics import (
    compute_classification_metrics,
    save_confusion_matrix_plot,
    save_per_class_csv,
    save_training_curves_plot,
)
from lipreading.models import count_parameters, create_model
from lipreading.transforms import (
     apply_degradation,
    apply_preprocessing,
    apply_restoration,
    build_tensor_channels,
    compute_mse,
    compute_psnr,
    compute_ssim,
)


@dataclass
class TrainConfig:
    arch: str = "cnn_lstm"
    processed_root: str = "data/processed"
    output_dir: str = "runs/cnn_lstm_raw"
    split_strategy: str = "auto"
    preprocess: str = "raw"
    include_frame_diff: bool = False
    augment: bool = True
    class_weighted_loss: bool = True
    embedding_dim: int = 128
    hidden_dim: int = 128
    num_layers: int = 2
    bidirectional: bool = False
    dropout: float = 0.3
    epochs: int = 25
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    num_workers: int = 0
    seed: int = 42
    device: str = "auto"
    amp: bool = True
    cache_in_memory: bool = False
    limit_train: int | None = None
    limit_eval: int | None = None


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _environment_metadata(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "device": str(device),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(device)
    return info


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    id_to_label: dict[int, str],
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_items = 0
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    all_top3: list[np.ndarray] = []

    for batch in loader:
        frames = batch["frames"].to(device, non_blocking=True)
        lengths = batch["lengths"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        logits = model(frames, lengths, mask)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        total_items += batch_size

        preds = logits.argmax(dim=-1)
        k = min(3, logits.size(-1))
        top3 = logits.topk(k=k, dim=-1).indices

        all_true.append(labels.cpu().numpy())
        all_pred.append(preds.cpu().numpy())
        all_top3.append(top3.cpu().numpy())

    y_true = np.concatenate(all_true, axis=0)
    y_pred = np.concatenate(all_pred, axis=0)
    y_top3 = np.concatenate(all_top3, axis=0)
    metrics = compute_classification_metrics(y_true, y_pred, id_to_label=id_to_label, y_Top3=y_top3)
    metrics["loss"] = round(total_loss / max(1, total_items), 5)
    return metrics


def train_experiment(config: TrainConfig) -> dict[str, Any]:
    """Run full training, select `best.pt` by validation macro-F1, and evaluate on test split."""
    seed_everything(config.seed)
    device = resolve_device(config.device)
    processed_root = Path(config.processed_root).resolve()
    out_dir = Path(config.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    splits_path = processed_root / "splits.json"
    if not splits_path.is_file() or config.split_strategy != "auto":
        build_dataset_splits(processed_root=processed_root, strategy=config.split_strategy, seed=config.seed)
    split_meta = json.loads(splits_path.read_text(encoding="utf-8"))

    train_rows, vocab = load_manifest_rows(processed_root, split="train")
    val_rows, _ = load_manifest_rows(processed_root, split="val")
    test_rows, _ = load_manifest_rows(processed_root, split="test")

    if config.limit_train is not None:
        train_rows = train_rows[: config.limit_train]
    if config.limit_eval is not None:
        val_rows = val_rows[: config.limit_eval]
        test_rows = test_rows[: config.limit_eval]

    id_to_label = {idx: word for word, idx in vocab.items()}
    labels_ordered = [id_to_label[i] for i in range(len(vocab))]

    train_ds = LipReadingDataset(
        train_rows,
        processed_root=processed_root,
        preprocess=config.preprocess,
        include_frame_diff=config.include_frame_diff,
        augment=config.augment,
        mean=None,
        std=None,
        seed=config.seed,
        cache_in_memory=config.cache_in_memory,
    )

    # Compute pixel mean/std strictly from training split to prevent data leakage.
    channel_mean, channel_std = compute_channel_stats(
        train_rows,
        processed_root=processed_root,
        preprocess=config.preprocess,
        include_frame_diff=config.include_frame_diff,
        preloaded_preprocessed=train_ds._cache if train_ds._cache_is_preprocessed else None,
    )
    train_ds.mean = channel_mean
    train_ds.std = channel_std

    val_ds = LipReadingDataset(
        val_rows,
        processed_root=processed_root,
        preprocess=config.preprocess,
        include_frame_diff=config.include_frame_diff,
        augment=False,
        mean=channel_mean,
        std=channel_std,
        seed=config.seed,
        cache_in_memory=config.cache_in_memory,
    )
    test_ds = LipReadingDataset(
        test_rows,
        processed_root=processed_root,
        preprocess=config.preprocess,
        include_frame_diff=config.include_frame_diff,
        augment=False,
        mean=channel_mean,
        std=channel_std,
        seed=config.seed,
    )

    pin_memory = device.type == "cuda"
    loader_gen = torch.Generator()
    loader_gen.manual_seed(config.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_variable_length,
        generator=loader_gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_variable_length,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_variable_length,
    )

    in_channels = 2 if config.include_frame_diff else 1
    model = create_model(
        arch=config.arch,
        num_classes=len(vocab),
        in_channels=in_channels,
        embedding_dim=config.embedding_dim,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        bidirectional=config.bidirectional,
        dropout=config.dropout,
    ).to(device)
    param_info = count_parameters(model)

    if config.class_weighted_loss:
        weights = compute_class_weights(train_rows, num_classes=len(vocab)).to(device)
        train_criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        train_criterion = nn.CrossEntropyLoss()
    eval_criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, config.epochs), eta_min=1e-6)
    use_amp = bool(config.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    run_config_payload = {
        "config": asdict(config),
        "normalization": {"mean": list(channel_mean), "std": list(channel_std)},
        "parameters": param_info,
        "split_summary": {
            "strategy": split_meta["strategy"],
            "discovered_speakers": split_meta["discovered_speakers"],
            "train_clips": len(train_rows),
            "val_clips": len(val_rows),
            "test_clips": len(test_rows),
        },
        "environment": _environment_metadata(device),
    }
    (out_dir / "config.json").write_text(json.dumps(run_config_payload, indent=2) + "\n", encoding="utf-8")
    (out_dir / "vocab.json").write_text(json.dumps(vocab, indent=2) + "\n", encoding="utf-8")

    history: list[dict[str, Any]] = []
    best_val_f1 = -1.0
    best_epoch = 0
    started = time.monotonic()

    for epoch in range(1, config.epochs + 1):
        epoch_start = time.monotonic()
        model.train()
        running_loss = 0.0
        seen = 0
        correct = 0

        for batch in train_loader:
            frames = batch["frames"].to(device, non_blocking=True)
            lengths = batch["lengths"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(frames, lengths, mask)
                loss = train_criterion(logits, labels)

            scaler.scale(loss).backward()
            if config.grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            batch_size = labels.size(0)
            running_loss += float(loss.item()) * batch_size
            seen += batch_size
            correct += int((logits.argmax(dim=-1) == labels).sum().item())

        scheduler.step()
        train_loss = running_loss / max(1, seen)
        train_acc = correct / max(1, seen)
        val_metrics = evaluate_loader(model, val_loader, eval_criterion, device, id_to_label)

        row_record = {
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
            "train_loss": round(train_loss, 5),
            "train_accuracy": round(train_acc, 4),
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_top3_accuracy": val_metrics.get("top3_accuracy", 0.0),
            "val_macro_f1": val_metrics["macro_f1"],
            "seconds": round(time.monotonic() - epoch_start, 2),
        }
        history.append(row_record)
        print(
            f"[{config.arch}|{config.preprocess}] Epoch {epoch:02d}/{config.epochs:02d} "
            f"train_loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f} "
            f"({row_record['seconds']:.1f}s)",
            flush=True,
        )

        checkpoint_payload = {
            "epoch": epoch,
            "arch": config.arch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "config": asdict(config),
            "vocab": vocab,
            "normalization": {"mean": list(channel_mean), "std": list(channel_std)},
            "val_metrics": {
                "accuracy": val_metrics["accuracy"],
                "macro_f1": val_metrics["macro_f1"],
                "top3_accuracy": val_metrics.get("top3_accuracy"),
            },
        }
        torch.save(checkpoint_payload, out_dir / "last.pt")

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = float(val_metrics["macro_f1"])
            best_epoch = epoch
            torch.save(checkpoint_payload, out_dir / "best.pt")

        if device.type == "cuda":
            torch.cuda.empty_cache()

    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    save_training_curves_plot(
        history,
        out_dir / "training_curves.png",
        title=f"{config.arch} ({config.preprocess}{'+diff' if config.include_frame_diff else ''})",
    )

    # Reload best validation checkpoint before running held-out test evaluation.
    best_ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state"])
    test_metrics = evaluate_loader(model, test_loader, eval_criterion, device, id_to_label)

    save_per_class_csv(test_metrics["per_class"], out_dir / "per_class_metrics.csv")
    save_confusion_matrix_plot(
        test_metrics["confusion_matrix"],
        labels=labels_ordered,
        output_path=out_dir / "confusion_matrix.png",
        title=f"Test Confusion Matrix — {config.arch} (Macro F1: {test_metrics['macro_f1']:.3f})",
    )

    summary = {
        "arch": config.arch,
        "preprocess": config.preprocess,
        "include_frame_diff": config.include_frame_diff,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "test_loss": test_metrics["loss"],
        "test_accuracy": test_metrics["accuracy"],
        "test_top3_accuracy": test_metrics.get("top3_accuracy"),
        "test_macro_f1": test_metrics["macro_f1"],
        "test_weighted_f1": test_metrics["weighted_f1"],
        "total_elapsed_seconds": round(time.monotonic() - started, 2),
        "parameters": param_info,
        "output_dir": str(out_dir),
    }
    full_test_report = {**summary, "per_class": test_metrics["per_class"], "confusion_matrix": test_metrics["confusion_matrix"]}
    (out_dir / "test_report.json").write_text(json.dumps(full_test_report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Test summary [{config.arch}]: best_epoch={best_epoch} "
        f"acc={test_metrics['accuracy']:.4f} top3={test_metrics.get('top3_accuracy', 0.0):.4f} "
        f"macro_f1={test_metrics['macro_f1']:.4f}",
        flush=True,
    )
    return summary


def load_trained_checkpoint(checkpoint_path: Path, device_str: str = "auto") -> tuple[nn.Module, dict[str, Any], torch.device]:
    device = resolve_device(device_str)
    ckpt = torch.load(Path(checkpoint_path).resolve(), map_location=device, weights_only=False)
    cfg = ckpt["config"]
    vocab = ckpt["vocab"]
    in_channels = 2 if cfg.get("include_frame_diff", False) else 1
    model = create_model(
        arch=cfg["arch"],
        num_classes=len(vocab),
        in_channels=in_channels,
        embedding_dim=cfg.get("embedding_dim", 128),
        hidden_dim=cfg.get("hidden_dim", 128),
        num_layers=cfg.get("num_layers", 2),
        bidirectional=cfg.get("bidirectional", False),
        dropout=cfg.get("dropout", 0.3),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt, device


def evaluate_checkpoint(
    checkpoint_path: Path,
    processed_root: Path = Path("data/processed"),
    split: str = "test",
    batch_size: int = 32,
    device_str: str = "auto",
    degradation: str = "none",
    severity: float = 1.0,
    restoration: str = "none",
) -> dict[str, Any]:
    """Evaluate a saved `.pt` checkpoint under clean or degraded/restored conditions."""
    model, ckpt, device = load_trained_checkpoint(checkpoint_path, device_str=device_str)
    cfg = ckpt["config"]
    vocab = ckpt["vocab"]
    norm = ckpt["normalization"]
    id_to_label = {idx: word for word, idx in vocab.items()}

    rows, _ = load_manifest_rows(processed_root, split=split)
    dataset = LipReadingDataset(
        rows,
        processed_root=processed_root,
        preprocess=cfg.get("preprocess", "raw"),
        include_frame_diff=cfg.get("include_frame_diff", False),
        augment=False,
        mean=tuple(norm["mean"]),
        std=tuple(norm["std"]),
        degradation=degradation,
        degradation_severity=severity,
        restoration=restoration,
        seed=cfg.get("seed", 42),
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_variable_length,
    )
    metrics = evaluate_loader(model, loader, nn.CrossEntropyLoss(), device, id_to_label)

    # Also measure average MSE / PSNR / SSIM on a sample of up to 100 clips when degraded/restored.
    quality: dict[str, float | None] = {"mse": 0.0, "psnr_db": None, "ssim": 1.0}
    if degradation != "none" or restoration != "none":
        sample_rows = rows[: min(100, len(rows))]
        mses, psnrs, ssims = [], [], []
        for idx, row in enumerate(sample_rows):
            with np.load(Path(processed_root).resolve() / row["array_path"]) as archive:
                clean = archive["frames"]
            rng = np.random.default_rng(cfg.get("seed", 42) + idx * 9973)
            altered = apply_degradation(clean, method=degradation, rng=rng, severity=severity)
            altered = apply_restoration(altered, method=restoration)
            mses.append(compute_mse(clean, altered))
            psnr_val = compute_psnr(clean, altered)
            if np.isfinite(psnr_val):
                psnrs.append(psnr_val)
            ssims.append(compute_ssim(clean, altered))
        quality = {
            "mse": round(float(np.mean(mses)), 3),
            "psnr_db": round(float(np.mean(psnrs)), 2) if psnrs else None,
            "ssim": round(float(np.mean(ssims)), 4),
        }

    return {
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "arch": cfg["arch"],
        "preprocess": cfg.get("preprocess", "raw"),
        "split": split,
        "degradation": degradation,
        "severity": severity,
        "restoration": restoration,
        "image_quality": quality,
        "accuracy": metrics["accuracy"],
        "top3_accuracy": metrics.get("top3_accuracy"),
        "macro_f1": metrics["macro_f1"],
        "loss": metrics["loss"],
    }


DEFAULT_ROBUSTNESS_SCENARIOS: tuple[tuple[str, float, str], ...] = (
    ("none", 1.0, "none"),
    ("gaussian_noise", 1.0, "none"),
    ("gaussian_noise", 1.0, "gaussian_3x3"),
    ("gaussian_noise", 1.0, "median_3x3"),
    ("salt_pepper", 1.0, "none"),
    ("salt_pepper", 1.0, "gaussian_3x3"),
    ("salt_pepper", 1.0, "median_3x3"),
    ("gaussian_blur", 1.0, "none"),
    ("low_contrast", 1.0, "none"),
    ("low_contrast", 1.0, "clahe_restore"),
    ("dark_illumination", 1.0, "none"),
    ("dark_illumination", 1.0, "clahe_restore"),
)


def evaluate_robustness_suite(
    checkpoint_path: Path,
    processed_root: Path = Path("data/processed"),
    split: str = "test",
    batch_size: int = 32,
    device_str: str = "auto",
    output_csv: Path | None = None,
) -> list[dict[str, Any]]:
    """Run systematic degradation + spatial filtering restoration suite (Guidelines Sec. 8)."""
    records: list[dict[str, Any]] = []
    for degradation, severity, restoration in DEFAULT_ROBUSTNESS_SCENARIOS:
        res = evaluate_checkpoint(
            checkpoint_path=checkpoint_path,
            processed_root=processed_root,
            split=split,
            batch_size=batch_size,
            device_str=device_str,
            degradation=degradation,
            severity=severity,
            restoration=restoration,
        )
        flat = {
            "degradation": degradation,
            "severity": severity,
            "restoration": restoration,
            "mse": res["image_quality"]["mse"],
            "psnr_db": res["image_quality"]["psnr_db"],
            "ssim": res["image_quality"]["ssim"],
            "accuracy": res["accuracy"],
            "top3_accuracy": res["top3_accuracy"],
            "macro_f1": res["macro_f1"],
        }
        records.append(flat)
        print(
            f"[robustness] deg={degradation:<17} rest={restoration:<13} "
            f"PSNR={str(flat['psnr_db']):<6} SSIM={flat['ssim']:.4f} "
            f"acc={flat['accuracy']:.4f} macro_f1={flat['macro_f1']:.4f}",
            flush=True,
        )

    target_csv = output_csv or (Path(checkpoint_path).resolve().parent / "robustness_results.csv")
    target_csv.parent.mkdir(parents=True, exist_ok=True)
    with target_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    return records


def _load_clip_frames(
    input_path: Path,
    landmarker_model: Path = Path("data/models/face_landmarker.task"),
    start_frame: int | None = None,
    end_frame: int | None = None,
) -> np.ndarray:
    """Load `(T, 64, 96)` `uint8` mouth sequence from `.npz`, cropped `.mp4`, or full-face video."""
    path = Path(input_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Input clip not found: {path}")

    if path.suffix.lower() == ".npz":
        with np.load(path) as archive:
            frames = archive["frames"]
        return frames[start_frame:end_frame]

    cap = cv2.VideoCapture(str(path))
    raw_frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            raw_frames.append(frame)
    finally:
        cap.release()

    if not raw_frames:
        raise ValueError(f"Could not decode frames from {path}")

    h, w = raw_frames[0].shape[:2]
    if (h, w) == (64, 96):
        gray = np.stack(
            [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f for f in raw_frames],
            axis=0,
        )
        return gray[start_frame:end_frame]

    # Full-face video: detect fixed lip ROI via MediaPipe Face Landmarker from prepare_grid.py.
    from prepare_grid import HEIGHT, WIDTH, mouth_box

    left, top, crop_w, crop_h = mouth_box(raw_frames, landmarker_model.resolve())
    mouths = np.stack(
        [
            cv2.resize(
                cv2.cvtColor(frame[top : top + crop_h, left : left + crop_w], cv2.COLOR_BGR2GRAY),
                (WIDTH, HEIGHT),
                interpolation=cv2.INTER_AREA,
            )
            for frame in raw_frames
        ],
        axis=0,
    )
    return mouths[start_frame:end_frame]


@torch.no_grad()
def predict_clip(
    checkpoint_path: Path,
    input_path: Path,
    top_k: int = 5,
    device_str: str = "auto",
    degradation: str = "none",
    restoration: str = "none",
    start_frame: int | None = None,
    end_frame: int | None = None,
) -> dict[str, Any]:
    """Predict top-k words and probabilities for a single `.npz` or video clip."""
    model, ckpt, device = load_trained_checkpoint(checkpoint_path, device_str=device_str)
    cfg = ckpt["config"]
    vocab = ckpt["vocab"]
    norm = ckpt["normalization"]
    id_to_label = {idx: word for word, idx in vocab.items()}

    frames = _load_clip_frames(input_path, start_frame=start_frame, end_frame=end_frame)
    if degradation != "none":
        frames = apply_degradation(frames, method=degradation)
    if restoration != "none":
        frames = apply_restoration(frames, method=restoration)
    processed = apply_preprocessing(frames, method=cfg.get("preprocess", "raw"))
    channels = build_tensor_channels(
        processed,
        include_frame_diff=cfg.get("include_frame_diff", False),
        mean=tuple(norm["mean"]),
        std=tuple(norm["std"]),
    )

    tensor = torch.from_numpy(channels).unsqueeze(0).to(device)  # (1, T, C, H, W)
    lengths = torch.tensor([channels.shape[0]], dtype=torch.long, device=device)
    mask = torch.ones((1, channels.shape[0]), dtype=torch.bool, device=device)

    logits = model(tensor, lengths, mask)
    probs = torch.softmax(logits, dim=-1).squeeze(0)
    k = min(top_k, probs.numel())
    values, indices = probs.topk(k=k)

    predictions = [
        {"rank": rank + 1, "label": id_to_label[int(idx)], "probability": round(float(val), 4)}
        for rank, (val, idx) in enumerate(zip(values.cpu().tolist(), indices.cpu().tolist()))
    ]
    return {
        "input": str(Path(input_path).resolve()),
        "arch": cfg["arch"],
        "preprocess": cfg.get("preprocess", "raw"),
        "num_frames": int(channels.shape[0]),
        "predicted_word": predictions[0]["label"],
        "confidence": predictions[0]["probability"],
        "top_k": predictions,
    }
