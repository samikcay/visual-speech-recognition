"""Shared-backbone CNN baseline and CNN-LSTM models for word-level lip reading.

Both architectures use the exact same `FrameEncoderCNN` spatial feature extractor
so experimental differences isolate temporal sequence modeling (masked temporal
average vs. recurrent LSTM dynamics). Only valid (unpadded) frames pass through
the 2D CNN so zero-padding never skews BatchNorm statistics or wastes compute.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


MODEL_ARCHITECTURES = ("cnn_baseline", "cnn_lstm")


class FrameEncoderCNN(nn.Module):
    """2D CNN mapping `(N, C, 64, 96)` mouth frames to `D`-dim embeddings.

    Adaptive `2x3` spatial pooling at the final convolutional stage preserves
    upper/lower lip vertical separation and left/center/right horizontal structure.
    """

    def __init__(self, in_channels: int = 1, embedding_dim: int = 128) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.embedding_dim = embedding_dim

        self.features = nn.Sequential(
            # 64 x 96 -> 32 x 48
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # 32 x 48 -> 16 x 24
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # 16 x 24 -> 8 x 12
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # 8 x 12 -> 2 x 3 spatially structured grid
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 3)),
        )
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 2 * 3, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(self.features(x))


def encode_valid_frames(
    encoder: FrameEncoderCNN,
    frames: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Encode only unpadded frames `(B, T, C, H, W)` into `(B, T, D)` sequence features."""
    if frames.ndim != 5:
        raise ValueError(f"Expected 5D frames tensor (B, T, C, H, W), got {tuple(frames.shape)}")
    batch_size, max_time = frames.shape[:2]
    if mask.shape != (batch_size, max_time):
        raise ValueError(f"Mask shape {tuple(mask.shape)} does not match (B, T)=({batch_size}, {max_time})")

    valid_frames = frames[mask]  # (N_valid, C, H, W)
    valid_embeddings = encoder(valid_frames)  # (N_valid, D)
    sequence_features = valid_embeddings.new_zeros((batch_size, max_time, encoder.embedding_dim))
    sequence_features[mask] = valid_embeddings
    return sequence_features


class CNNBaseline(nn.Module):
    """Order-agnostic baseline: frame-level 2D CNN + masked temporal mean pooling."""

    def __init__(
        self,
        num_classes: int = 26,
        in_channels: int = 1,
        embedding_dim: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.encoder = FrameEncoderCNN(in_channels=in_channels, embedding_dim=embedding_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(embedding_dim, num_classes),
        )

    def forward(
        self,
        frames: torch.Tensor,
        lengths: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mask is None:
            max_time = frames.shape[1]
            mask = torch.arange(max_time, device=frames.device).unsqueeze(0) < lengths.unsqueeze(1)
        seq_features = encode_valid_frames(self.encoder, frames, mask)  # (B, T, D)
        denom = lengths.to(device=seq_features.device, dtype=seq_features.dtype).clamp_min(1.0).unsqueeze(1)
        pooled = seq_features.sum(dim=1) / denom
        return self.classifier(pooled)


class CNNLSTM(nn.Module):
    """Order-aware temporal model: shared 2D CNN + packed LSTM over valid frame lengths."""

    def __init__(
        self,
        num_classes: int = 26,
        in_channels: int = 1,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        bidirectional: bool = False,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.bidirectional = bidirectional
        self.encoder = FrameEncoderCNN(in_channels=in_channels, embedding_dim=embedding_dim)
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
            bidirectional=bidirectional,
        )
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(out_dim, num_classes),
        )

    def forward(
        self,
        frames: torch.Tensor,
        lengths: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mask is None:
            max_time = frames.shape[1]
            mask = torch.arange(max_time, device=frames.device).unsqueeze(0) < lengths.unsqueeze(1)
        seq_features = encode_valid_frames(self.encoder, frames, mask)  # (B, T, D)
        packed = pack_padded_sequence(
            seq_features,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (h_n, _) = self.lstm(packed)
        if self.bidirectional:
            # Concatenate last layer's forward final state and backward initial state.
            final_state = torch.cat([h_n[-2], h_n[-1]], dim=-1)
        else:
            final_state = h_n[-1]
        return self.classifier(final_state)


def create_model(
    arch: str,
    num_classes: int = 26,
    in_channels: int = 1,
    embedding_dim: int = 128,
    hidden_dim: int = 128,
    num_layers: int = 2,
    bidirectional: bool = False,
    dropout: float = 0.3,
) -> nn.Module:
    """Instantiate `cnn_baseline` or `cnn_lstm` from uniform configuration parameters."""
    if arch == "cnn_baseline":
        return CNNBaseline(
            num_classes=num_classes,
            in_channels=in_channels,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )
    if arch == "cnn_lstm":
        return CNNLSTM(
            num_classes=num_classes,
            in_channels=in_channels,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            bidirectional=bidirectional,
            dropout=dropout,
        )
    raise ValueError(f"Unknown model architecture {arch!r}. Expected one of {MODEL_ARCHITECTURES}")


def count_parameters(model: nn.Module) -> dict[str, Any]:
    """Return total and trainable parameter counts for reproducible reporting."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}
