"""CLI entrypoint for dataset splitting, training, evaluation, robustness testing, and inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lipreading.dataset import build_dataset_splits
from lipreading.engine import (
    TrainConfig,
    evaluate_checkpoint,
    evaluate_robustness_suite,
    predict_clip,
    train_experiment,
)
from lipreading.models import MODEL_ARCHITECTURES
from lipreading.transforms import DEGRADATION_METHODS, PREPROCESS_METHODS, RESTORATION_METHODS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Word-level Visual Speech Recognition (CNN Baseline & CNN-LSTM) for CENG471."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. splits
    splits_p = subparsers.add_parser("splits", help="Build leakage-free dataset_manifest.csv and splits.json")
    splits_p.add_argument("--processed-root", type=Path, default=Path("data/processed"))
    splits_p.add_argument("--strategy", choices=("auto", "speaker", "utterance"), default="auto")
    splits_p.add_argument("--seed", type=int, default=42)

    # 2. train
    train_p = subparsers.add_parser("train", help="Train cnn_baseline or cnn_lstm model")
    train_p.add_argument("--arch", choices=MODEL_ARCHITECTURES, default="cnn_lstm")
    train_p.add_argument("--processed-root", default="data/processed")
    train_p.add_argument("--output-dir", default=None)
    train_p.add_argument("--split-strategy", choices=("auto", "speaker", "utterance"), default="auto")
    train_p.add_argument("--preprocess", choices=PREPROCESS_METHODS, default="raw")
    train_p.add_argument("--frame-diff", action="store_true", help="Stack 2nd channel |I_t - I_{t-1}|")
    train_p.add_argument("--no-augment", action="store_true")
    train_p.add_argument("--no-class-weights", action="store_true")
    train_p.add_argument("--embedding-dim", type=int, default=128)
    train_p.add_argument("--hidden-dim", type=int, default=128)
    train_p.add_argument("--num-layers", type=int, default=2)
    train_p.add_argument("--bidirectional", action="store_true")
    train_p.add_argument("--dropout", type=float, default=0.3)
    train_p.add_argument("--epochs", type=int, default=25)
    train_p.add_argument("--batch-size", type=int, default=32)
    train_p.add_argument("--lr", type=float, default=3e-4)
    train_p.add_argument("--weight-decay", type=float, default=1e-4)
    train_p.add_argument("--num-workers", type=int, default=0)
    train_p.add_argument("--seed", type=int, default=42)
    train_p.add_argument("--device", default="auto")
    train_p.add_argument("--no-amp", action="store_true")
    train_p.add_argument("--cache-in-memory", action="store_true", help="Preload preprocessed clips into RAM")
    train_p.add_argument("--limit-train", type=int, default=None)
    train_p.add_argument("--limit-eval", type=int, default=None)

    # 3. evaluate
    eval_p = subparsers.add_parser("evaluate", help="Evaluate a saved checkpoint on val or test split")
    eval_p.add_argument("--checkpoint", type=Path, required=True)
    eval_p.add_argument("--processed-root", type=Path, default=Path("data/processed"))
    eval_p.add_argument("--split", choices=("train", "val", "test"), default="test")
    eval_p.add_argument("--batch-size", type=int, default=32)
    eval_p.add_argument("--device", default="auto")
    eval_p.add_argument("--degradation", choices=DEGRADATION_METHODS, default="none")
    eval_p.add_argument("--severity", type=float, default=1.0)
    eval_p.add_argument("--restoration", choices=RESTORATION_METHODS, default="none")

    # 4. robustness
    rob_p = subparsers.add_parser(
        "robustness",
        help="Evaluate checkpoint across noise/blur/contrast degradations and spatial filters (MSE/PSNR/SSIM + F1)",
    )
    rob_p.add_argument("--checkpoint", type=Path, required=True)
    rob_p.add_argument("--processed-root", type=Path, default=Path("data/processed"))
    rob_p.add_argument("--split", choices=("val", "test"), default="test")
    rob_p.add_argument("--batch-size", type=int, default=32)
    rob_p.add_argument("--device", default="auto")
    rob_p.add_argument("--output-csv", type=Path, default=None)

    # 5. predict
    pred_p = subparsers.add_parser("predict", help="Predict spoken word from a single .npz or video clip")
    pred_p.add_argument("--checkpoint", type=Path, required=True)
    pred_p.add_argument("--input", type=Path, required=True)
    pred_p.add_argument("--top-k", type=int, default=5)
    pred_p.add_argument("--device", default="auto")
    pred_p.add_argument("--degradation", choices=DEGRADATION_METHODS, default="none")
    pred_p.add_argument("--restoration", choices=RESTORATION_METHODS, default="none")
    pred_p.add_argument("--start-frame", type=int, default=None)
    pred_p.add_argument("--end-frame", type=int, default=None)

    # 6. figures
    fig_p = subparsers.add_parser("figures", help="Generate CENG471 image processing & experiment analysis figures")
    fig_p.add_argument("--processed-root", type=Path, default=Path("data/processed"))
    fig_p.add_argument("--runs-root", type=Path, default=Path("runs"))
    fig_p.add_argument("--output-dir", type=Path, default=Path("figures"))
    fig_p.add_argument("--speaker", default="s1")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "splits":
        meta = build_dataset_splits(
            processed_root=args.processed_root,
            strategy=args.strategy,
            seed=args.seed,
        )
        compact = {
            "strategy": meta["strategy"],
            "discovered_speakers": meta["discovered_speakers"],
            "total_clips": meta["total_clips"],
            "splits": {
                k: {
                    "num_clips": v["num_clips"],
                    "num_utterances": v["num_utterances"],
                    "num_classes_present": v["num_classes_present"],
                }
                for k, v in meta["splits"].items()
            },
        }
        print(json.dumps(compact, indent=2))
        return

    if args.command == "train":
        suffix = f"{args.arch}_{args.preprocess}{'_diff' if args.frame_diff else ''}"
        out_dir = args.output_dir or f"runs/{suffix}"
        cfg = TrainConfig(
            arch=args.arch,
            processed_root=args.processed_root,
            output_dir=out_dir,
            split_strategy=args.split_strategy,
            preprocess=args.preprocess,
            include_frame_diff=args.frame_diff,
            augment=not args.no_augment,
            class_weighted_loss=not args.no_class_weights,
            embedding_dim=args.embedding_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            bidirectional=args.bidirectional,
            dropout=args.dropout,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            num_workers=args.num_workers,
            seed=args.seed,
            device=args.device,
            amp=not args.no_amp,
            cache_in_memory=args.cache_in_memory,
            limit_train=args.limit_train,
            limit_eval=args.limit_eval,
        )
        summary = train_experiment(cfg)
        print(json.dumps(summary, indent=2))
        return

    if args.command == "evaluate":
        report = evaluate_checkpoint(
            checkpoint_path=args.checkpoint,
            processed_root=args.processed_root,
            split=args.split,
            batch_size=args.batch_size,
            device_str=args.device,
            degradation=args.degradation,
            severity=args.severity,
            restoration=args.restoration,
        )
        print(json.dumps(report, indent=2))
        return

    if args.command == "robustness":
        evaluate_robustness_suite(
            checkpoint_path=args.checkpoint,
            processed_root=args.processed_root,
            split=args.split,
            batch_size=args.batch_size,
            device_str=args.device,
            output_csv=args.output_csv,
        )
        return

    if args.command == "predict":
        result = predict_clip(
            checkpoint_path=args.checkpoint,
            input_path=args.input,
            top_k=args.top_k,
            device_str=args.device,
            degradation=args.degradation,
            restoration=args.restoration,
            start_frame=args.start_frame,
            end_frame=args.end_frame,
        )
        print(json.dumps(result, indent=2))
        return

    if args.command == "figures":
        from lipreading.analysis import generate_all_figures

        generated = generate_all_figures(
            processed_root=args.processed_root,
            runs_root=args.runs_root,
            output_dir=args.output_dir,
            speaker=args.speaker,
        )
        print(json.dumps(generated, indent=2))
        return


if __name__ == "__main__":
    main()
