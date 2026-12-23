import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from lipreading.dataset import (
    LipReadingDataset,
    build_dataset_splits,
    collate_variable_length,
    load_manifest_rows,
)
from lipreading.engine import TrainConfig, evaluate_checkpoint, predict_clip, train_experiment
from lipreading.models import create_model


def _create_synthetic_processed_root(root: Path, speakers: tuple[str, ...] = ("s11",)) -> dict[str, int]:
    vocab = {"bin": 0, "blue": 1, "at": 2, "two": 3}
    rng = np.random.default_rng(99)

    for spk in speakers:
        spk_dir = root / spk
        (spk_dir / "arrays").mkdir(parents=True, exist_ok=True)
        (spk_dir / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")

        rows = []
        for utt_idx in range(12):
            utt_id = f"utt{utt_idx:02d}"
            for pos, (word, label_id) in enumerate(vocab.items()):
                num_frames = 1 if (word == "at" and utt_idx % 3 == 0) else (4 + (pos + utt_idx) % 5)
                frames = rng.integers(60, 190, size=(num_frames, 64, 96), dtype=np.uint8)
                sample_id = f"{spk}_{utt_id}_{pos:02d}_{word}"
                rel_array = f"arrays/{word}/{sample_id}.npz"
                target = spk_dir / rel_array
                target.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(target, frames=frames)
                rows.append(
                    {
                        "sample_id": sample_id,
                        "speaker_id": spk,
                        "utterance_id": utt_id,
                        "label": word,
                        "label_id": label_id,
                        "split": "unassigned",
                        "start_tick": pos * 1000,
                        "end_tick": (pos + 1) * 1000,
                        "start_frame": pos * 4,
                        "end_frame_exclusive": pos * 4 + num_frames,
                        "num_frames": num_frames,
                        "fps": 25,
                        "video_path": f"clips/{word}/{sample_id}.mp4",
                        "array_path": rel_array,
                    }
                )
        with (spk_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return vocab


class DatasetModelAndEngineTests(unittest.TestCase):
    def test_single_speaker_auto_split_prevents_utterance_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_synthetic_processed_root(root, speakers=("s11",))
            meta = build_dataset_splits(processed_root=root, strategy="auto", seed=42)
            self.assertEqual(meta["strategy"], "utterance")

            train_rows, _ = load_manifest_rows(root, split="train")
            val_rows, _ = load_manifest_rows(root, split="val")
            test_rows, _ = load_manifest_rows(root, split="test")

            train_utts = {(r["speaker_id"], r["utterance_id"]) for r in train_rows}
            val_utts = {(r["speaker_id"], r["utterance_id"]) for r in val_rows}
            test_utts = {(r["speaker_id"], r["utterance_id"]) for r in test_rows}
            self.assertFalse(train_utts & val_utts)
            self.assertFalse(train_utts & test_utts)
            self.assertFalse(val_utts & test_utts)

    def test_multi_speaker_auto_split_prevents_speaker_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_synthetic_processed_root(root, speakers=("s1", "s2", "s3", "s4", "s5", "s11"))
            meta = build_dataset_splits(processed_root=root, strategy="auto", seed=42)
            self.assertEqual(meta["strategy"], "speaker")

            train_spks = set(meta["splits"]["train"]["speakers"])
            val_spks = set(meta["splits"]["val"]["speakers"])
            test_spks = set(meta["splits"]["test"]["speakers"])
            self.assertFalse(train_spks & val_spks)
            self.assertFalse(train_spks & test_spks)
            self.assertFalse(val_spks & test_spks)

    def test_models_are_invariant_to_extra_zero_padding(self) -> None:
        torch.manual_seed(0)
        frames = torch.randn(3, 6, 1, 64, 96)
        lengths = torch.tensor([6, 1, 4], dtype=torch.long)
        mask = torch.arange(6).unsqueeze(0) < lengths.unsqueeze(1)
        frames_masked = frames * mask.view(3, 6, 1, 1, 1)

        extra_pad = torch.zeros(3, 4, 1, 64, 96)
        frames_extended = torch.cat([frames_masked, extra_pad], dim=1)
        mask_extended = torch.arange(10).unsqueeze(0) < lengths.unsqueeze(1)

        for arch, bidir in (("cnn_baseline", False), ("cnn_lstm", False), ("cnn_lstm", True)):
            model = create_model(
                arch=arch,
                num_classes=4,
                in_channels=1,
                embedding_dim=32,
                hidden_dim=32,
                num_layers=1,
                bidirectional=bidir,
            )
            model.eval()
            out_a = model(frames_masked, lengths, mask)
            out_b = model(frames_extended, lengths, mask_extended)
            self.assertTrue(torch.allclose(out_a, out_b, atol=1e-5), msg=f"Padding changed logits for {arch}")

    def test_end_to_end_train_evaluate_and_predict_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "processed"
            out_dir = Path(tmp) / "run"
            _create_synthetic_processed_root(root, speakers=("s11",))

            rows, _ = load_manifest_rows(root, split="train")
            ds = LipReadingDataset(rows[:4], processed_root=root, preprocess="clahe", include_frame_diff=True)
            batch = collate_variable_length([ds[0], ds[1], ds[2]])
            self.assertEqual(batch["frames"].shape[2:], (2, 64, 96))

            cfg = TrainConfig(
                arch="cnn_lstm",
                processed_root=str(root),
                output_dir=str(out_dir),
                preprocess="clahe",
                include_frame_diff=True,
                embedding_dim=32,
                hidden_dim=32,
                num_layers=1,
                epochs=2,
                batch_size=8,
                device="cpu",
                amp=False,
            )
            summary = train_experiment(cfg)
            self.assertTrue((out_dir / "best.pt").is_file())
            self.assertTrue((out_dir / "confusion_matrix.png").is_file())
            self.assertTrue((out_dir / "training_curves.png").is_file())
            self.assertIn("test_macro_f1", summary)

            eval_res = evaluate_checkpoint(
                checkpoint_path=out_dir / "best.pt",
                processed_root=root,
                split="test",
                device_str="cpu",
                degradation="salt_pepper",
                restoration="median_3x3",
            )
            self.assertIsNotNone(eval_res["image_quality"]["psnr_db"])

            sample_npz = root / rows[0]["array_path"]
            pred = predict_clip(out_dir / "best.pt", sample_npz, top_k=3, device_str="cpu")
            self.assertEqual(len(pred["top_k"]), 3)


if __name__ == "__main__":
    unittest.main()
