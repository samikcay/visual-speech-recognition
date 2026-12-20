"""Prepare native-length grayscale mouth clips from GRID videos and alignments."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import tempfile
import time


VOCABULARY = tuple(sorted((
    "bin", "lay", "place", "set", "blue", "green", "red", "white",
    "at", "by", "in", "with", "zero", "one", "two", "three", "four",
    "five", "six", "seven", "eight", "nine", "again", "now", "please", "soon",
)))
FRAME_TICKS = 1000  # GRID alignment samples at 25 kHz, video at 25 fps.
FPS = 25
WIDTH, HEIGHT = 96, 64
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def frame_range(start_tick, end_tick, frame_count):
    if not 0 <= start_tick < end_tick <= frame_count * FRAME_TICKS:
        raise ValueError(f"Alignment outside decoded video: {start_tick}, {end_tick}")
    first = (start_tick + FRAME_TICKS - 1) // FRAME_TICKS
    stop = (end_tick + FRAME_TICKS - 1) // FRAME_TICKS
    if first >= stop:
        raise ValueError("Word interval contains no original video frame")
    return range(first, stop)


def read_alignment(path):
    words = []
    previous_end = 0
    for line in path.read_text(encoding="ascii").splitlines():
        start, end, label = line.split()
        start, end = int(start), int(end)
        if start < previous_end or end < start:
            raise ValueError(f"Overlapping or reversed alignment in {path.name}")
        previous_end = end
        if label in VOCABULARY:
            words.append((start, end, label))
        elif label not in {"sil", "sp"} and not (len(label) == 1 and label.isalpha()):
            raise ValueError(f"Unknown label {label!r} in {path.name}")
    if not words:
        raise ValueError(f"No target words in {path.name}")
    return words


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def decode_video(path):
    import cv2

    reader = cv2.VideoCapture(str(path))
    try:
        if not reader.isOpened() or not math.isclose(reader.get(cv2.CAP_PROP_FPS), FPS):
            raise ValueError("Expected a readable 25 fps GRID video")
        frames = []
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            frames.append(frame)
        if not frames:
            raise ValueError("No decoded frames")
        declared = round(reader.get(cv2.CAP_PROP_FRAME_COUNT))
        if declared > 0 and len(frames) != declared:
            raise ValueError(f"Decoded {len(frames)} of {declared} declared frames")
        return frames
    finally:
        reader.release()


def mouth_box(frames, model):
    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarksConnections

    height, width = frames[0].shape[:2]
    lip_indices = sorted({
        index for connection in FaceLandmarksConnections.FACE_LANDMARKS_LIPS
        for index in (connection.start, connection.end)
    })
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
    )
    all_points = []
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        for index, frame in enumerate(frames):
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )
            result = detector.detect_for_video(image, index * 40)
            if not result.face_landmarks:
                raise ValueError(f"Face not found in frame {index}")
            landmarks = result.face_landmarks[0]
            all_points.extend((landmarks[i].x * width, landmarks[i].y * height) for i in lip_indices)

    # One box enclosing the lips throughout the utterance avoids crop jitter.
    points = np.asarray(all_points)
    low, high = points.min(axis=0), points.max(axis=0)
    center_x, center_y = (low + high) / 2
    crop_width = math.ceil(max(48, (high[0] - low[0]) * 1.5, (high[1] - low[1]) * 2.25) / 3) * 3
    crop_height = crop_width * 2 // 3
    if crop_width > width or crop_height > height:
        raise ValueError("Mouth movement needs a crop larger than the source frame")
    left = min(max(round(center_x - crop_width / 2), 0), width - crop_width)
    top = min(max(round(center_y - crop_height / 2), 0), height - crop_height)
    if not (left <= low[0] and top <= low[1] and high[0] < left + crop_width and high[1] < top + crop_height):
        raise ValueError("Mouth landmarks extend outside the crop")
    return left, top, crop_width, crop_height


def write_clip(path, frames):
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT), False)
    try:
        if not writer.isOpened():
            raise ValueError("MP4 encoder could not be opened")
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    decoded = decode_video(path)
    if len(decoded) != len(frames) or decoded[0].shape[:2] != (HEIGHT, WIDTH):
        raise ValueError("Encoded clip changed frame count or dimensions")


def process_utterance(job):
    video, alignment, model, output, speaker, run_signature = job
    stem = video.stem
    marker = output / "records" / f"{stem}.json"
    try:
        fingerprint = f"{run_signature}:{digest(video)}:{digest(alignment)}"
        if marker.exists():
            saved = json.loads(marker.read_text(encoding="utf-8"))
            if saved["fingerprint"] == fingerprint and all(
                (output / row[key]).is_file()
                for row in saved["rows"] for key in ("video_path", "array_path")
            ):
                return saved

        import cv2
        import numpy as np

        cv2.setNumThreads(1)
        frames = decode_video(video)
        words = read_alignment(alignment)
        box = mouth_box(frames, model)
        left, top, crop_width, crop_height = box
        mouths = np.stack([
            cv2.resize(
                cv2.cvtColor(frame[top:top + crop_height, left:left + crop_width], cv2.COLOR_BGR2GRAY),
                (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA,
            )
            for frame in frames
        ])
        rows = []
        with tempfile.TemporaryDirectory(dir=output / ".work") as staging:
            staging = Path(staging)
            for position, (start, end, label) in enumerate(words):
                indices = frame_range(start, end, len(frames))
                sample_id = f"{speaker}_{stem}_{position:02d}_{label}"
                selected = mouths[indices.start:indices.stop]
                array_name, video_name = sample_id + ".npz", sample_id + ".mp4"
                np.savez_compressed(staging / array_name, frames=selected)
                write_clip(staging / video_name, selected)
                rows.append({
                    "sample_id": sample_id, "speaker_id": speaker, "utterance_id": stem,
                    "label": label, "label_id": VOCABULARY.index(label), "split": "unassigned",
                    "start_tick": start, "end_tick": end,
                    "start_frame": indices.start, "end_frame_exclusive": indices.stop,
                    "num_frames": len(selected), "fps": FPS,
                    "video_path": f"clips/{label}/{video_name}",
                    "array_path": f"arrays/{label}/{array_name}",
                })
            # A completion record is written only after every word has been encoded.
            for row in rows:
                for key in ("array_path", "video_path"):
                    destination = output / row[key]
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    (staging / destination.name).replace(destination)
        saved = {"fingerprint": fingerprint, "utterance_id": stem, "mouth_box_xywh": box, "rows": rows}
        atomic_json(marker, saved)
        return saved
    except Exception as error:
        return {"utterance_id": stem, "error": f"{type(error).__name__}: {error}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speaker", default="s11")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    if not args.speaker.startswith("s") or not args.speaker[1:].isdigit():
        parser.error("speaker must be a GRID identifier such as s11")

    # These affect only this process and its preprocessing workers.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    root = args.data_root.resolve()
    model = root / "models" / "face_landmarker.task"
    videos = sorted((root / "raw" / "video" / args.speaker).glob("*.mpg"))
    labels = root / "raw" / "alignments" / args.speaker
    if not videos or not model.is_file():
        parser.error(f"Expected raw videos and model at {model}. Model URL: {MODEL_URL}")
    if args.limit:
        videos = videos[:args.limit]
    missing = [video.stem for video in videos if not (labels / f"{video.stem}.align").is_file()]
    if missing:
        parser.error(f"Missing alignments: {missing[:10]}")

    output = root / "processed" / args.speaker
    for name in ("records", ".work"):
        (output / name).mkdir(parents=True, exist_ok=True)
    config = {
        "speaker": args.speaker, "fps": FPS, "alignment_sample_rate": 25000,
        "width": WIDTH, "height": HEIGHT, "dtype": "uint8", "pixel_range": [0, 255],
        "normalization": "Divide frames by 255.0 in the model input pipeline",
        "length": "native; mask padding during training", "split": "unassigned",
        "crop": "fixed per utterance; all-frame lip landmarks; 50 percent margin; 3:2 aspect ratio",
        "source": "https://zenodo.org/records/3625687", "license": "CC-BY-4.0",
        "model_url": MODEL_URL, "model_sha256": digest(model), "script_sha256": digest(Path(__file__)),
        "versions": {name: importlib.metadata.version(name) for name in ("mediapipe", "numpy", "opencv-python")},
    }
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    jobs = [(video, labels / f"{video.stem}.align", model, output, args.speaker, signature) for video in videos]
    lock = output / ".processing.lock"
    try:
        lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        parser.error(f"Processing lock exists: {lock}. Check whether an earlier process is running.")
    os.close(lock_fd)
    started = time.monotonic()
    try:
        results = []
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for index, result in enumerate(executor.map(process_utterance, jobs), 1):
                results.append(result)
                if index == 1 or index % 25 == 0 or index == len(jobs):
                    failures = sum("error" in item for item in results)
                    print(f"{index}/{len(jobs)} videos; {failures} failures; {time.monotonic()-started:.0f}s", flush=True)
        rows = [row for result in results if "rows" in result for row in result["rows"]]
        failures = [result for result in results if "error" in result]
        if rows:
            temporary_manifest = output / "manifest.tmp"
            with temporary_manifest.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            temporary_manifest.replace(output / "manifest.csv")
        atomic_json(output / "vocab.json", {word: index for index, word in enumerate(VOCABULARY)})
        summary = {
            "requested_utterances": len(videos), "processed_utterances": len(results) - len(failures),
            "word_clips": len(rows), "class_counts": dict(sorted(Counter(row["label"] for row in rows).items())),
            "shorter_than_three_frames": sum(row["num_frames"] < 3 for row in rows),
            "failures": failures, "elapsed_seconds": round(time.monotonic() - started, 2), "config": config,
        }
        atomic_json(output / "summary.json", summary)
        print(json.dumps({key: summary[key] for key in ("processed_utterances", "word_clips", "shorter_than_three_frames")}), flush=True)
        if failures:
            raise SystemExit(f"{len(failures)} videos failed. See {output / 'summary.json'}")
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
