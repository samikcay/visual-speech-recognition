# Visual Speech Recognition from Lip Movements

Term project for Introduction to Image Processing.

## Project scope

Develop a word-level visual speech recognition system using a CNN-LSTM network. The target vocabulary is approximately **30 English words**. The final vocabulary and dataset subset will be defined during data preparation.

- **Input:** A short, silent video clip containing one target word.
- **Image processing:** Mouth-region detection and cropping, grayscale conversion, resizing, and intensity normalization.
- **Models:** A CNN baseline with averaged frame features, followed by a CNN-LSTM model for temporal sequence classification.
- **Output:** The predicted word from the selected vocabulary.
- **Evaluation:** Accuracy, macro F1-score, and a confusion matrix, using separate speakers for training, validation, and testing.

## Initial milestone

Prepare a small labeled dataset sample, extract word-level clips using the supplied time alignments, and visually verify the processed mouth-region frame sequences.

The mouth preprocessing script is `prepare_grid.py`. It reads matching `.mpg` and
`.align` files from `data/raw/video/s11/` and `data/raw/alignments/s11/`.
It uses MediaPipe Face Landmarker, OpenCV, and NumPy. Download the
[Face Landmarker model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)
to `data/models/face_landmarker.task` before running it.

```powershell
python prepare_grid.py --speaker s11 --workers 4
```

Results are written to `data/processed/s11/`:

- `clips/<word>/` contains silent MP4 mouth clips at 25 fps.
- `arrays/<word>/` contains lossless NPZ files with `frames` arrays shaped
  `(T, 64, 96)`, stored as grayscale `uint8`. Divide by 255.0 when loading for training.
- `manifest.csv` maps each clip to its word, speaker, original frame interval,
  and length. Original frame counts are preserved, including one-frame words.
- `vocab.json` fixes the 26 non-letter GRID word labels. Silence, short pauses,
  and spoken letter names are excluded.
- `summary.json` records class counts, failures, parameters, dependency versions,
  and source/model hashes. Completed utterances can be reused on a repeated run.

The crop encloses lip landmarks detected in every source frame and stays fixed
within each utterance. Videos with failed detection are reported in the summary.
The single-speaker output has `split=unassigned`. Assign separate speakers to
training, validation, and test sets when preparing the final dataset.

```powershell
python -m unittest discover -s tests -v
```

## Version control

Source code, notebooks, reproducible configuration, and vocabulary definitions belong in Git. Downloaded datasets, videos, generated frames, model checkpoints, experiment outputs, virtual environments, and secrets are excluded by `.gitignore`.

Use `data/` or `datasets/` for local datasets. Small documentation images can be tracked outside those directories. Environment-variable templates can be tracked as `.env.example`; actual `.env` files remain local.

## References

- [GRID Audio-Visual Speech Corpus](https://zenodo.org/records/3625687)
- [Combining Residual Networks with LSTMs for Lipreading](https://arxiv.org/abs/1703.04105)
- [LipNet: End-to-End Sentence-level Lipreading](https://arxiv.org/abs/1611.01599)
