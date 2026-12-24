# Visual Speech Recognition from Lip Movements

Term project for **CENG471 – Introduction to Image Processing**.

## Project scope

Develop a word-level visual speech recognition system combining classical digital image processing stages with a shared-backbone **CNN Baseline** and **CNN–LSTM** comparison on the **GRID Audio-Visual Speech Corpus** (**26 non-letter English words**).

- **Input:** A short, silent video clip containing one target spoken word.
- **Image processing stages:**
  - MediaPipe Face Landmarker lip-region localization and jitter-free utterance ROI cropping (`prepare_grid.py`).
  - Grayscale conversion, area-interpolated `64×96` spatial resampling, and train-only channel normalization.
  - Classical intensity & spatial operators (`lipreading/transforms.py`): piecewise-linear **Contrast Stretching**, **Global Histogram Equalization**, **CLAHE**, **Gamma Correction**, **Unsharp Masking**, and two-frame temporal subtraction (`|I_t - I_{t-1}|`).
  - Degradation & spatial restoration benchmark (`Gaussian` vs. `Median` filtering and `CLAHE` under synthetic noise, blur, and low-contrast/dark illumination) quantified with **MSE, PSNR, and SSIM**.
- **Models (`lipreading/models.py`):**
  - `cnn_baseline`: Shared 2D `FrameEncoderCNN` over valid (unpadded) frames + masked temporal average pooling.
  - `cnn_lstm`: Shared 2D `FrameEncoderCNN` + `pack_padded_sequence` LSTM over native variable-length word clips.
- **Output:** Top-k predicted words from the 26-word vocabulary, confusion matrix, per-class precision/recall/F1, and robustness tables.

---

## Repository structure

```text
term_project/
├── prepare_grid.py                              # Raw GRID (.mpg + .align) -> 64x96 mouth .npz & .mp4
├── main.py                                      # Unified CLI: splits, train, evaluate, robustness, predict, figures
├── demo.py                                      # Interactive Flask live presentation & webcam/video demo (port 8501)
├── RUN_DEMO.bat                                 # One-click Windows launcher for the live classroom demo
├── requirements.txt                             # Reproducible Python dependencies
├── figures/                                     # Generated CENG471 image processing & model benchmark figures
├── lipreading/
│   ├── __init__.py
│   ├── transforms.py                            # Classical IP presets, frame diff, noise/restoration, MSE/PSNR/SSIM
│   ├── analysis.py                              # Publication-grade IP & robustness figure generator (Figures 1-7)
│   ├── dataset.py                               # Leakage-free speaker/utterance splits & variable-length Dataset
│   ├── models.py                                # Padding-invariant FrameEncoderCNN, CNNBaseline, CNNLSTM
│   ├── metrics.py                               # Accuracy, Top-3, Macro/Weighted F1, Confusion Matrix plots
│   └── engine.py                                # Training loop, checkpointing, robustness suite, single-clip inference
├── docs/
│   ├── evren-egitim-plani.md                    # Remote GPU / EVREN research notes
│   └── goruntu-isleme-analiz-modulu-plani.md    # NEXT STEP: Image Processing Analysis & Live Demo specification
└── tests/
    ├── test_prepare_grid.py                     # Alignment timing & label filtering unit tests
    ├── test_transforms.py                       # Classical IP transforms & Median restoration PSNR/SSIM tests
    └── test_dataset_and_models.py               # Zero-leakage splits, padding invariance & end-to-end smoke tests
```

---

## Quickstart

### 1. Preprocess raw GRID speaker videos

Download the [MediaPipe Face Landmarker model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) to `data/models/face_landmarker.task`, place matching `.mpg` and `.align` files under `data/raw/video/<speaker>/` and `data/raw/alignments/<speaker>/`, and run:

```powershell
python prepare_grid.py --speaker s11 --workers 4
```

### 2. Build leakage-free dataset splits (`train` / `val` / `test`)

- When **1–2 speakers** are present (e.g., local development on `s11` without extra downloads), `--strategy auto` builds a stratified **utterance-grouped** `80/10/10` split so words from the same video never leak across splits.
- When **3+ speakers** are present, `--strategy auto` switches automatically to a **speaker-independent** split.

```powershell
python main.py splits --processed-root data/processed --strategy auto
```

### 3. Train CNN Baseline and CNN–LSTM

```powershell
# Order-agnostic 2D CNN baseline (masked temporal mean pooling)
python main.py train --arch cnn_baseline --preprocess raw --epochs 25

# Temporal CNN-LSTM with CLAHE enhancement and 2-channel frame-difference input
python main.py train --arch cnn_lstm --preprocess clahe --frame-diff --epochs 25
```

Each run writes `best.pt` (selected by validation Macro F1), `last.pt`, `config.json`, `metrics.csv`, `per_class_metrics.csv`, `test_report.json`, `training_curves.png`, and `confusion_matrix.png` under `runs/`.

### 4. Evaluate, run degradation/filtering robustness suite, or predict a single clip

```powershell
# Clean or degraded/restored evaluation
python main.py evaluate --checkpoint runs/cnn_lstm_clahe_diff/best.pt --split test

# Full MSE / PSNR / SSIM + Accuracy / Macro-F1 robustness benchmark across spatial filters
python main.py robustness --checkpoint runs/cnn_lstm_clahe_diff/best.pt --split test

# Single-clip top-5 word prediction (.npz, cropped .mp4, or full-face video)
python main.py predict --checkpoint runs/cnn_lstm_clahe_diff/best.pt --input data/processed/s11/arrays/blue/s11_bbae2n_01_blue.npz
```

### 5. Run unit tests

```powershell
python -m unittest discover -s tests -v
```

---

## Next planned milestone

- **Image Processing Analysis & Visualization Module (`lipreading/analysis.py` & `demo.py`):** Detailed design and course-syllabus mapping are recorded in [`docs/goruntu-isleme-analiz-modulu-plani.md`](docs/goruntu-isleme-analiz-modulu-plani.md) (Histogram/CDF & CLAHE comparison figures, frame-difference and Sobel lip edge sequences, 2D affine lip registration vs. fixed ROI analysis, morphological mouth-aperture waveform $A(t)$, and interactive live classroom demonstration).

---

## Version control

Source code, tests, reproducible configuration, and documentation belong in Git. Downloaded datasets, videos, generated arrays, model checkpoints (`runs/`, `*.pt`), virtual environments, and secrets are excluded by `.gitignore`.

## References

- [GRID Audio-Visual Speech Corpus](https://zenodo.org/records/3625687)
- [Combining Residual Networks with LSTMs for Lipreading](https://arxiv.org/abs/1703.04105)
- [LipNet: End-to-End Sentence-level Lipreading](https://arxiv.org/abs/1611.01599)
