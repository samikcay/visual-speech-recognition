import pathlib
import tempfile
import unittest

import numpy as np

import demo
from lipreading.analysis import extract_mouth_aperture_sequence


class AnalysisAndDemoTests(unittest.TestCase):
    def test_mouth_aperture_extraction_returns_valid_masks_and_ratios(self) -> None:
        clip = np.full((8, 64, 96), 150, dtype=np.uint8)
        for t in range(8):
            radius = 2 + t
            clip[t, 32 - radius : 32 + radius, 36:60] = 40
        masks, areas = extract_mouth_aperture_sequence(clip)
        self.assertEqual(len(masks), 8)
        self.assertEqual(len(areas), 8)
        self.assertTrue(all(0.0 <= a <= 1.0 for a in areas))
        self.assertGreater(areas[-1], areas[0])

    def test_trim_active_speech_window_strips_leading_and_trailing_silence(self) -> None:
        base = np.full((64, 96), 140, dtype=np.uint8)
        frames = [base.copy() for _ in range(32)]
        # Inject active mouth movement strictly between frames 10 and 18
        for idx in range(10, 19):
            shift = ((idx - 10) % 4 + 1) * 18
            frames[idx][22:44, 28:68] = np.clip(140 - shift, 0, 255)
        seq = np.stack(frames, axis=0)

        start, end = demo.trim_active_speech_window(seq, min_frames=7, max_frames=15)
        self.assertGreaterEqual(start, 7)
        self.assertLessEqual(end, 21)
        self.assertTrue(7 <= (end - start) <= 15)

        # Short clips must remain untouched
        short = seq[:9]
        self.assertEqual(demo.trim_active_speech_window(short), (0, 9))

    def test_demo_flask_endpoints_and_all_five_story_steps(self) -> None:
        # Force CPU loading inside unit test for deterministic sandbox execution
        orig_resolve = demo.resolve_device
        demo.resolve_device = lambda _="auto": demo.torch.device("cpu")
        try:
            demo.load_resources()
        finally:
            demo.resolve_device = orig_resolve

        if not demo.MODELS or not demo.CLIPS_BY_WORD:
            self.skipTest("Trained demo checkpoints or s1 clips not present locally")

        client = demo.app.test_client()
        home = client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn(b"LipSense", home.data)

        expected = {
            "please_ip": True,
            "sp_attack": False,
            "sp_rescue": True,
            "lstm_set": True,
            "low_contrast": True,
        }
        for story in demo.STORY_STEPS:
            resp = client.post(
                "/api/analyze",
                json={
                    "word": story["word"],
                    "sample_idx": story["sample_idx"],
                    "degradation": story["degradation"],
                    "restoration": story["restoration"],
                    "fps": 6,
                },
            )
            self.assertEqual(resp.status_code, 200)
            payload = resp.get_json()
            best_model = payload["models"][0]
            self.assertEqual(
                best_model["correct"],
                expected[story["id"]],
                msg=f"Story {story['id']} expected correct={expected[story['id']]}, got {best_model}",
            )

    def test_live_lip_reader_engine_detects_speech_burst_and_predicts(self) -> None:
        orig_resolve = demo.resolve_device
        demo.resolve_device = lambda _="auto": demo.torch.device("cpu")
        try:
            demo.load_resources()
        finally:
            demo.resolve_device = orig_resolve

        if not demo.MODELS:
            self.skipTest("Trained demo checkpoints not present locally")

        with tempfile.TemporaryDirectory() as tmp:
            cal_file = pathlib.Path(tmp) / "cal.json"
            engine = demo.LiveLipReaderEngine(calibration_path=cal_file)
            frame = np.full((360, 480, 3), 135, dtype=np.uint8)
            base_lips = np.column_stack(
                [
                    np.linspace(200.0, 280.0, 40, dtype=np.float32),
                    np.full(40, 230.0, dtype=np.float32),
                ]
            )
            base_norm = np.column_stack(
                [
                    np.linspace(-0.28, 0.28, 40, dtype=np.float32),
                    np.full(40, 0.45, dtype=np.float32),
                ]
            )

            # 1. Calm resting frames -> stays in 'listening'
            for k in range(5):
                engine.process_bgr_frame(
                    frame,
                    override_landmarks=(base_lips, base_norm, 0.025, 0.56),
                    timestamp=k * 0.04,
                )
            self.assertEqual(engine.state, "listening")
            self.assertEqual(engine.prediction_seq, 0)

            # 2. Active lip movement burst (8 frames) -> transitions to 'speaking'
            for t in range(8):
                open_amt = 0.14 + 0.03 * (t % 3)
                moving_norm = base_norm.copy()
                moving_norm[20:, 1] += open_amt * (1.0 if t % 2 == 0 else 0.4)
                moving_px = base_lips.copy()
                moving_px[20:, 1] += 18.0
                engine.process_bgr_frame(
                    frame,
                    override_landmarks=(moving_px, moving_norm, open_amt, 0.50),
                    timestamp=(5 + t) * 0.04,
                )
            self.assertEqual(engine.state, "speaking")

            # 3. Return to calm lips (5 frames) -> automatically finalizes word & predicts
            for k in range(5):
                engine.process_bgr_frame(
                    frame,
                    override_landmarks=(base_lips, base_norm, 0.025, 0.56),
                    timestamp=(13 + k) * 0.04,
                )

            snap = engine.snapshot_status()
            self.assertEqual(snap["state"], "listening")
            self.assertEqual(snap["prediction_seq"], 1)
            self.assertIsNotNone(snap["last_prediction"])
            self.assertIn("word", snap["last_prediction"])

            # 4. Verify 2-shot personal speaker calibration improves unseen speaker s1 recognition
            if demo.CLIPS_BY_WORD:
                store = demo.SpeakerCalibrationStore(path=pathlib.Path(tmp) / "s1_cal.json")
                vocab = demo.MODELS[0]["vocab"]
                id2w = demo.MODELS[0]["id_to_label"]
                test_words = [w for w in demo.QUICK_CALIBRATION_WORDS if len(demo.CLIPS_BY_WORD.get(w, [])) >= 3]
                for w in test_words:
                    for rep in range(2):
                        arr = np.load(demo.CLIPS_BY_WORD[w][rep])["frames"]
                        _, emb = demo.extract_live_features_and_zero_shot(arr)
                        store.add_sample(w, emb)

                hits = 0
                for w in test_words:
                    held_out = np.load(demo.CLIPS_BY_WORD[w][2])["frames"]
                    z_probs, emb = demo.extract_live_features_and_zero_shot(held_out)
                    cal_probs, used = store.score_with_calibration(z_probs, emb, vocab)
                    self.assertTrue(used)
                    pred_w = id2w[int(np.argmax(cal_probs))]
                    hits += int(pred_w == w)
                self.assertGreaterEqual(hits / max(1, len(test_words)), 0.75)


if __name__ == "__main__":
    unittest.main()
