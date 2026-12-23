import unittest

import numpy as np

from lipreading.transforms import (
    PREPROCESS_METHODS,
    apply_degradation,
    apply_preprocessing,
    apply_restoration,
    augment_clip_consistent,
    build_tensor_channels,
    compute_frame_difference,
    compute_mse,
    compute_psnr,
    compute_ssim,
)


class ImageProcessingTransformTests(unittest.TestCase):
    def setUp(self) -> None:
        # Narrow mid-gray synthetic mouth sequence (values 95..145) mimicking raw s11 crops.
        yy, xx = np.meshgrid(
            np.linspace(0, 1, 64, dtype=np.float32),
            np.linspace(0, 1, 96, dtype=np.float32),
            indexing="ij",
        )
        frames = []
        for t in range(6):
            lip_band = np.exp(-((yy - (0.5 + 0.02 * t)) ** 2) / 0.01) * np.exp(-((xx - 0.5) ** 2) / 0.08)
            frame = 135.0 - 40.0 * lip_band
            frames.append(np.clip(np.rint(frame), 0, 255).astype(np.uint8))
        self.clip = np.stack(frames, axis=0)

    def test_all_preprocessing_presets_preserve_shape_and_dtype(self) -> None:
        for method in PREPROCESS_METHODS:
            out = apply_preprocessing(self.clip, method=method)
            self.assertEqual(out.shape, self.clip.shape)
            self.assertEqual(out.dtype, np.uint8)

    def test_contrast_stretch_and_clahe_expand_dynamic_range(self) -> None:
        raw_span = int(self.clip.max()) - int(self.clip.min())
        stretched = apply_preprocessing(self.clip, method="contrast_stretch")
        clahe_out = apply_preprocessing(self.clip, method="clahe")
        self.assertGreater(int(stretched.max()) - int(stretched.min()), raw_span)
        self.assertGreater(int(clahe_out.max()) - int(clahe_out.min()), raw_span)

    def test_frame_difference_zeroes_static_background_and_first_frame(self) -> None:
        norm = self.clip.astype(np.float32) / 255.0
        diff = compute_frame_difference(norm, signed=False)
        self.assertTrue(np.all(diff[0] == 0.0))
        # Static top-left corner has zero inter-frame motion.
        self.assertAlmostEqual(float(diff[:, 0, 0].max()), 0.0, places=5)
        self.assertGreater(float(diff[1:].max()), 0.0)

        two_channel = build_tensor_channels(self.clip, include_frame_diff=True)
        self.assertEqual(two_channel.shape, (6, 2, 64, 96))

    def test_median_filter_restores_salt_and_pepper_noise(self) -> None:
        rng = np.random.default_rng(123)
        noisy = apply_degradation(self.clip, method="salt_pepper", rng=rng, severity=1.5)
        restored = apply_restoration(noisy, method="median_3x3")

        noisy_psnr = compute_psnr(self.clip, noisy)
        restored_psnr = compute_psnr(self.clip, restored)
        noisy_ssim = compute_ssim(self.clip, noisy)
        restored_ssim = compute_ssim(self.clip, restored)

        self.assertLess(compute_mse(self.clip, restored), compute_mse(self.clip, noisy))
        self.assertGreater(restored_psnr, noisy_psnr + 6.0)
        self.assertGreater(restored_ssim, noisy_ssim)

    def test_clip_consistent_augmentation_keeps_static_frames_identical(self) -> None:
        static_clip = np.repeat(self.clip[:1], repeats=5, axis=0)
        augmented = augment_clip_consistent(static_clip, rng=np.random.default_rng(7), flip_prob=1.0, max_shift_px=3)
        for t in range(1, augmented.shape[0]):
            np.testing.assert_array_equal(augmented[0], augmented[t])


if __name__ == "__main__":
    unittest.main()
