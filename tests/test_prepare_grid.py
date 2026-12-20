import tempfile
import unittest
from pathlib import Path

from prepare_grid import frame_range, read_alignment


class GridTimingTests(unittest.TestCase):
    def test_blue_keeps_the_six_original_frames(self):
        self.assertEqual(list(frame_range(16250, 22500, 75)), list(range(17, 23)))

    def test_short_word_and_shared_boundary_do_not_duplicate_frames(self):
        blue = list(frame_range(16250, 22500, 75))
        at = list(frame_range(22500, 23500, 75))
        self.assertEqual(at, [23])
        self.assertFalse(set(blue) & set(at))

    def test_out_of_video_alignment_is_rejected(self):
        with self.assertRaises(ValueError):
            frame_range(74000, 76000, 75)

    def test_pauses_and_letter_names_are_not_word_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.align"
            path.write_text(
                "0 1000 sil\n1000 2000 blue\n2000 3000 sp\n"
                "3000 4000 e\n4000 5000 two\n",
                encoding="ascii",
            )
            words = read_alignment(path)
        self.assertEqual([word[2] for word in words], ["blue", "two"])


if __name__ == "__main__":
    unittest.main()
