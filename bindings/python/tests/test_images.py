import unittest

from plimzi import blur_gray, grayscale


class PackedImages(unittest.TestCase):
    def test_primaries_and_replicated_edges(self):
        rgb = bytes.fromhex("ff0000 00ff00 0000ff")
        gray = grayscale(rgb, 3, 1)
        self.assertEqual(gray, bytes([76, 150, 29]))
        self.assertEqual(blur_gray(gray, 3, 1), bytes([101, 85, 69]))

    def test_rejects_zero_short_and_trailing_bytes(self):
        for data, width in [(b"", 0), (bytes(2), 1), (bytes(4), 1)]:
            with self.assertRaises(ValueError):
                grayscale(data, width, 1)
