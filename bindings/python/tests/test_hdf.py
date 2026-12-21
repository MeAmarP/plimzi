from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from plimzi import grayscale


@unittest.skipUnless(find_spec("h5py"), "install the hdf extra")
class ImageStorage(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "frame.h5"

    def test_load_rgb_and_save_result_without_overwriting(self):
        from plimzi import hdf

        pixels = bytes.fromhex("ff0000 00ff00")
        hdf.save(self.path, pixels, 2, 1, rgb=True)
        with self.assertRaises(FileExistsError):
            hdf.save(self.path, b"x", 1, 1)
        with self.assertRaises(ValueError):
            hdf.load(self.path, max_bytes=5)
        data, w, h, channels = hdf.load(self.path, max_bytes=6)
        self.assertEqual((data, w, h, channels), (pixels, 2, 1, 3))
        other = self.path.with_name("gray.h5")
        hdf.save(other, grayscale(data, w, h), w, h)
        self.assertEqual(hdf.load(other, max_bytes=2), (bytes([76, 150]), 2, 1, 1))

    def test_rejects_bad_layouts_and_compressed_oversize_images(self):
        import h5py
        from plimzi import hdf

        with self.assertRaises(ValueError):
            hdf.save(self.path, b"", 1, 2)
        self.assertFalse(self.path.exists())
        for shape, dtype in [((2, 3, 4), "u1"), ((1,), "u1"), ((1, 1), "u2"),
                             ((0, 1), "u1"), ((1000, 1000), "u1")]:
            with h5py.File(self.path, "w") as file:
                file.create_dataset("image", shape=shape, dtype=dtype, compression="gzip")
            with self.assertRaises(ValueError):
                hdf.load(self.path, max_bytes=128)
