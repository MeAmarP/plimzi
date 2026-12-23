from importlib.util import find_spec
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent


class Inference(unittest.TestCase):
    @unittest.skipUnless(find_spec("onnxruntime"), "install onnx extra")
    def test_onnx_edge_model(self):
        import numpy as np
        from plimzi.inference import Onnx

        path = HERE.parents[2] / "crates/plimzi-dnn/tests/data/edges.onnx"
        session = Onnx(path.read_bytes())
        x = np.array([0, 1, 0, 2, 1, 1, 1, 0], np.float32).reshape(1, 1, 2, 4)
        np.testing.assert_allclose(session.run(x), [[0.43782347, 0.5621765]], atol=1e-6)
        with self.assertRaises(ValueError):
            session.run(x.reshape(2, 4))

    @unittest.skipUnless(find_spec("ai_edge_litert"), "install lite extra")
    def test_lite_relu_and_reuse(self):
        import numpy as np
        from plimzi.inference import Lite

        session = Lite((HERE / "relu.tflite").read_bytes())
        x = np.array([[-2.0, 3.0]], np.float32)
        first = session.run(x)
        np.testing.assert_array_equal(session.run(-x), [[2.0, 0.0]])
        np.testing.assert_array_equal(first, [[0.0, 3.0]])
        with self.assertRaises(ValueError):
            session.run(x.astype(np.float64))
        with self.assertRaises(ValueError):
            session.run(x * np.nan)

    @unittest.skipUnless(find_spec("onnxruntime"), "install onnx extra")
    def test_exhaustive_binary_confidence_reference(self):
        import numpy as np
        from plimzi.inference import Onnx

        path = HERE.parents[2] / "crates/plimzi-dnn/tests/data/edges.onnx"
        session = Onnx(path.read_bytes())
        inputs = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(np.float32)
        for scale, maxima, confident in (
            (1, [0.5621765, 0.7772999], 0),
            (8, [0.97702265, 0.99973875], 8),
        ):
            outputs = np.vstack([
                session.run(row.reshape(1, 1, 2, 4)) for row in inputs * scale
            ])
            np.testing.assert_allclose(outputs.max(axis=0), maxima, atol=1e-6, rtol=0)
            np.testing.assert_array_equal(outputs.argmax(axis=0), [72, 23])
            self.assertEqual(np.count_nonzero(outputs.max(axis=1) >= 0.99), confident)

    @unittest.skipUnless(find_spec("onnxruntime"), "install onnx extra")
    def test_motion_segmentation_reference(self):
        import numpy as np
        from plimzi.inference import Onnx

        path = HERE.parents[2] / "crates/plimzi-dnn/tests/data/motion.onnx"
        session = Onnx(path.read_bytes())
        x = (np.arange(30720) % 17).astype(np.float32).reshape(1, 2, 96, 160) / 16
        foreground = session.run(x)[0, 1].flatten()
        self.assertEqual((foreground > 0.5).sum(), 7318)
        np.testing.assert_allclose(
            foreground[[0, 1, 158, 159, 160, 1890, -1]],
            [0.9933072, 0.9840936, 0.880797, 0.6791787, 0.46879065, 0.11920292, 0.20181322],
            atol=1e-6, rtol=0,
        )
