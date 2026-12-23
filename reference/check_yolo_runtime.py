"""Exercise TorchScript and ONNX CPU workers with local, generated models."""
import csv
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import torch


class Rows(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("box", torch.tensor([[[16., 16., 16., 8., 1., 0.]]]))

    def forward(self, x):
        # A black image has no detections. A white image has one.
        return torch.cat((self.box, x.mean().reshape(1, 1, 1)), dim=2)


def voc_model(path):
    vector = np.zeros((1, 1470), dtype=np.float32)
    vector[0, 24 * 20 + 3] = 0.75
    vector[0, 980 + 49] = 0.8
    vector[0, 1078 + 49 * 4:1078 + 50 * 4] = 0.5
    graph = helper.make_graph(
        [helper.make_node("Constant", [], ["grid"], value=numpy_helper.from_array(vector))],
        "voc",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 32, 32])],
        [helper.make_tensor_value_info("grid", TensorProto.FLOAT, [1, 1470])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, path)


def main():
    # Use standard-library PNG encoding to avoid an additional image dependency.
    import struct
    import zlib

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        images = []
        for value in (0, 255):
            path = root / f"{value}.png"
            pixels = (b"\0" + bytes([value]) * 32) * 32
            path.write_bytes(b"\x89PNG\r\n\x1a\n" +
                             chunk(b"IHDR", struct.pack(">IIBBBBB", 32, 32, 8, 0, 0, 0, 0)) +
                             chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))
            images.append(path)
        scripted = root / "rows.torchscript"
        sample = torch.zeros(1, 3, 32, 32)
        exported = root / "rows.pt2"
        torch.export.save(torch.export.export(Rows().eval(), (sample,)), exported)
        if hasattr(torch.jit, "trace") and hasattr(torch.jit, "load"):
            torch.jit.trace(Rows(), sample).save(str(scripted))
        grid = root / "grid.onnx"
        voc_model(grid)

        def run(backend, profile, model, success=True):
            result = subprocess.run([
                "cargo", "run", "--release", "--quiet", "--locked", "--features",
                "formats,objdetect", "--example", "detect_yolo", "--", "--runtime",
                backend, profile, "32", model, *images
            ], text=True, capture_output=True, env=dict(os.environ, PLIMZI_PYTHON=sys.executable),
                timeout=180, check=False)
            if (result.returncode == 0) != success:
                raise ValueError(result.stderr)
            if not success and "unexpected rows outputs" not in result.stderr:
                raise ValueError(result.stderr)
            return list(csv.DictReader(io.StringIO(result.stdout)))

        def predictions(rows):
            return [[float(row[k]) for k in ("image", "class", "score", "left", "top", "right", "bottom")]
                    for row in rows]

        if scripted.exists():
            np.testing.assert_allclose(predictions(run("torchscript", "2", scripted)),
                                       [[1, 2, 1., 8, 12, 24, 20]])
            print("Passed TorchScript rows")
        else:
            print("Skipped TorchScript. This PyTorch build lacks trace or load.")
        np.testing.assert_allclose(predictions(run("torch", "2", exported)),
                                   [[1, 2, 1., 8, 12, 24, 20]])
        np.testing.assert_allclose(predictions(run("onnx", "voc", grid)),
                                   [[i, 4, 0.6, 12, 12, 20, 20] for i in (0, 1)])
        run("onnx", "coco", grid, success=False)
        print("Passed torch.export rows, ONNX VOC and incompatible output rejection")


if __name__ == "__main__":
    main()
