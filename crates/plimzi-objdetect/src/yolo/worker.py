"""Private, persistent CPU inference worker. Use trusted local models only."""
import os
import struct
import sys

# Keep runtime messages and model prints off the binary protocol.
output = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

import numpy as np

backend, model, profile, width, height, classes = sys.argv[1:]
w, h, nc = int(width), int(height), int(classes)
shape = (1, h, w, 3) if profile == "maps" else (1, 3, h, w)
if backend == "onnx":
    import onnxruntime as ort

    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    (source,) = session.get_inputs()
    if source.type != "tensor(float)" or len(source.shape) != 4 or any(
        isinstance(a, int) and a != b for a, b in zip(source.shape, shape)
    ):
        raise ValueError(f"expected float32 {shape}, got {source.type} {source.shape}")

    def run(x):
        return session.run(None, {source.name: x})

elif backend in ("torchscript", "torch"):
    import torch

    if backend == "torch":
        module = torch.export.load(model).module().cpu()
    else:
        if not hasattr(torch.jit, "load"):
            raise RuntimeError("TorchScript requires a PyTorch build with torch.jit.load")
        module = torch.jit.load(model, map_location="cpu").eval()

    @torch.inference_mode()
    def run(x):
        result = module(torch.from_numpy(x))
        if isinstance(result, (tuple, list)):
            if profile not in ("maps", "segment"):
                result = result[:1]  # Some exports also return raw feature maps.
        else:
            result = [result]
        return [t.cpu().numpy() for t in result]

elif backend == "darknet":
    import cv2 as cv

    net = cv.dnn.readNetFromDarknet(os.path.splitext(model)[0] + ".cfg", model)
    net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)

    def run(x):
        net.setInput(x)
        rows = np.vstack(net.forward(net.getUnconnectedOutLayersNames()))
        if rows.ndim != 2 or rows.shape[1] != nc + 5:
            raise ValueError("expected Darknet Region or YOLO outputs")
        rows[:, :4] *= (w, h, w, h)
        rows[:, 4] = 1  # OpenCV has already multiplied class scores by objectness.
        return [rows[None]]

else:
    raise ValueError("unknown runtime")


def infer(frame):
    x = np.frombuffer(frame, dtype="<f4").reshape(1, 3, h, w)
    if profile == "maps":
        x = x.transpose(0, 2, 3, 1)
    outputs = run(x.astype(np.float32, order="C", copy=True))
    shapes = [t.shape for t in outputs]
    if profile == "maps":
        valid = shapes == [(1, h // s, w // s, 255) for s in (8, 16, 32)]
    elif profile == "segment":
        valid = (len(outputs) == 2 and outputs[0].ndim == 3
                 and shapes[0][:2] == (1, nc + 36)
                 and shapes[1] == (1, 32, h // 4, w // 4))
    elif profile == "channels":
        valid = (len(outputs) == 1 and outputs[0].ndim == 3
                 and shapes[0][:2] == (1, nc + 4))
    elif profile == "voc":
        valid = shapes == [(1, 1470)]
    else:
        valid = (len(outputs) == 1 and outputs[0].ndim == 3
                 and shapes[0][0] == 1 and shapes[0][2] == nc + 5)
    if not valid or any(t.dtype != np.float32 for t in outputs):
        raise ValueError(f"unexpected {profile} outputs {shapes}, expected float32")
    count = sum(t.size for t in outputs)
    if count > 16_777_216:
        raise ValueError("output exceeds 16M elements")
    output.write(struct.pack("<I", count))
    for tensor in outputs:
        output.write(tensor.astype("<f4", copy=False).tobytes())
    output.flush()


output.write(b"YOLO")
output.flush()
while frame := sys.stdin.buffer.read(12 * w * h):
    infer(frame)
