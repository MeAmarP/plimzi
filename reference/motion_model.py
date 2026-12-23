"""Build a small two-frame change detector and verify both ONNX CPU engines."""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h
from onnx.reference import ReferenceEvaluator

# Smooth the two frames independently, then split their signed difference
# into positive and negative parts. Sum both for absolute contrast.
shape = [1, 2, 96, 160]
kernel = np.outer([1, 2, 1], [1, 2, 1]).flatten() / 16
weights = [
    h.make_tensor("blur", 1, [2, 1, 3, 3], np.tile(kernel, 2)),
    h.make_tensor("delta", 1, [2, 2, 1, 1], [1, -1, -1, 1]),
    h.make_tensor("scale", 1, [2, 2, 1, 1], [0, 0, 32, 32]),
    h.make_tensor("bias", 1, [2], [0, -3]),
]
nodes = [
    h.make_node("Conv", ["frames", "blur"], ["smooth"], group=2, pads=[1]*4),
    h.make_node("Conv", ["smooth", "delta"], ["diff"]),
    h.make_node("Relu", ["diff"], ["parts"]),
    h.make_node("Conv", ["parts", "scale", "bias"], ["logits"]),
    h.make_node("Softmax", ["logits"], ["classes"], axis=1),
]
graph = h.make_graph(nodes, "motion", [h.make_tensor_value_info("frames", 1, shape)],
                     [h.make_tensor_value_info("classes", 1, shape)], weights)
model = h.make_model(graph, ir_version=9, opset_imports=[h.make_opsetid("", 13)])
onnx.checker.check_model(model, full_check=True)
x = (np.arange(np.prod(shape)).reshape(shape) % 17).astype(np.float32) / 16
feeds = {"frames": x}
expected = ReferenceEvaluator(model).run(None, feeds)[0]
runtime = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
np.testing.assert_allclose(runtime.run(None, feeds)[0], expected, atol=1e-6, rtol=0)
print("Foreground pixels", (expected[0, 1] > 0.5).sum())
print("Foreground scores", expected[0, 1].flatten()[[0, 1, 158, 159, 160, 1890, -1]])
fixture = Path(__file__).resolve().parents[1] / "crates/plimzi-dnn/tests/data/motion.onnx"
fixture.write_bytes(model.SerializeToString())
