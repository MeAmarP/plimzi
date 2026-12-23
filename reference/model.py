"""Rebuild the synthetic edge detector and check the two reference engines."""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h
from onnx.reference import ReferenceEvaluator

fixture = Path(__file__).resolve().parents[1] / "crates/plimzi-dnn/tests/data/edges.onnx"
weights = h.make_tensor("w", 1, [2, 1, 1, 2], [-1., 1., 1., -1.])
bias = h.make_tensor("b", 1, [2], [0., 0.25])
nodes = [
    h.make_node("Conv", ["x", "w", "b"], ["edges"], pads=[0, 0, 0, 1]),
    h.make_node("Relu", ["edges"], ["positive"]),
    h.make_node("MaxPool", ["positive"], ["peaks"], kernel_shape=[2, 2], strides=[2, 2]),
    h.make_node("GlobalAveragePool", ["peaks"], ["means"]),
    h.make_node("Flatten", ["means"], ["row"], axis=1),
    h.make_node("Softmax", ["row"], ["scores"]),
]
graph = h.make_graph(nodes, "edges", [h.make_tensor_value_info("x", 1, [1, 1, 2, 4])],
                     [h.make_tensor_value_info("scores", 1, [1, 2])], [weights, bias])
model = h.make_model(graph, ir_version=9, opset_imports=[h.make_opsetid("", 13)])
onnx.checker.check_model(model, full_check=True)
feeds = {"x": np.array([0, 1, 0, 2, 1, 1, 1, 0], dtype=np.float32).reshape(1, 1, 2, 4)}
expected = ReferenceEvaluator(model).run(None, feeds)[0]
runtime = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
np.testing.assert_allclose(runtime.run(None, feeds)[0], expected, atol=1e-6, rtol=0)
print(expected)
fixture.write_bytes(model.SerializeToString())
