"""Generate the offline channel-reordering fixture and verify both CPU references."""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h
from onnx.reference import ReferenceEvaluator

nodes = [
    h.make_node("Reshape", ["x", "shape"], ["planes"]),
    h.make_node("Unsqueeze", ["planes", "insert"], ["expanded"]),
    h.make_node("Transpose", ["expanded"], ["moved"], perm=[0, 3, 2, 1, 4]),
    h.make_node("Squeeze", ["moved", "remove"], ["pixels"]),
    h.make_node("Flatten", ["pixels"], ["y"]),
]
params = [
    onnx.numpy_helper.from_array(np.array([0, 2, -1], dtype=np.int64), "shape"),
    h.make_tensor("insert", 7, [2], [-1, 2]),
    h.make_tensor("remove", 7, [2], [2, -1]),
]
graph = h.make_graph(nodes, "layout", [h.make_tensor_value_info("x", 1, [1, 6])],
                     [h.make_tensor_value_info("y", 1, [1, 6])], params)
model = h.make_model(graph, ir_version=9, opset_imports=[h.make_opsetid("", 13)])
onnx.checker.check_model(model)
inputs = {"x": np.arange(6, dtype=np.float32).reshape(1, 6)}
runtime = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
for engine in (ReferenceEvaluator(model), runtime):
    np.testing.assert_array_equal(engine.run(None, inputs)[0], [[0, 3, 1, 4, 2, 5]])
path = Path(__file__).resolve().parents[1] / "crates/plimzi-dnn/tests/data/layout.onnx"
onnx.save(model, path)
