"""Build the 2x2 detector smoke test. Mean RGB intensity sets confidence."""
from pathlib import Path

import onnx
from onnx import helper as h

nodes = [
    h.make_node("ReduceMean", ["image"], ["mean"], axes=[1, 2, 3], keepdims=0),
    h.make_node("Reshape", ["mean", "shape"], ["score"]),
    h.make_node("Concat", ["box", "score"], ["predictions"], axis=1),
]
graph = h.make_graph(nodes, "brightness",
                     [h.make_tensor_value_info("image", 1, [1, 3, 2, 2])],
                     [h.make_tensor_value_info("predictions", 1, [1, 5, 1])],
                     [h.make_tensor("shape", 7, [3], [1, 1, 1]),
                      h.make_tensor("box", 1, [1, 4, 1], [1., 1., 2., 2.])])
model = h.make_model(graph, ir_version=9, opset_imports=[h.make_opsetid("", 13)])
onnx.checker.check_model(model)
onnx.save(model, Path(__file__).resolve().parents[1] / "tests/brightness.onnx")
