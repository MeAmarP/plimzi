"""Optional CPU runners for trusted single-input, single-output models."""

from threading import Lock

import numpy as np


def _checked(data, shape):
    array = np.asarray(data)
    if array.dtype != np.float32 or array.shape != tuple(shape):
        raise ValueError(f"expected float32 shape {shape}")
    if not np.isfinite(array).all():
        raise ValueError("nonfinite tensor")
    return np.ascontiguousarray(array)


class Onnx:
    """ONNX Runtime with static float32 inputs and outputs."""

    def __init__(self, model: bytes):
        import onnxruntime as ort

        self._session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
        self._input, = self._session.get_inputs()
        self._output, = self._session.get_outputs()
        for tensor in (self._input, self._output):
            if tensor.type != "tensor(float)" or not all(
                isinstance(d, int) and d > 0 for d in tensor.shape
            ):
                raise ValueError("expected static float32 model")

    def run(self, data):
        feeds = {self._input.name: _checked(data, self._input.shape)}
        result, = self._session.run([self._output.name], feeds)
        return _checked(result, self._output.shape)


class Lite:
    """LiteRT interpreter for static float32 TFLite models."""

    def __init__(self, model: bytes):
        from ai_edge_litert.interpreter import Interpreter

        self._lock = Lock()
        self._interpreter = Interpreter(model_content=model, num_threads=1)
        self._input, = self._interpreter.get_input_details()
        self._output, = self._interpreter.get_output_details()
        for tensor in (self._input, self._output):
            if tensor["dtype"] != np.float32 or np.any(tensor["shape_signature"] <= 0):
                raise ValueError("expected static float32 model")
        self._interpreter.allocate_tensors()

    def run(self, data):
        values = _checked(data, self._input["shape"])
        with self._lock:
            self._interpreter.set_tensor(self._input["index"], values)
            self._interpreter.invoke()
            result = self._interpreter.get_tensor(self._output["index"])
        return _checked(result, self._output["shape"])
