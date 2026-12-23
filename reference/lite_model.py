"""Generate a two-value float32 ReLU fixture using tflite 2.18 and flatbuffers."""
from pathlib import Path

import flatbuffers
import numpy as np
import tflite as t

b = flatbuffers.Builder(512)


def vector(start, values):
    start(b, len(values))
    for value in reversed(values):
        b.PrependUOffsetTRelative(value)
    return b.EndVector()


def tensor(name):
    label = b.CreateString(name)
    shape = b.CreateNumpyVector(np.array([1, 2], dtype=np.int32))
    t.TensorStart(b)
    t.TensorAddName(b, label)
    t.TensorAddShape(b, shape)
    t.TensorAddType(b, t.TensorType.FLOAT32)
    return t.TensorEnd(b)


t.BufferStart(b)
buffers = vector(t.ModelStartBuffersVector, [t.BufferEnd(b)])
t.OperatorCodeStart(b)
t.OperatorCodeAddBuiltinCode(b, t.BuiltinOperator.RELU)
t.OperatorCodeAddDeprecatedBuiltinCode(b, t.BuiltinOperator.RELU)
codes = vector(t.ModelStartOperatorCodesVector, [t.OperatorCodeEnd(b)])
tensors = vector(t.SubGraphStartTensorsVector, [tensor("input"), tensor("output")])
inputs = b.CreateNumpyVector(np.array([0], dtype=np.int32))
outputs = b.CreateNumpyVector(np.array([1], dtype=np.int32))
t.OperatorStart(b)
t.OperatorAddInputs(b, inputs)
t.OperatorAddOutputs(b, outputs)
ops = vector(t.SubGraphStartOperatorsVector, [t.OperatorEnd(b)])
t.SubGraphStart(b)
t.SubGraphAddTensors(b, tensors)
t.SubGraphAddInputs(b, inputs)
t.SubGraphAddOutputs(b, outputs)
t.SubGraphAddOperators(b, ops)
graphs = vector(t.ModelStartSubgraphsVector, [t.SubGraphEnd(b)])
t.ModelStart(b)
t.ModelAddVersion(b, 3)
t.ModelAddOperatorCodes(b, codes)
t.ModelAddSubgraphs(b, graphs)
t.ModelAddBuffers(b, buffers)
b.Finish(t.ModelEnd(b), file_identifier=b"TFL3")
path = Path(__file__).resolve().parents[1] / "bindings/python/tests/relu.tflite"
path.write_bytes(b.Output())
