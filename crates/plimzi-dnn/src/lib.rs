//! Bounded CPU inference for small, static float32 networks.
#![forbid(unsafe_code)]
mod wire;

use plimzi_core::{ImageError, ImageView, numeric::Tensor};
use prost::Message;
use std::collections::{HashMap, HashSet};

/// Reorders packed or strided samples into `[1,C,H,W]`, preserving channel order.
/// Each channel is normalized as (sample - mean) * scale.
pub fn blob(input: ImageView<'_>, mean: &[f32], scale: f32) -> Result<Tensor<f32>, ImageError> {
    let (w, h, c) = (input.width(), input.height(), input.format().channels());
    if c != mean.len() || !scale.is_finite() || !mean.iter().all(|m| m.is_finite()) {
        return Err(ImageError::InvalidParameter);
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(w * h * c)
        .map_err(|_| ImageError::AllocationFailed)?;
    for (channel, &offset) in mean.iter().enumerate() {
        for y in 0..h {
            for pixel in input.row(y).unwrap().chunks_exact(c) {
                values.push((f32::from(pixel[channel]) - offset) * scale);
            }
        }
    }
    Tensor::new(vec![1, c, h, w], values)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelError {
    LimitExceeded,
    InvalidModel,
    Unsupported,
    InvalidInput,
    NonFinite,
}
impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::LimitExceeded => "ONNX resource limit exceeded",
            Self::InvalidModel => "malformed ONNX graph",
            Self::Unsupported => "unsupported ONNX model or operator",
            Self::InvalidInput => "invalid model input or parameters",
            Self::NonFinite => "nonfinite model, input or result",
        })
    }
}
impl std::error::Error for ModelError {}
use ModelError::*;

enum Layer {
    Matrix(Vec<f32>, usize),
    Bias(Vec<f32>),
    Relu,
    Sigmoid,
    Softmax,
}

pub struct Network {
    width: usize,
    layers: Vec<Layer>,
}

fn width(value: &wire::Value) -> Result<usize, ModelError> {
    let tensor = value
        .kind
        .as_ref()
        .and_then(|v| v.tensor.as_ref())
        .ok_or(Unsupported)?;
    let shape = tensor.shape.as_ref().ok_or(Unsupported)?;
    let [batch, channels] = shape.dims.as_slice() else {
        return Err(Unsupported);
    };
    if tensor.dtype != 1
        || batch.size != 1
        || channels.size < 1
        || !batch.symbol.is_empty()
        || !channels.symbol.is_empty()
    {
        return Err(Unsupported);
    }
    if channels.size > 65536 {
        return Err(LimitExceeded);
    }
    Ok(channels.size as usize)
}

impl Network {
    /// Loads a single-chain ONNX IR 7–9 graph using default-domain opset 13.
    /// Static `[1,N]` float32 input/output, MatMul with constant RHS, vector Add,
    /// Relu, Sigmoid and default-axis Softmax. No attributes or external files.
    /// Caps encoded bytes at 1 MiB, layers at 128 and vector width at 65536.
    pub fn from_onnx(bytes: &[u8]) -> Result<Self, ModelError> {
        if bytes.len() > 1 << 20 {
            return Err(LimitExceeded);
        }
        let model = wire::Model::decode(bytes).map_err(|_| InvalidModel)?;
        let [set] = model.opsets.as_slice() else {
            return Err(Unsupported);
        };
        if !(7..=9).contains(&model.ir) || !set.domain.is_empty() || set.version != 13 {
            return Err(Unsupported);
        }
        let graph = model.graph.ok_or(InvalidModel)?;
        if graph.nodes.len() > 128 || graph.weights.len() > 128 {
            return Err(LimitExceeded);
        }
        if graph.nodes.is_empty() || !graph.sparse.is_empty() {
            return Err(Unsupported);
        }
        let ([input], [output]) = (graph.inputs.as_slice(), graph.outputs.as_slice()) else {
            return Err(Unsupported);
        };
        let initial = width(input)?;
        let mut n = initial;
        let mut names = HashSet::new();
        if input.name.is_empty() {
            return Err(InvalidModel);
        }
        names.insert(input.name.clone());
        let mut current = input.name.clone();
        let mut constants = HashMap::new();
        for w in graph.weights {
            if w.dtype != 1 || w.location != 0 || w.segment.is_some() || !w.external.is_empty() {
                return Err(Unsupported);
            }
            if w.name.is_empty() || !names.insert(w.name.clone()) {
                return Err(InvalidModel);
            }
            let data = if w.raw.is_empty() {
                w.values
            } else {
                if w.raw.len() % 4 != 0 || !w.values.is_empty() {
                    return Err(InvalidModel);
                }
                w.raw
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect()
            };
            if !data.iter().all(|x| x.is_finite()) {
                return Err(NonFinite);
            }
            constants.insert(w.name, (w.dims, data));
        }
        let mut layers = Vec::new();
        for node in graph.nodes {
            if !node.domain.is_empty() || !node.attributes.is_empty() {
                return Err(Unsupported);
            }
            let [next] = node.outputs.as_slice() else {
                return Err(Unsupported);
            };
            if node.inputs.first() != Some(&current)
                || next.is_empty()
                || !names.insert(next.clone())
            {
                return Err(InvalidModel);
            }
            current = next.clone();
            let layer = match (node.op.as_str(), node.inputs.as_slice()) {
                ("Relu", [_]) => Layer::Relu,
                ("Sigmoid", [_]) => Layer::Sigmoid,
                ("Softmax", [_]) => Layer::Softmax,
                ("MatMul", [_, key]) => {
                    let (dims, data) = constants.remove(key).ok_or(Unsupported)?;
                    let [rows, cols] = dims.as_slice() else {
                        return Err(Unsupported);
                    };
                    if *rows != n as i64
                        || !(1..=65536).contains(cols)
                        || rows * cols != data.len() as i64
                    {
                        return Err(InvalidModel);
                    }
                    n = *cols as usize;
                    Layer::Matrix(data, n)
                }
                ("Add", [_, key]) => {
                    let (dims, data) = constants.remove(key).ok_or(Unsupported)?;
                    if dims != [n as i64] || data.len() != n {
                        return Err(InvalidModel);
                    }
                    Layer::Bias(data)
                }
                _ => return Err(Unsupported),
            };
            layers.push(layer);
        }
        if current != output.name || n != width(output)? || !constants.is_empty() {
            return Err(InvalidModel);
        }
        Ok(Self {
            width: initial,
            layers,
        })
    }

    /// Evaluates one row on the CPU. Nonfinite inputs and results are errors.
    pub fn run(&self, input: &[f32]) -> Result<Vec<f32>, ModelError> {
        if input.len() != self.width {
            return Err(InvalidInput);
        }
        if !input.iter().all(|x| x.is_finite()) {
            return Err(NonFinite);
        }
        let mut x = input.to_vec();
        for layer in &self.layers {
            match layer {
                Layer::Matrix(w, n) => {
                    let mut y = vec![0.; *n];
                    for (&a, row) in x.iter().zip(w.chunks_exact(*n)) {
                        for (v, &b) in y.iter_mut().zip(row) {
                            *v += a * b;
                        }
                    }
                    x = y;
                }
                Layer::Bias(b) => {
                    for (v, c) in x.iter_mut().zip(b) {
                        *v += c;
                    }
                }
                Layer::Relu => {
                    for v in &mut x {
                        *v = v.max(0.);
                    }
                }
                Layer::Sigmoid => {
                    for v in &mut x {
                        *v = 1. / (1. + (-*v).exp());
                    }
                }
                Layer::Softmax => {
                    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    for v in &mut x {
                        *v = (*v - max).exp();
                    }
                    let sum = x.iter().sum::<f32>();
                    for v in &mut x {
                        *v /= sum;
                    }
                }
            }
            if !x.iter().all(|v| v.is_finite()) {
                return Err(NonFinite);
            }
        }
        Ok(x)
    }
}

#[cfg(test)]
mod tests;

mod vision;
pub use vision::{Detection, Window};

mod poses;
pub use poses::{ObjectView, PoseIndex};
