//! Bounded CPU inference for small, static float32 networks.
#![forbid(unsafe_code)]
mod segmentation;
pub use segmentation::Segmentation;
mod layout;
mod pointwise;
mod spatial;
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
    Merge(fn(f32, f32) -> f32),
    Concat,
    Transpose(Vec<(usize, usize)>),

    Spatial(spatial::Spatial),
    Matrix(Vec<f32>, usize),
    Pointwise(pointwise::Plan),
    Relu,
    Sigmoid,
    Softmax { classes: usize, stride: usize },
}

pub struct Network {
    width: usize,
    input: Vec<usize>,
    output: Vec<usize>,
    layers: Vec<(Vec<usize>, Layer)>,
    uses: Vec<usize>,
}

fn shape(value: &wire::Value) -> Result<Vec<usize>, ModelError> {
    let tensor = value
        .kind
        .as_ref()
        .and_then(|v| v.tensor.as_ref())
        .ok_or(Unsupported)?;
    let shape = tensor.shape.as_ref().ok_or(Unsupported)?;
    if tensor.dtype != 1
        || !matches!(shape.dims.len(), 2 | 4)
        || shape.dims[0].size != 1
        || shape
            .dims
            .iter()
            .any(|d| d.size <= 0 || !d.symbol.is_empty())
    {
        return Err(Unsupported);
    }
    let dims = shape
        .dims
        .iter()
        .map(|d| usize::try_from(d.size).map_err(|_| LimitExceeded))
        .collect::<Result<Vec<_>, _>>()?;
    spatial::elements(&dims)?;
    Ok(dims)
}

impl Network {
    pub fn input_shape(&self) -> &[usize] {
        &self.input
    }
    pub fn output_shape(&self) -> &[usize] {
        &self.output
    }

    /// Topologically ordered single-input, single-output ONNX IR 7–9, default domain opset 13, batch one.
    /// Supports static float32 rows and NCHW tensors. Bounds are 1 MiB
    /// encoded, 128 nodes, 65536 values per activation and 64 million
    /// kernel taps across convolution and pooling layers.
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
        let input_shape = shape(input)?;
        let initial = spatial::elements(&input_shape)?;
        let mut values = HashMap::from([(input.name.clone(), (0usize, input_shape.clone()))]);
        let mut budget = 64_000_000;
        let mut uses = vec![0; graph.nodes.len() + 1];
        let mut names = HashSet::new();
        if input.name.is_empty() {
            return Err(InvalidModel);
        }
        names.insert(input.name.clone());

        let mut constants = HashMap::new();
        let mut params = HashMap::new();
        for w in graph.weights {
            if w.location != 0 || w.segment.is_some() || !w.external.is_empty() {
                return Err(Unsupported);
            }
            if w.name.is_empty() || !names.insert(w.name.clone()) {
                return Err(InvalidModel);
            }
            if w.dtype == 7 {
                params.insert(w.name.clone(), layout::integers(w)?);
                continue;
            }
            if w.dtype != 1 || !w.integers.is_empty() {
                return Err(Unsupported);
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
            let spatial = matches!(
                node.op.as_str(),
                "Conv" | "MaxPool" | "AveragePool" | "GlobalAveragePool"
            );
            let pointwise = matches!(
                node.op.as_str(),
                "BatchNormalization"
                    | "Identity"
                    | "LeakyRelu"
                    | "Tanh"
                    | "Add"
                    | "Sub"
                    | "Div"
                    | "Mul"
            );
            let axis = match node.attributes.as_slice() {
                [] => None,
                _ if spatial || pointwise || node.op == "Transpose" => None,
                [a] if matches!(node.op.as_str(), "Softmax" | "Flatten" | "Concat")
                    && a.name == "axis"
                    && a.float.is_none()
                    && a.kind == 2
                    && a.ints.is_empty()
                    && a.reference.is_empty() =>
                {
                    Some(a.integer.ok_or(InvalidModel)?)
                }
                _ => return Err(Unsupported),
            };
            if !node.domain.is_empty() {
                return Err(Unsupported);
            }
            let [next] = node.outputs.as_slice() else {
                return Err(Unsupported);
            };
            if next.is_empty() || !names.insert(next.clone()) {
                return Err(InvalidModel);
            }
            let first = node.inputs.first().ok_or(InvalidModel)?;
            let (source, mut dims_now) = values.get(first).cloned().ok_or(InvalidModel)?;
            let n = spatial::elements(&dims_now)?;
            let mut sources = vec![source];
            let layer = if matches!(
                node.op.as_str(),
                "Reshape" | "Transpose" | "Squeeze" | "Unsqueeze"
            ) {
                layout::parse(&node, &mut dims_now, &mut params)?
            } else if node.op == "Concat" {
                let rank = dims_now.len() as i64;
                if !matches!(axis, Some(a) if a == 1 || a == 1 - rank) {
                    return Err(Unsupported);
                }
                for name in &node.inputs[1..] {
                    let (slot, dims) = values.get(name).ok_or(InvalidModel)?;
                    if dims[2..] != dims_now[2..] {
                        return Err(InvalidModel);
                    }
                    dims_now[1] += dims[1];
                    spatial::elements(&dims_now)?;
                    sources.push(*slot);
                }
                Layer::Concat
            } else if matches!(node.op.as_str(), "Add" | "Sub" | "Mul" | "Div")
                && node.inputs.len() == 2
                && values.contains_key(&node.inputs[1])
            {
                let (slot, dims) = &values[&node.inputs[1]];
                if !node.attributes.is_empty() || dims != &dims_now {
                    return Err(Unsupported);
                }
                sources.push(*slot);
                Layer::Merge(match node.op.as_str() {
                    "Add" => |a, b| a + b,
                    "Sub" => |a, b| a - b,
                    "Mul" => |a, b| a * b,
                    _ => |a, b| a / b,
                })
            } else if pointwise {
                Layer::Pointwise(pointwise::Plan::parse(&node, &dims_now, &mut constants)?)
            } else if spatial {
                let plan =
                    spatial::Spatial::parse(&node, &mut dims_now, &mut constants, &mut budget)?;
                spatial::elements(&dims_now)?;
                Layer::Spatial(plan)
            } else {
                match (node.op.as_str(), node.inputs.as_slice()) {
                    ("Relu", [_]) => Layer::Relu,
                    ("Sigmoid", [_]) => Layer::Sigmoid,
                    ("Flatten", [_]) if axis.unwrap_or(1) == 1 => {
                        dims_now = vec![1, n];
                        Layer::Pointwise(pointwise::Plan::Identity)
                    }
                    ("Softmax", [_]) => {
                        // Opset 13 normalizes one axis, defaulting to the last.
                        let rank = dims_now.len() as i64;
                        let axis = axis.unwrap_or(-1);
                        if !(-rank..rank).contains(&axis) {
                            return Err(InvalidModel);
                        }
                        let dim = axis.rem_euclid(rank) as usize;
                        Layer::Softmax {
                            classes: dims_now[dim],
                            stride: dims_now[dim + 1..].iter().product(),
                        }
                    }
                    ("MatMul", [_, key]) if dims_now.len() == 2 => {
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
                        let n = *cols as usize;
                        dims_now = vec![1, n];
                        Layer::Matrix(data, n)
                    }
                    _ => return Err(Unsupported),
                }
            };
            for &id in &sources {
                uses[id] += 1;
            }
            layers.push((sources, layer));
            values.insert(next.clone(), (layers.len(), dims_now));
        }
        let (last, dims_now) = values.remove(&output.name).ok_or(InvalidModel)?;
        if last != layers.len()
            || uses[..last].contains(&0)
            || dims_now != shape(output)?
            || !constants.is_empty()
            || !params.is_empty()
        {
            return Err(InvalidModel);
        }
        Ok(Self {
            uses,
            width: initial,
            input: input_shape,
            output: dims_now,
            layers,
        })
    }

    /// Evaluates one contiguous input in the declared layout on the CPU. Nonfinite inputs and results are errors.
    pub fn run(&self, input: &[f32]) -> Result<Vec<f32>, ModelError> {
        if input.len() != self.width {
            return Err(InvalidInput);
        }
        if !input.iter().all(|x| x.is_finite()) {
            return Err(NonFinite);
        }
        let mut slots = vec![input.to_vec()];
        let mut remaining = self.uses.clone();
        for (sources, layer) in &self.layers {
            // Move the final consumer's buffer. Earlier consumers need a private copy.
            let first = sources[0];
            remaining[first] -= 1;
            let mut x = if remaining[first] == 0 {
                std::mem::take(&mut slots[first])
            } else {
                slots[first].clone()
            };
            match layer {
                Layer::Merge(op) => {
                    for (a, &b) in x.iter_mut().zip(&slots[sources[1]]) {
                        *a = op(*a, b);
                    }
                }
                Layer::Transpose(axes) => x = layout::transpose(&x, axes),
                Layer::Concat => {
                    for &id in &sources[1..] {
                        x.extend_from_slice(&slots[id]);
                    }
                }
                Layer::Spatial(plan) => x = plan.apply(&x),
                Layer::Matrix(w, n) => {
                    let mut y = vec![0.; *n];
                    for (&a, row) in x.iter().zip(w.chunks_exact(*n)) {
                        for (v, &b) in y.iter_mut().zip(row) {
                            *v += a * b;
                        }
                    }
                    x = y;
                }
                Layer::Pointwise(plan) => plan.apply(&mut x),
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
                Layer::Softmax { classes, stride } => {
                    for group in x.chunks_exact_mut(classes * stride) {
                        for offset in 0..*stride {
                            let lane = &mut group[offset..];
                            let max = lane
                                .iter()
                                .step_by(*stride)
                                .copied()
                                .fold(f32::NEG_INFINITY, f32::max);
                            let mut sum = 0.;
                            for v in lane.iter_mut().step_by(*stride) {
                                *v = (*v - max).exp();
                                sum += *v;
                            }
                            for v in lane.iter_mut().step_by(*stride) {
                                *v /= sum;
                            }
                        }
                    }
                }
            }
            if !x.iter().all(|v| v.is_finite()) {
                return Err(NonFinite);
            }
            for &id in &sources[1..] {
                remaining[id] -= 1;
                if remaining[id] == 0 {
                    slots[id] = Vec::new();
                }
            }
            slots.push(x);
        }
        slots.pop().ok_or(InvalidModel)
    }
}

#[cfg(test)]
mod tests;

mod vision;
pub use vision::{Detection, Window};

mod poses;
pub use poses::{ObjectView, PoseIndex};
