//! Shape-preserving ops with constant parameters for opset 13.
use super::{HashMap, ModelError, wire::Node};
use ModelError::*;

pub(super) enum Plan {
    Identity,
    Leaky(f32),
    Tanh,
    Norm {
        params: Vec<[f32; 4]>,
        stride: usize,
    },
    Binary {
        op: fn(f32, f32) -> f32,
        values: Vec<f32>,
        axes: Vec<(usize, usize)>,
    },
}

impl Plan {
    pub(super) fn parse(
        node: &Node,
        shape: &[usize],
        constants: &mut HashMap<String, (Vec<i64>, Vec<f32>)>,
    ) -> Result<Self, ModelError> {
        let channels = shape[1];
        let stride: usize = shape[2..].iter().product();
        let mut epsilon = 1e-5;
        let mut alpha = 0.01;
        let mut seen = std::collections::HashSet::new();
        for a in &node.attributes {
            if a.kind != 1
                || !a.reference.is_empty()
                || !a.ints.is_empty()
                || a.integer.is_some()
                || !seen.insert(&a.name)
            {
                return Err(InvalidModel);
            }
            let x = a.float.ok_or(InvalidModel)?;
            if !x.is_finite() {
                return Err(NonFinite);
            }
            match (node.op.as_str(), a.name.as_str()) {
                ("LeakyRelu", "alpha") => alpha = x,
                ("BatchNormalization", "epsilon") if x >= 0. => epsilon = x,
                ("BatchNormalization", "momentum") => {}
                _ => return Err(Unsupported),
            }
        }
        match (node.op.as_str(), node.inputs.as_slice()) {
            ("Identity", [_]) => Ok(Self::Identity),
            ("LeakyRelu", [_]) => Ok(Self::Leaky(alpha)),
            ("Tanh", [_]) => Ok(Self::Tanh),
            ("BatchNormalization", [_, scale, bias, mean, var]) => {
                let mut params = vec![[0.; 4]; channels];
                for (field, key) in [scale, bias, mean, var].iter().enumerate() {
                    let (dims, v) = constants.remove(*key).ok_or(Unsupported)?;
                    if dims != [channels as i64] || v.len() != channels {
                        return Err(InvalidModel);
                    }
                    for (p, x) in params.iter_mut().zip(v) {
                        p[field] = x;
                    }
                }
                for p in &mut params {
                    if p[3] < 0. || p[3] + epsilon <= 0. || !(p[3] + epsilon).is_finite() {
                        return Err(InvalidModel);
                    }
                    p[3] = (p[3] + epsilon).sqrt();
                }
                Ok(Self::Norm { params, stride })
            }
            (kind, [_, key]) => {
                let op: fn(f32, f32) -> f32 = match kind {
                    "Add" => |x, y| x + y,
                    "Mul" => |x, y| x * y,
                    "Sub" => |x, y| x - y,
                    "Div" => |x, y| x / y,
                    _ => return Err(Unsupported),
                };
                let (dims, values) = constants.remove(key).ok_or(Unsupported)?;
                // Right-aligned ONNX broadcasting. A rank-one vector
                // matches the final axis, never an implicit NCHW channel.
                if dims.len() > shape.len() {
                    return Err(InvalidModel);
                }
                let offset = shape.len() - dims.len();
                let mut len = 1;
                for (i, &d) in dims.iter().enumerate() {
                    if d != 1 && d != shape[offset + i] as i64 {
                        return Err(InvalidModel);
                    }
                    len *= d as usize;
                }
                if len != values.len() {
                    return Err(InvalidModel);
                }
                let axes = dims
                    .iter()
                    .enumerate()
                    .filter(|(_, d)| **d != 1)
                    .map(|(i, d)| (shape[offset + i + 1..].iter().product(), *d as usize))
                    .collect();
                Ok(Self::Binary { op, values, axes })
            }
            _ => Err(Unsupported),
        }
    }

    pub(super) fn apply(&self, x: &mut [f32]) {
        match self {
            Self::Identity => {}
            Self::Tanh => x.iter_mut().for_each(|v| *v = v.tanh()),
            Self::Leaky(a) => {
                for v in x {
                    if *v < 0. {
                        *v *= a;
                    }
                }
            }
            Self::Norm { params, stride } => {
                for (plane, &[scale, bias, mean, std]) in x.chunks_exact_mut(*stride).zip(params) {
                    for v in plane {
                        *v = (*v - mean) / std * scale + bias;
                    }
                }
            }
            Self::Binary { op, values, axes } => {
                for (i, v) in x.iter_mut().enumerate() {
                    let j = axes
                        .iter()
                        .fold(0, |acc, &(stride, size)| acc * size + i / stride % size);
                    *v = op(*v, values[j]);
                }
            }
        }
    }
}
