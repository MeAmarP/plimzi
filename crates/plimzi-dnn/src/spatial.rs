//! Layout planning is completed at load time, before any activation allocation.
use super::{HashMap, ModelError, ModelError::*, wire};

type Constants = HashMap<String, (Vec<i64>, Vec<f32>)>;
enum Kernel {
    Conv {
        weights: Vec<f32>,
        bias: Vec<f32>,
        groups: usize,
    },
    Max,
    Average,
}
pub(super) struct Spatial {
    kernel: Kernel,
    input: [usize; 3],
    output: [usize; 3],
    size: [usize; 2],
    stride: [usize; 2],
    pad: [usize; 2],
}

pub(super) fn elements(shape: &[usize]) -> Result<usize, ModelError> {
    shape.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(d)
            .filter(|&k| k > 0 && k <= 65536)
            .ok_or(LimitExceeded)
    })
}

fn array<const N: usize>(values: &[i64]) -> Result<[usize; N], ModelError> {
    if values.len() != N || values.iter().any(|&v| !(0..=65536).contains(&v)) {
        return Err(InvalidModel);
    }
    Ok(std::array::from_fn(|i| values[i] as usize))
}

impl Spatial {
    pub(super) fn parse(
        node: &wire::Node,
        shape: &mut Vec<usize>,
        constants: &mut Constants,
        budget: &mut usize,
    ) -> Result<Self, ModelError> {
        let &[1, c, h, w] = shape.as_slice() else {
            return Err(Unsupported);
        };
        let mut groups = 1;
        let mut stride = [1, 1];
        let mut pads = [0; 4];
        let mut size = None;
        let mut seen = std::collections::HashSet::new();
        for a in &node.attributes {
            if a.float.is_some() || !seen.insert(&a.name) || !a.reference.is_empty() {
                return Err(InvalidModel);
            }
            match (a.name.as_str(), a.kind, a.integer) {
                ("strides", 7, None) => stride = array(&a.ints)?,
                ("pads", 7, None) => pads = array(&a.ints)?,
                ("kernel_shape", 7, None) => size = Some(array(&a.ints)?),
                ("dilations", 7, None) if a.ints == [1, 1] => {}
                ("group", 2, Some(n)) if node.op == "Conv" && a.ints.is_empty() => {
                    groups = usize::try_from(n).map_err(|_| InvalidModel)?;
                }
                _ => return Err(Unsupported),
            }
        }
        let (kernel, channels, depth) = match (node.op.as_str(), node.inputs.as_slice()) {
            ("Conv", [_, key, ..]) if node.inputs.len() <= 3 => {
                let (dims, weights) = constants.remove(key).ok_or(InvalidModel)?;
                let [m, d, y, x] = array(&dims)?;
                if m == 0
                    || groups == 0
                    || c % groups != 0
                    || m % groups != 0
                    || d != c / groups
                    || y == 0
                    || x == 0
                    || size.is_some_and(|s| s != [y, x])
                    || [m, d, y, x]
                        .into_iter()
                        .try_fold(1usize, usize::checked_mul)
                        != Some(weights.len())
                {
                    return Err(InvalidModel);
                }
                size = Some([y, x]);
                let bias = if let Some(name) = node.inputs.get(2).filter(|k| !k.is_empty()) {
                    let (dims, b) = constants.remove(name).ok_or(InvalidModel)?;
                    if dims != [m as i64] || b.len() != m {
                        return Err(InvalidModel);
                    }
                    b
                } else {
                    vec![0.; m]
                };
                (
                    Kernel::Conv {
                        weights,
                        bias,
                        groups,
                    },
                    m,
                    d,
                )
            }
            ("MaxPool", [_]) => (Kernel::Max, c, 1),
            ("AveragePool", [_]) => (Kernel::Average, c, 1),
            ("GlobalAveragePool", [_]) if node.attributes.is_empty() => {
                size = Some([h, w]);
                (Kernel::Average, c, 1)
            }
            _ => return Err(Unsupported),
        };
        let [kh, kw] = size.ok_or(InvalidModel)?;
        let [top, left, bottom, right] = pads;
        if stride.contains(&0)
            || top.max(bottom) >= kh
            || left.max(right) >= kw
            || h + top + bottom < kh
            || w + left + right < kw
        {
            return Err(InvalidModel);
        }
        let oh = (h + top + bottom - kh) / stride[0] + 1;
        let ow = (w + left + right - kw) / stride[1] + 1;
        *shape = vec![1, channels, oh, ow];
        let count = elements(shape)?;
        let work = [count, depth, kw, kh]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .ok_or(LimitExceeded)?;
        *budget = budget.checked_sub(work).ok_or(LimitExceeded)?;
        Ok(Self {
            kernel,
            input: [c, h, w],
            output: [channels, oh, ow],
            size: [kh, kw],
            stride,
            pad: [top, left],
        })
    }

    pub(super) fn apply(&self, src: &[f32]) -> Vec<f32> {
        let [depth, h, w] = self.input;
        let [channels, oh, ow] = self.output;
        let [kh, kw] = self.size;
        let mut out = Vec::with_capacity(channels * oh * ow);
        for m in 0..channels {
            let (first, inputs) = match &self.kernel {
                Kernel::Conv { groups, .. } => {
                    let inputs = depth / groups;
                    (m / (channels / groups) * inputs, inputs)
                }
                _ => (m, 1),
            };
            for y in 0..oh {
                for x in 0..ow {
                    let mut value = match &self.kernel {
                        Kernel::Conv { bias, .. } => bias[m],
                        Kernel::Max => f32::NEG_INFINITY,
                        Kernel::Average => 0.,
                    };
                    let mut count = 0usize;
                    for local in 0..inputs {
                        let c = first + local;
                        for v in 0..kh {
                            let row = (y * self.stride[0] + v).wrapping_sub(self.pad[0]);
                            if row >= h {
                                continue;
                            }
                            for u in 0..kw {
                                let col = (x * self.stride[1] + u).wrapping_sub(self.pad[1]);
                                if col >= w {
                                    continue;
                                }
                                let pixel = src[(c * h + row) * w + col];
                                match &self.kernel {
                                    Kernel::Conv { weights, .. } => {
                                        value += pixel
                                            * weights[((m * inputs + local) * kh + v) * kw + u]
                                    }
                                    Kernel::Max => value = value.max(pixel),
                                    Kernel::Average => {
                                        value += pixel;
                                        count += 1;
                                    }
                                }
                            }
                        }
                    }
                    if matches!(self.kernel, Kernel::Average) {
                        value /= count as f32;
                    }
                    out.push(value);
                }
            }
        }
        out
    }
}
