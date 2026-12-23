//! Static shape inputs and axis permutations for opset 13.
use super::{Layer, ModelError, ModelError::*, pointwise, spatial, wire};
use std::collections::HashMap;

const MAX_RANK: usize = 6;
pub(super) fn integers(w: wire::Weight) -> Result<Vec<i64>, ModelError> {
    let [count] = w.dims.as_slice() else {
        return Err(Unsupported);
    };
    if !(1..=MAX_RANK as i64).contains(count) || !w.values.is_empty() {
        return Err(InvalidModel);
    }
    let count = *count as usize;
    if w.raw.is_empty() && w.integers.len() == count {
        return Ok(w.integers);
    }
    if !w.integers.is_empty() || w.raw.len() != 8 * count {
        return Err(InvalidModel);
    }
    Ok(w.raw
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect())
}

fn reshape(input: &[usize], spec: &[i64]) -> Result<Vec<usize>, ModelError> {
    let mut inferred = None;
    let mut out = Vec::new();
    for (i, &d) in spec.iter().enumerate() {
        out.push(match d {
            0 => *input.get(i).ok_or(InvalidModel)?,
            -1 if inferred.is_none() => {
                inferred = Some(i);
                1
            }
            1.. => usize::try_from(d).map_err(|_| LimitExceeded)?,
            _ => return Err(InvalidModel),
        });
    }
    let size = spatial::elements(input)?;
    let known = spatial::elements(&out)?;
    if let Some(i) = inferred {
        if size % known != 0 {
            return Err(InvalidModel);
        }
        out[i] = size / known;
    } else if size != known {
        return Err(InvalidModel);
    }
    Ok(out)
}

fn singleton(input: &[usize], axes: &[i64], insert: bool) -> Result<Vec<usize>, ModelError> {
    let rank = if insert {
        input.len() + axes.len()
    } else {
        input.len()
    };
    if rank > MAX_RANK {
        return Err(Unsupported);
    }
    let mut selected = vec![false; rank];
    for &axis in axes {
        let n = rank as i64;
        if !(-n..n).contains(&axis) {
            return Err(InvalidModel);
        }
        let i = axis.rem_euclid(n) as usize;
        if selected[i] || (!insert && input[i] != 1) {
            return Err(InvalidModel);
        }
        selected[i] = true;
    }
    let mut out = Vec::new();
    let mut values = input.iter().copied();
    for chosen in selected {
        if insert && chosen {
            out.push(1);
        } else {
            let d = values.next().ok_or(InvalidModel)?;
            if !chosen {
                out.push(d);
            }
        }
    }
    Ok(out)
}

pub(super) fn parse(
    node: &wire::Node,
    dims: &mut Vec<usize>,
    params: &mut HashMap<String, Vec<i64>>,
) -> Result<Layer, ModelError> {
    let mut layer = Layer::Pointwise(pointwise::Plan::Identity);
    let out = match (node.op.as_str(), node.inputs.as_slice()) {
        ("Transpose", [_]) => {
            let rank = dims.len();
            let perm = match node.attributes.as_slice() {
                [] => (0..rank as i64).rev().collect(),
                [a] if a.name == "perm"
                    && a.kind == 7
                    && a.ints.len() == rank
                    && a.float.is_none()
                    && a.integer.is_none()
                    && a.reference.is_empty() =>
                {
                    a.ints.clone()
                }
                _ => return Err(InvalidModel),
            };
            let mut seen = vec![false; rank];
            let mut axes = Vec::new();
            let mut shape = Vec::new();
            for p in perm {
                let i = usize::try_from(p).map_err(|_| InvalidModel)?;
                if i >= rank || seen[i] {
                    return Err(InvalidModel);
                }
                seen[i] = true;
                shape.push(dims[i]);
                axes.push((dims[i], dims[i + 1..].iter().product()));
            }
            layer = Layer::Transpose(axes);
            shape
        }
        ("Squeeze", [_]) => dims.iter().copied().filter(|&d| d != 1).collect(),
        (op, [_, key]) if op != "Transpose" => {
            let spec = params.remove(key).ok_or(Unsupported)?;
            match op {
                "Reshape" => reshape(dims, &spec)?,
                "Squeeze" | "Unsqueeze" => singleton(dims, &spec, op == "Unsqueeze")?,
                _ => return Err(Unsupported),
            }
        }
        _ => return Err(InvalidModel),
    };
    if !(2..=MAX_RANK).contains(&out.len()) || out[0] != 1 {
        return Err(Unsupported);
    }
    *dims = out;
    Ok(layer)
}

pub(super) fn transpose(input: &[f32], axes: &[(usize, usize)]) -> Vec<f32> {
    (0..input.len())
        .map(|mut index| {
            let mut src = 0;
            for &(size, stride) in axes.iter().rev() {
                src += index % size * stride;
                index /= size;
            }
            input[src]
        })
        .collect()
}
