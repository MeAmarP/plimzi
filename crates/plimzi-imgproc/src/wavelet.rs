//! Reversible integer Cohen–Daubechies–Feauveau 5/3 lifting.
use crate::filled;
use plimzi_core::ImageError;

// Whole-sample symmetric extension at either endpoint.
fn lift(v: &mut [i32], tmp: &mut [i32], inverse: bool) -> Result<(), ImageError> {
    let n = v.len();
    if n < 2 {
        return Ok(());
    }
    let split = n.div_ceil(2);
    if inverse {
        for (i, x) in tmp[..n].iter_mut().enumerate() {
            *x = v[i / 2 + (i % 2) * split];
        }
        v.copy_from_slice(&tmp[..n]);
    }
    for update in [inverse, !inverse] {
        for i in (usize::from(!update)..n).step_by(2) {
            let left = v[i.abs_diff(1)] as i64;
            let right = v[if i + 1 < n { i + 1 } else { i - 1 }] as i64;
            let delta = if update {
                (left + right + 2) >> 2
            } else {
                -((left + right) >> 1)
            };
            v[i] = i32::try_from(i64::from(v[i]) + if inverse { -delta } else { delta })
                .map_err(|_| ImageError::InvalidParameter)?;
        }
    }
    if !inverse {
        for (i, &x) in v.iter().enumerate() {
            tmp[i / 2 + (i % 2) * split] = x;
        }
        v.copy_from_slice(&tmp[..n]);
    }
    Ok(())
}

/// Transform a packed signed plane. Each stage recurses into the upper-left
/// approximation, rounding odd sizes up. Reverse with the same level count.
/// Rejects coefficient overflow without modifying the input.
pub fn cdf53(
    data: &mut [i32],
    width: usize,
    levels: usize,
    inverse: bool,
) -> Result<(), ImageError> {
    if width == 0 || data.is_empty() || data.len() % width != 0 || levels > usize::BITS as usize {
        return Err(ImageError::InvalidParameter);
    }
    let (mut w, mut h) = (width, data.len() / width);
    let mut sizes = Vec::new();
    for _ in 0..levels {
        if w == 1 && h == 1 {
            return Err(ImageError::InvalidParameter);
        }
        sizes.push((w, h));
        w = w.div_ceil(2);
        h = h.div_ceil(2);
    }
    if inverse {
        sizes.reverse();
    }
    let mut work = filled(data.len(), 0)?;
    work.copy_from_slice(data);
    let mut col = filled(data.len() / width, 0)?;
    let mut tmp = filled(width.max(col.len()), 0)?;
    for (w, h) in sizes {
        for vertical in [inverse, !inverse] {
            if vertical {
                for x in 0..w {
                    for y in 0..h {
                        col[y] = work[y * width + x];
                    }
                    lift(&mut col[..h], &mut tmp, inverse)?;
                    for y in 0..h {
                        work[y * width + x] = col[y];
                    }
                }
            } else {
                for row in work.chunks_exact_mut(width).take(h) {
                    lift(&mut row[..w], &mut tmp, inverse)?;
                }
            }
        }
    }
    data.copy_from_slice(&work);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preserves_signed_odd_planes_and_predicts_a_ramp() {
        let mut ramp = [0, 1, 2, 3, 4];
        cdf53(&mut ramp, 5, 1, false).unwrap();
        assert_eq!(ramp, [0, 2, 4, 0, 0]);
        for w in 1usize..10 {
            for h in 1usize..10 {
                let src: Vec<_> = (0..w * h).map(|i| ((i * 139) % 97) as i32 - 48).collect();
                let mut v = src.clone();
                for inverse in [false, true] {
                    cdf53(&mut v, w, w.max(h).ilog2() as usize, inverse).unwrap();
                }
                assert_eq!(src, v);
            }
        }
    }
    #[test]
    fn overflow_is_atomic() {
        let mut v = [i32::MIN, i32::MAX];
        assert!(cdf53(&mut v, 2, 1, false).is_err());
        assert_eq!(v, [i32::MIN, i32::MAX]);
        assert!(cdf53(&mut v, 2, 2, true).is_err());
    }
}
