//! Orthonormal transforms on packed floating-point image planes.
use crate::filled;
use plimzi_core::ImageError;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

fn height(data: &[f64], width: usize) -> Result<usize, ImageError> {
    if width == 0
        || data.is_empty()
        || data.len() % width != 0
        || data.iter().any(|x| !x.is_finite())
    {
        return Err(ImageError::InvalidParameter);
    }
    Ok(data.len() / width)
}

fn rows_cols(
    data: &mut [f64],
    pitch: usize,
    w: usize,
    h: usize,
    inverse: bool,
    column: &mut [f64],
    mut op: impl FnMut(&mut [f64]),
) {
    for columns in [inverse, !inverse] {
        if columns {
            for x in 0..w {
                for y in 0..h {
                    column[y] = data[y * pitch + x];
                }
                op(&mut column[..h]);
                for y in 0..h {
                    data[y * pitch + x] = column[y];
                }
            }
        } else {
            for row in data.chunks_exact_mut(pitch).take(h) {
                op(&mut row[..w]);
            }
        }
    }
}

/// Orthonormal DCT-II or its inverse on a rectangular block. Direct
/// separable evaluation for blocks up to 256 × 256. DC occupies index 0.
pub fn dct2(data: &mut [f64], width: usize, inverse: bool) -> Result<(), ImageError> {
    let h = height(data, width)?;
    if width.max(h) > 256 {
        return Err(ImageError::InvalidParameter);
    }
    let mut col = filled(h, 0.)?;
    let mut tmp = filled(width.max(h), 0.)?;
    rows_cols(data, width, width, h, inverse, &mut col, |v| {
        let n = v.len();
        let scale = (2. / n as f64).sqrt();
        for (i, dst) in tmp[..n].iter_mut().enumerate() {
            *dst = v
                .iter()
                .enumerate()
                .map(|(j, &sample)| {
                    let (k, x) = if inverse { (j, i) } else { (i, j) };
                    let weight = if k == 0 {
                        FRAC_1_SQRT_2
                    } else {
                        (PI * (x as f64 + 0.5) * k as f64 / n as f64).cos()
                    };
                    weight * sample
                })
                .sum::<f64>()
                * scale;
        }
        v.copy_from_slice(&tmp[..n]);
    });
    Ok(())
}

/// Separable Walsh–Hadamard transform in natural Hadamard order.
/// Both axes must be powers of two. Apply again to invert.
pub fn hadamard2(data: &mut [f64], width: usize) -> Result<(), ImageError> {
    let h = height(data, width)?;
    if !width.is_power_of_two() || !h.is_power_of_two() {
        return Err(ImageError::InvalidParameter);
    }
    let mut col = filled(h, 0.)?;
    rows_cols(data, width, width, h, false, &mut col, |v| {
        let mut n = 1;
        while n < v.len() {
            for pair in v.chunks_exact_mut(2 * n) {
                let (a, b) = pair.split_at_mut(n);
                for (x, y) in a.iter_mut().zip(b) {
                    (*x, *y) = ((*x + *y) * FRAC_1_SQRT_2, (*x - *y) * FRAC_1_SQRT_2);
                }
            }
            n *= 2;
        }
    });
    Ok(())
}

/// Multilevel Haar wavelets. Recurse into the top-left approximation
/// quadrant. Both dimensions must be divisible by 2 raised to `levels`.
/// Use the same level count when inverting.
pub fn haar2(data: &mut [f64], width: usize, levels: u32, inverse: bool) -> Result<(), ImageError> {
    let h = height(data, width)?;
    if levels > width.trailing_zeros().min(h.trailing_zeros()) {
        return Err(ImageError::InvalidParameter);
    }
    let mut col = filled(h, 0.)?;
    let mut tmp = filled(width.max(h), 0.)?;
    for step in 0..levels {
        let level = if inverse { levels - step - 1 } else { step };
        rows_cols(
            data,
            width,
            width >> level,
            h >> level,
            inverse,
            &mut col,
            |v| {
                let half = v.len() / 2;
                for i in 0..half {
                    let (a, b, c, d) = if inverse {
                        (i, i + half, 2 * i, 2 * i + 1)
                    } else {
                        (2 * i, 2 * i + 1, i, i + half)
                    };
                    tmp[c] = (v[a] + v[b]) * FRAC_1_SQRT_2;
                    tmp[d] = (v[a] - v[b]) * FRAC_1_SQRT_2;
                }
                v.copy_from_slice(&tmp[..v.len()]);
            },
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rectangular_round_trips_preserve_energy() {
        let original: Vec<_> = (0..32).map(|v| (v % 7) as f64 - 3.).collect();
        let energy = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>();
        for kind in 0..3 {
            let mut data = original.clone();
            for inverse in [false, true] {
                match kind {
                    0 => haar2(&mut data, 8, 2, inverse),
                    1 => dct2(&mut data, 8, inverse),
                    _ => hadamard2(&mut data, 8),
                }
                .unwrap();
                assert!((energy(&data) - energy(&original)).abs() < 1e-10);
            }
            assert!(
                data.iter()
                    .zip(&original)
                    .all(|(a, b)| (a - b).abs() < 1e-10)
            );
        }
    }
    #[test]
    fn constant_blocks_have_only_dc_and_invalid_levels_leave_data_intact() {
        let mut data = [5.; 12];
        assert!(haar2(&mut data, 6, 2, false).is_err());
        assert!(hadamard2(&mut data, 6).is_err());
        assert_eq!(data, [5.; 12]);
        dct2(&mut data, 4, false).unwrap();
        assert!((data[0] - 5. * 12f64.sqrt()).abs() < 1e-10);
        assert!(data[1..].iter().all(|v| v.abs() < 1e-10));
    }
}
