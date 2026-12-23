use crate::{filled, require_gray};
use plimzi_core::{Image, ImageError, ImageView};

/// Contrast-limited adaptive histogram equalization on Gray8.
/// Grid dimensions count tiles and may not exceed image dimensions.
/// Each tile uses ceil(width / columns) by ceil(height / rows) pixels,
/// reflecting any overhang without repeating the edge. A positive limit
/// multiplies the average bin count (minimum one sample before excess
/// redistribution). Zero disables clipping. The full CDF is mapped to
/// 0–255, then interpolated bilinearly between tile centers.
pub fn clahe(
    input: ImageView<'_>,
    [cols, rows]: [usize; 2],
    limit: f64,
) -> Result<Image, ImageError> {
    require_gray(input)?;
    let (w, h) = (input.width(), input.height());
    if cols == 0 || rows == 0 || cols > w || rows > h || !limit.is_finite() || limit < 0. {
        return Err(ImageError::InvalidParameter);
    }
    let (tw, th) = (w.div_ceil(cols), h.div_ceil(rows));
    let area = tw * th;
    let cap = if limit == 0. {
        area
    } else {
        ((limit * area as f64 / 256.) as usize).max(1)
    };
    let mut output = Image::zeros(w, h, input.format())?;
    // Only the two tile rows bracketing the output scanline are needed.
    let mut tables = filled(2 * cols, [0u8; 256])?;
    let mut next = 0;
    for (y, line) in output.as_bytes_mut().chunks_exact_mut(w).enumerate() {
        let (top, bottom, dy) = axis(y, th, rows);
        while next <= bottom {
            for tile in 0..cols {
                let mut histogram = [0usize; 256];
                for j in next * th..(next + 1) * th {
                    let src = input.row(reflect(j, h)).unwrap();
                    for i in tile * tw..(tile + 1) * tw {
                        histogram[usize::from(src[reflect(i, w)])] += 1;
                    }
                }
                tables[(next % 2) * cols + tile] = table(histogram, area, cap);
            }
            next += 1;
        }
        for (x, pixel) in line.iter_mut().enumerate() {
            let (left, right, dx) = axis(x, tw, cols);
            let p = usize::from(input.row(y).unwrap()[x]);
            let blend = |row: usize| {
                let base = (row % 2) * cols;
                f64::from(tables[base + left][p]) * (1. - dx)
                    + f64::from(tables[base + right][p]) * dx
            };
            *pixel = (blend(top) * (1. - dy) + blend(bottom) * dy).round_ties_even() as u8;
        }
    }
    Ok(output)
}

fn reflect(i: usize, len: usize) -> usize {
    if i < len { i } else { len - 2 - (i - len) }
}

fn axis(i: usize, size: usize, count: usize) -> (usize, usize, f64) {
    let t = (i as f64 / size as f64 - 0.5).max(0.);
    let lo = t as usize;
    (lo, (lo + 1).min(count - 1), t.fract())
}

fn table(mut bins: [usize; 256], area: usize, cap: usize) -> [u8; 256] {
    let mut excess = 0;
    for b in &mut bins {
        excess += b.saturating_sub(cap);
        *b = (*b).min(cap);
    }
    let remainder = excess % 256;
    if let Some(step) = 256usize.checked_div(remainder) {
        for bin in bins.iter_mut().step_by(step).take(remainder) {
            *bin += 1;
        }
    }
    let mut sum = 0;
    bins.map(|n| {
        sum += n + excess / 256;
        (sum as f64 * 255. / area as f64).round_ties_even() as u8
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::PixelFormat::Gray8;
    #[test]
    fn clips_and_redistributes_count_without_losing_mass() {
        let v = ImageView::from_bytes(4, 1, Gray8, 4, &[0, 0, 0, 255]).unwrap();
        assert_eq!(
            clahe(v, [1, 1], 0.).unwrap().as_bytes(),
            [191, 191, 191, 255]
        );
        assert_eq!(
            clahe(v, [1, 1], 2.).unwrap().as_bytes(),
            [128, 128, 128, 255]
        );
        for grid in [[0, 1], [5, 1], [1, 2]] {
            assert!(clahe(v, grid, 1.).is_err());
        }
        assert!(clahe(v, [1, 1], f64::NAN).is_err());
    }
    #[test]
    fn interpolates_across_rows_and_reflects_odd_edges() {
        let v =
            ImageView::from_bytes(1, 5, Gray8, 2, &[20, 99, 10, 99, 20, 99, 30, 99, 40]).unwrap();
        assert_eq!(
            clahe(v, [1, 3], 0.).unwrap().as_bytes(),
            [255, 128, 192, 255, 255]
        );
    }
}
