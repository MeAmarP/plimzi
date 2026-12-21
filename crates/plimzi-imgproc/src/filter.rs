//! Replicated-border filters. Every channel, including alpha, is independent.
use crate::filled;
use plimzi_core::{Image, ImageError, ImageView};

fn clamp(i: usize, j: usize, half: usize, len: usize) -> usize {
    i.saturating_add(j).saturating_sub(half).min(len - 1)
}

/// Centered correlation with a row-major odd-sized kernel. Coefficients
/// are used as supplied. Round to nearest and saturate after accumulation.
pub fn filter_2d(
    input: ImageView<'_>,
    kernel: &[f64],
    columns: usize,
) -> Result<Image, ImageError> {
    let magnitude = kernel.iter().map(|x| x.abs()).sum::<f64>();
    if columns % 2 == 0
        || kernel.len() % columns != 0
        || (kernel.len() / columns) % 2 == 0
        || !magnitude.is_finite()
        || magnitude > f64::MAX / 256.
    {
        return Err(ImageError::InvalidParameter);
    }
    let (w, h, c) = (input.width(), input.height(), input.format().channels());
    let rows = kernel.len() / columns;
    let mut out = Image::zeros(w, h, input.format())?;
    for (i, value) in out.as_bytes_mut().iter_mut().enumerate() {
        let (x, y) = (i / c % w, i / c / w);
        let mut sum = 0.;
        for (dy, weights) in kernel.chunks_exact(columns).enumerate() {
            let row = input.row(clamp(y, dy, rows / 2, h)).unwrap();
            for (dx, &a) in weights.iter().enumerate() {
                sum += a * f64::from(row[clamp(x, dx, columns / 2, w) * c + i % c]);
            }
        }
        *value = sum.round() as u8;
    }
    Ok(out)
}

/// Smooth a packed floating-point plane with a normalized separable Gaussian.
/// Radius is ceil(3 sigma), limited to 256. Nonfinite input samples propagate.
pub fn gaussian_plane(src: &[f64], width: usize, sigma: f64) -> Result<Vec<f64>, ImageError> {
    if width == 0 || src.is_empty() || src.len() % width != 0 || !(sigma > 0. && 3. * sigma <= 256.)
    {
        return Err(ImageError::InvalidParameter);
    }
    let height = src.len() / width;
    let radius = (3. * sigma).ceil() as usize;
    let mut weights: Vec<_> = (0..=2 * radius)
        .map(|i| (-0.5 * (i.abs_diff(radius) as f64 / sigma).powi(2)).exp())
        .collect();
    let norm = weights.iter().sum::<f64>();
    for v in &mut weights {
        *v /= norm;
    }
    let mut tmp = filled(src.len(), 0.)?;
    let mut result = filled(src.len(), 0.)?;
    for (i, out) in tmp.iter_mut().enumerate() {
        let x = i % width;
        *out = weights
            .iter()
            .enumerate()
            .map(|(j, w)| w * src[i - x + clamp(x, j, radius, width)])
            .sum();
    }
    for (i, out) in result.iter_mut().enumerate() {
        *out = weights
            .iter()
            .enumerate()
            .map(|(j, w)| w * tmp[clamp(i / width, j, radius, height) * width + i % width])
            .sum();
    }
    Ok(result)
}

/// Gaussian smoothing with one final rounding step per channel.
pub fn gaussian_blur(input: ImageView<'_>, sigma: f64) -> Result<Image, ImageError> {
    let (w, h, c) = (input.width(), input.height(), input.format().channels());
    let mut out = Image::zeros(w, h, input.format())?;
    let mut plane = filled(w * h, 0.)?;
    for channel in 0..c {
        for (y, dst) in plane.chunks_exact_mut(w).enumerate() {
            for (v, px) in dst.iter_mut().zip(input.row(y).unwrap().chunks_exact(c)) {
                *v = f64::from(px[channel]);
            }
        }
        for (dst, v) in out
            .as_bytes_mut()
            .chunks_exact_mut(c)
            .zip(gaussian_plane(&plane, w, sigma)?)
        {
            dst[channel] = v.round() as u8;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::PixelFormat;
    #[test]
    fn correlates_in_given_order_and_clamps_edges() {
        let v = ImageView::from_bytes(3, 1, PixelFormat::Gray8, 3, &[5, 250, 0]).unwrap();
        assert_eq!(
            filter_2d(v, &[-2., 0., 2.], 3).unwrap().as_bytes(),
            [255, 0, 0]
        );
        for k in [&[f64::NAN][..], &[1., 1.], &[]] {
            assert!(filter_2d(v, k, k.len()).is_err());
        }
    }
    #[test]
    fn gaussian_is_symmetric_and_ignores_padding() {
        let v = ImageView::from_bytes(
            1,
            3,
            PixelFormat::Rgb8,
            4,
            &[0, 8, 9, 66, 255, 8, 9, 99, 0, 8, 9],
        )
        .unwrap();
        assert_eq!(
            gaussian_blur(v, 1.).unwrap().as_bytes(),
            [62, 8, 9, 102, 8, 9, 62, 8, 9]
        );
        for s in [0., -1., f64::NAN, 100.] {
            assert!(gaussian_blur(v, s).is_err());
        }
    }
}
