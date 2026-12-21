use plimzi_core::{Image, ImageError, ImageView};

/// Inverse map with bilinear interpolation at integer pixel centers.
/// Missing taps contribute zero. Each channel, including alpha, rounds once.
/// Nonfinite coordinates produce black.
pub fn remap_bilinear(
    input: ImageView<'_>,
    width: usize,
    height: usize,
    mut map: impl FnMut(usize, usize) -> (f64, f64),
) -> Result<Image, ImageError> {
    let mut dst = Image::zeros(width, height, input.format())?;
    let c = input.format().channels();
    for (i, pixel) in dst.as_bytes_mut().chunks_exact_mut(c).enumerate() {
        let (x, y) = map(i % width, i / width);
        if !(x > -1. && y > -1. && x < input.width() as f64 && y < input.height() as f64) {
            continue;
        }
        let (u, v) = (x.floor() as isize, y.floor() as isize);
        let (tx, ty) = (x - x.floor(), y - y.floor());
        let sample = |a: isize, b: isize, k: usize| {
            if a < 0 || b < 0 || a as usize >= input.width() || b as usize >= input.height() {
                return 0.;
            }
            f64::from(input.row(b as usize).unwrap()[a as usize * c + k])
        };
        for (k, out) in pixel.iter_mut().enumerate() {
            let line = |b| sample(u, b, k) * (1. - tx) + sample(u + 1, b, k) * tx;
            *out = (line(v) * (1. - ty) + line(v + 1) * ty).round() as u8;
        }
    }
    Ok(dst)
}

/// Half-pixel center resize with replicated edges.
pub fn resize_bilinear(
    input: ImageView<'_>,
    width: usize,
    height: usize,
) -> Result<Image, ImageError> {
    let center = |x: usize, n: usize, m: usize| {
        ((x as f64 + 0.5) * n as f64 / m as f64 - 0.5).clamp(0., (n - 1) as f64)
    };
    remap_bilinear(input, width, height, |x, y| {
        (
            center(x, input.width(), width),
            center(y, input.height(), height),
        )
    })
}

/// Destination-to-source perspective transform with zero extension.
pub fn warp_bilinear(
    input: ImageView<'_>,
    width: usize,
    height: usize,
    inverse: [[f64; 3]; 3],
) -> Result<Image, ImageError> {
    if !inverse.iter().flatten().all(|v| v.is_finite()) {
        return Err(ImageError::InvalidParameter);
    }
    remap_bilinear(input, width, height, |x, y| {
        let [u, v, w] = inverse.map(|[a, b, c]| a * x as f64 + b * y as f64 + c);
        (u / w, v / w)
    })
}

/// Destination-to-source affine transform using bilinear interpolation.
pub fn warp_affine(
    input: ImageView<'_>,
    width: usize,
    height: usize,
    [u, v]: [[f64; 3]; 2],
) -> Result<Image, ImageError> {
    warp_bilinear(input, width, height, [u, v, [0., 0., 1.]])
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::PixelFormat;
    #[test]
    fn distinguishes_zero_border_from_half_pixel_resize() {
        let v =
            ImageView::from_bytes(2, 2, PixelFormat::Gray8, 3, &[40, 80, 255, 120, 160]).unwrap();
        assert_eq!(resize_bilinear(v, 1, 1).unwrap().as_bytes(), [100]);
        assert_eq!(
            resize_bilinear(v, 3, 2).unwrap().as_bytes(),
            [40, 60, 80, 120, 140, 160]
        );
        assert_eq!(
            warp_affine(v, 2, 1, [[1., 0., -0.5], [0., 1., 0.5]])
                .unwrap()
                .as_bytes(),
            [40, 100]
        );
        assert_eq!(
            warp_bilinear(v, 2, 1, [[1., 0., 0.], [0., 1., 0.], [1., 0., 1.]])
                .unwrap()
                .as_bytes(),
            [40, 60]
        );
        assert_eq!(
            remap_bilinear(v, 1, 1, |_, _| (f64::NAN, 0.))
                .unwrap()
                .as_bytes(),
            [0]
        );
        assert!(warp_bilinear(v, 1, 1, [[f64::NAN; 3]; 3]).is_err());
        assert!(resize_bilinear(v, 0, 1).is_err());
    }
}
