use plimzi_core::{ImageError, ImageView, PixelFormat};

/// Refine the origin of B in A from a close prior, for instance the output
/// of [super::translation]. Fit B(x,y) ≈ A(x+dx,y+dy) by Gauss–Newton with
/// bilinear interpolation on the overlap. Assumes Gray8 and constant lighting.
/// Returns None for insufficient overlap, weak directional information or
/// failure to converge within 30 iterations. Repeated textures may yield
/// a local minimum. Start within about one pixel of the desired solution.
pub fn refine_translation(
    a: ImageView<'_>,
    b: ImageView<'_>,
    initial: [f64; 2],
) -> Result<Option<[f64; 2]>, ImageError> {
    if a.format() != PixelFormat::Gray8 || b.format() != PixelFormat::Gray8 {
        return Err(ImageError::UnsupportedFormat);
    }
    if !initial.iter().all(|v| v.is_finite()) {
        return Err(ImageError::InvalidParameter);
    }
    let [mut dx, mut dy] = initial;
    for _ in 0..30 {
        let (mut xx, mut xy, mut yy, mut rx, mut ry) = (0., 0., 0., 0., 0.);
        // Split the offset once. The leading margin allows centered
        // derivatives at integer knots for either direction of motion.
        let overlap = |n: usize, m: usize, offset: f64| {
            let shift = offset.floor() as isize;
            let start = 1usize.saturating_add_signed(shift.saturating_neg());
            let origin = start.saturating_add_signed(shift);
            let len = m
                .saturating_sub(start)
                .min(n.saturating_sub(1).saturating_sub(origin));
            (start, origin, len, offset - offset.floor())
        };
        let (x0, u0, width, tx) = overlap(a.width(), b.width(), dx);
        let (y0, v0, height, ty) = overlap(a.height(), b.height(), dy);
        if width < 3 || height < 3 {
            return Ok(None);
        }
        for row in 0..height {
            let above = a.row(v0 + row - 1).unwrap();
            let top = a.row(v0 + row).unwrap();
            let bottom = a.row(v0 + row + 1).unwrap();
            let target = b.row(y0 + row).unwrap();
            for (i, &value) in target[x0..x0 + width].iter().enumerate() {
                let j = u0 + i;
                let (p, q) = (f64::from(top[j]), f64::from(top[j + 1]));
                let (r, s) = (f64::from(bottom[j]), f64::from(bottom[j + 1]));
                let first = p + tx * (q - p);
                let second = r + tx * (s - r);
                let gx = if tx == 0. {
                    0.5 * ((1. - ty) * (q - f64::from(top[j - 1]))
                        + ty * (s - f64::from(bottom[j - 1])))
                } else {
                    (1. - ty) * (q - p) + ty * (s - r)
                };
                let gy = if ty == 0. {
                    0.5 * (second
                        - ((1. - tx) * f64::from(above[j]) + tx * f64::from(above[j + 1])))
                } else {
                    second - first
                };
                let residual = f64::from(value) - (first + ty * (second - first));
                xx += gx * gx;
                xy += gx * gy;
                yy += gy * gy;
                rx += gx * residual;
                ry += gy * residual;
            }
        }
        let det = xx * yy - xy * xy;
        if xx + yy < (width * height) as f64 || det <= 1e-8 * (xx + yy).powi(2) {
            return Ok(None);
        }
        let sx = (yy * rx - xy * ry) / det;
        let sy = (xx * ry - xy * rx) / det;
        let length = sx.hypot(sy);
        dx += sx / length.max(1.);
        dy += sy / length.max(1.);
        if length < 1e-4 {
            return Ok(Some([dx, dy]));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::Image;
    use plimzi_imgproc::remap_bilinear;
    #[test]
    fn recovers_fractional_crops_on_strided_texture() {
        let img = Image::from_vec(
            57,
            48,
            PixelFormat::Gray8,
            (0..57 * 48)
                .map(|k| ((k * 47 + k * k * 11) % 251) as u8)
                .collect(),
        )
        .unwrap();
        let a = img.view().crop(1, 1, 48, 45).unwrap();
        for (dx, dy) in [(2.25, 3.375), (-1.25, -2.375)] {
            let b = remap_bilinear(a, 40, 40, |x, y| (x as f64 + dx, y as f64 + dy)).unwrap();
            let [x, y] = refine_translation(a, b.view(), [dx.round(), dy.round()])
                .unwrap()
                .unwrap();
            assert!((x - dx).hypot(y - dy) < 0.01, "{x},{y}");
        }
    }

    #[test]
    fn rejects_flat_or_nonoverlapping_views_and_bad_seeds() {
        let blank = Image::zeros(5, 5, PixelFormat::Gray8).unwrap();
        let v = blank.view();
        for prior in [[0., 0.], [1e30, -1e30], [4., 4.]] {
            assert_eq!(refine_translation(v, v, prior).unwrap(), None);
        }
        assert!(refine_translation(v, v, [0., f64::NAN]).is_err());
    }
}
