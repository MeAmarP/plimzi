//! Edge-preserving filtering with an independent Gray8 guide.
//! Windows shrink at the image edges. Samples use the range 0 through 255.
use super::gray;
use plimzi_core::{Image, ImageError, ImageView, PixelFormat};

fn validate(guide: ImageView<'_>, src: ImageView<'_>) -> Result<(usize, usize), ImageError> {
    gray(guide)?;
    gray(src)?;
    let shape = (guide.width(), guide.height());
    if shape != (src.width(), src.height()) {
        return Err(ImageError::ShapeMismatch);
    }
    Ok(shape)
}

fn update<const N: usize>(sum: &mut [f64; N], value: [f64; N], sign: f64) {
    for (s, v) in sum.iter_mut().zip(value) {
        *s += sign * v;
    }
}

// Slide column sums vertically and a row total horizontally. Use the
// actual clipped area to normalize corners, including one-pixel axes.
fn means<const N: usize>(
    w: usize,
    h: usize,
    r: usize,
    sample: impl Fn(usize, usize) -> [f64; N],
) -> Result<Vec<[f64; N]>, ImageError> {
    let mut columns = Vec::new();
    columns
        .try_reserve_exact(w)
        .map_err(|_| ImageError::AllocationFailed)?;
    columns.resize(w, [0.; N]);
    let mut out = Vec::new();
    out.try_reserve_exact(w * h)
        .map_err(|_| ImageError::AllocationFailed)?;
    let mut bottom = 0;
    for y in 0..h {
        let top = y.saturating_sub(r);
        if top > 0 {
            for (x, column) in columns.iter_mut().enumerate() {
                update(column, sample(x, top - 1), -1.);
            }
        }
        while bottom <= y.saturating_add(r).min(h - 1) {
            for (x, column) in columns.iter_mut().enumerate() {
                update(column, sample(x, bottom), 1.);
            }
            bottom += 1;
        }
        let mut total = [0.; N];
        let mut right = 0;
        for x in 0..w {
            let left = x.saturating_sub(r);
            if left > 0 {
                update(&mut total, columns[left - 1], -1.);
            }
            while right <= x.saturating_add(r).min(w - 1) {
                update(&mut total, columns[right], 1.);
                right += 1;
            }
            let area = ((right - left) * (bottom - top)) as f64;
            out.push(total.map(|s| s / area));
        }
    }
    Ok(out)
}

/// Fit a local linear model of the source against the guide and average
/// its coefficients in overlapping square windows. Epsilon regularizes
/// variance in squared byte levels. Runtime is linear in the pixel count.
pub fn filter(
    guide: ImageView<'_>,
    src: ImageView<'_>,
    radius: usize,
    epsilon: f64,
) -> Result<Image, ImageError> {
    let (w, h) = validate(guide, src)?;
    if !epsilon.is_finite() || epsilon <= 0. {
        return Err(ImageError::InvalidParameter);
    }
    let intensity = |x: usize, y: usize| f64::from(guide.row(y).unwrap()[x]);
    let mut moments = means(w, h, radius, |x, y| {
        let g = intensity(x, y);
        let p = f64::from(src.row(y).unwrap()[x]);
        [g, p, g * g, g * p]
    })?;
    for m in &mut moments {
        let [g, p, gg, gp] = *m;
        let var = gg - g * g;
        let a = if var > 0. {
            (gp - g * p) / (var + epsilon)
        } else {
            0.
        };
        m[0] = a;
        m[1] = p - a * g;
    }
    let coefficients = means(w, h, radius, |x, y| {
        let m = moments[y * w + x];
        [m[0], m[1]]
    })?;
    let mut result = Image::zeros(w, h, PixelFormat::Gray8)?;
    for (i, (dst, [a, b])) in result
        .as_bytes_mut()
        .iter_mut()
        .zip(coefficients)
        .enumerate()
    {
        *dst = (a * intensity(i % w, i / w) + b).round() as u8;
    }
    Ok(result)
}

/// Joint bilateral smoothing on a disk of radius 0 through 32. Spatial
/// sigma is in pixels and range sigma in guide intensity levels.
pub fn joint_bilateral(
    guide: ImageView<'_>,
    src: ImageView<'_>,
    radius: usize,
    space: f64,
    range: f64,
) -> Result<Image, ImageError> {
    let (w, h) = validate(guide, src)?;
    if radius > 32 || [space, range].iter().any(|s| !s.is_finite() || *s <= 0.) {
        return Err(ImageError::InvalidParameter);
    }
    let gaussian = |d: f64, s: f64| (-0.5 * (d / s).powi(2)).exp();
    let weights: [f64; 256] = std::array::from_fn(|i| gaussian(i as f64, range));
    let spatial: Vec<_> = (0..=radius * radius)
        .map(|i| gaussian((i as f64).sqrt(), space))
        .collect();
    let mut result = Image::zeros(w, h, PixelFormat::Gray8)?;
    for (i, dst) in result.as_bytes_mut().iter_mut().enumerate() {
        let (x, y) = (i % w, i / w);
        let center = guide.row(y).unwrap()[x];
        let (mut sum, mut mass) = (0., 0.);
        for j in y.saturating_sub(radius)..=(y + radius).min(h - 1) {
            let row = src.row(j).unwrap();
            let refs = guide.row(j).unwrap();
            for k in x.saturating_sub(radius)..=(x + radius).min(w - 1) {
                let d2 = j.abs_diff(y).pow(2) + k.abs_diff(x).pow(2);
                if let Some(s) = spatial.get(d2) {
                    let weight = s * weights[usize::from(center.abs_diff(refs[k]))];
                    sum += weight * f64::from(row[k]);
                    mass += weight;
                }
            }
        }
        *dst = (sum / mass).round() as u8;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sliding_moments_match_direct_averages_on_rectangles() {
        for radius in 0..=7 {
            let sample = |x: usize, y: usize| [(x * y + 3 * x + 7 * y) as f64];
            let actual = means(7, 5, radius, sample).unwrap();
            for (i, [value]) in actual.into_iter().enumerate() {
                let (x, y) = (i % 7, i / 7);
                let mut sum = 0.;
                let mut n = 0;
                for j in 0usize..5 {
                    for k in 0usize..7 {
                        if k.abs_diff(x) <= radius && j.abs_diff(y) <= radius {
                            sum += sample(k, j)[0];
                            n += 1;
                        }
                    }
                }
                assert_eq!(value, sum / f64::from(n));
            }
        }
    }

    #[test]
    fn constant_guide_is_two_clipped_box_passes() {
        let g = Image::zeros(3, 1, PixelFormat::Gray8).unwrap();
        let p = Image::from_vec(3, 1, PixelFormat::Gray8, vec![0, 120, 0]).unwrap();
        assert_eq!(
            filter(g.view(), p.view(), 1, 1.).unwrap().as_bytes(),
            [50, 53, 50]
        );
        assert_eq!(
            filter(g.view(), p.view(), usize::MAX, 1.)
                .unwrap()
                .as_bytes(),
            [40; 3]
        );
        assert_eq!(filter(g.view(), p.view(), 0, 1.).unwrap(), p);
        assert!(filter(g.view(), p.view(), 1, 0.).is_err());
        assert!(filter(g.view(), p.view().crop(0, 0, 1, 1).unwrap(), 1, 1.).is_err());
    }

    #[test]
    fn filters_ignore_padding_and_respect_guide_edges() {
        let g = ImageView::from_bytes(
            4,
            2,
            PixelFormat::Gray8,
            5,
            &[0, 0, 255, 255, 99, 0, 0, 255, 255],
        )
        .unwrap();
        let p = ImageView::from_bytes(
            4,
            2,
            PixelFormat::Gray8,
            5,
            &[8, 12, 88, 92, 255, 12, 8, 92, 88],
        )
        .unwrap();
        let expected = [10, 10, 90, 90, 10, 10, 90, 90];
        assert_eq!(filter(g, p, 1, 0.1).unwrap().as_bytes(), expected);
        assert_eq!(
            joint_bilateral(g, p, 2, 100., 1.).unwrap().as_bytes(),
            expected
        );
        assert_eq!(
            joint_bilateral(g, p, 0, 1., 1.).unwrap().as_bytes(),
            [8, 12, 88, 92, 12, 8, 92, 88]
        );
        assert!(joint_bilateral(g, p, 33, 1., 1.).is_err());
        assert!(joint_bilateral(g, p, 1, 1., f64::NAN).is_err());
    }
}
