//! Scalar Gray8 analysis and trimap refinement.
use super::gray;
use plimzi_core::{Image, ImageError, ImageView, PixelFormat};
use plimzi_imgproc::box_blur_3x3;

fn buffer<T: Clone>(len: usize, value: T) -> Result<Vec<T>, ImageError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| ImageError::AllocationFailed)?;
    values.resize(len, value);
    Ok(values)
}

/// Absolute difference between the blurred intensity and the global input
/// mean. Scales the strongest response to 255. Uniform inputs return zero.
pub fn saliency(input: ImageView<'_>) -> Result<Image, ImageError> {
    gray(input)?;
    let mean = plimzi_core::statistics(input, None)?.unwrap().mean();
    let mut image = box_blur_3x3(input)?;
    let contrast = |v: u8| (f64::from(v) - mean).abs();
    let peak = image
        .as_bytes()
        .iter()
        .copied()
        .map(contrast)
        .fold(0., f64::max);
    if peak > 0. {
        for v in image.as_bytes_mut() {
            *v = (255. * contrast(*v) / peak).round() as u8;
        }
    } else {
        image.as_bytes_mut().fill(0);
    }
    Ok(image)
}

/// Fuzzy smoothing in a clipped 3×3 window. A neighbor receives triangular
/// membership max(0, tolerance - absolute intensity difference).
pub fn fuzzy_smooth(input: ImageView<'_>, tolerance: u8) -> Result<Image, ImageError> {
    gray(input)?;
    if tolerance == 0 {
        return Err(ImageError::InvalidParameter);
    }
    let (w, h) = (input.width(), input.height());
    let mut out = Image::zeros(w, h, PixelFormat::Gray8)?;
    for (i, value) in out.as_bytes_mut().iter_mut().enumerate() {
        let (x, y) = (i % w, i / w);
        let center = input.row(y).unwrap()[x];
        let (mut sum, mut weights) = (0u32, 0u32);
        for j in y.saturating_sub(1)..=(y + 1).min(h - 1) {
            for &v in &input.row(j).unwrap()[x.saturating_sub(1)..=(x + 1).min(w - 1)] {
                let weight = u32::from(tolerance.saturating_sub(center.abs_diff(v)));
                sum += weight * u32::from(v);
                weights += weight;
            }
        }
        *value = ((sum + weights / 2) / weights) as u8;
    }
    Ok(out)
}

/// Center-surround contrast and temporal change with per-pixel adaptation.
/// The first temporal map is zero. Use a fresh instance for a new stream.
pub struct Retina {
    rate: f32,
    history: Option<(usize, usize, Vec<f32>)>,
}
impl Retina {
    /// The adaptation rate must be in (0, 1].
    pub fn new(rate: f32) -> Result<Self, ImageError> {
        if !(rate > 0. && rate <= 1.) {
            return Err(ImageError::InvalidParameter);
        }
        Ok(Self {
            rate,
            history: None,
        })
    }
    /// Returns (spatial, temporal) in Gray8. Spatial zero contrast is 128.
    pub fn process(&mut self, frame: ImageView<'_>) -> Result<(Image, Image), ImageError> {
        gray(frame)?;
        let (w, h) = (frame.width(), frame.height());
        if self
            .history
            .as_ref()
            .is_some_and(|(a, b, _)| (*a, *b) != (w, h))
        {
            return Err(ImageError::ShapeMismatch);
        }
        let mut spatial = box_blur_3x3(frame)?;
        let mut temporal = Image::zeros(w, h, PixelFormat::Gray8)?;
        if self.history.is_none() {
            self.history = Some((w, h, buffer(w * h, f32::NAN)?));
        }
        let (_, _, history) = self.history.as_mut().unwrap();
        for (i, previous) in history.iter_mut().enumerate() {
            let value = frame.row(i / w).unwrap()[i % w];
            let surround = &mut spatial.as_bytes_mut()[i];
            *surround = (128 + i16::from(value) - i16::from(*surround)).clamp(0, 255) as u8;
            let v = f32::from(value);
            if previous.is_nan() {
                *previous = v;
            }
            let delta = v - *previous;
            temporal.as_bytes_mut()[i] = delta.abs().round() as u8;
            *previous += self.rate * delta;
        }
        Ok((spatial, temporal))
    }
}

/// Refines a Gray8 trimap (0 background, 128 unknown, 255 foreground)
/// using a fixed number of four-neighbor weighted Jacobi iterations.
/// Intensity differences in the Gray8 guide weaken diffusion across edges.
/// Known pixels remain exact. Both seed classes are required for unknowns.
pub fn matte(
    guide: ImageView<'_>,
    trimap: ImageView<'_>,
    iterations: usize,
    range: f64,
) -> Result<Image, ImageError> {
    gray(guide)?;
    gray(trimap)?;
    let (w, h) = (guide.width(), guide.height());
    if (w, h) != (trimap.width(), trimap.height()) {
        return Err(ImageError::ShapeMismatch);
    }
    if iterations == 0 || !range.is_finite() || range < 1. {
        return Err(ImageError::InvalidParameter);
    }
    let bins = plimzi_imgproc::histogram(trimap)?;
    if bins[0] + bins[128] + bins[255] != w * h || bins[128] > 0 && (bins[0] == 0 || bins[255] == 0)
    {
        return Err(ImageError::InvalidParameter);
    }
    let mut out = Image::zeros(w, h, PixelFormat::Gray8)?;
    out.view_mut().copy_from(trimap)?;
    if bins[128] == 0 {
        return Ok(out);
    }
    let mut current = buffer(w * h, 0.)?;
    for (a, &v) in current.iter_mut().zip(out.as_bytes()) {
        *a = if v == 128 { 127.5 } else { f64::from(v) };
    }
    let mut next = buffer(w * h, 0.)?;
    for _ in 0..iterations {
        for (i, a) in next.iter_mut().enumerate() {
            if out.as_bytes()[i] != 128 {
                *a = current[i];
                continue;
            }
            let (x, y) = (i % w, i / w);
            let v = guide.row(y).unwrap()[x];
            let (mut sum, mut weights) = (0., 0.);
            for (u, t) in [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ] {
                if u >= w || t >= h {
                    continue;
                }
                let diff = v.abs_diff(guide.row(t).unwrap()[u]);
                let weight = 1. / (1. + (f64::from(diff) / range).powi(2));
                sum += current[t * w + u] * weight;
                weights += weight;
            }
            *a = sum / weights;
        }
        std::mem::swap(&mut current, &mut next);
    }
    for (dst, v) in out.as_bytes_mut().iter_mut().zip(current) {
        *dst = v.round() as u8;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(data: &[u8]) -> ImageView<'_> {
        ImageView::from_bytes(data.len(), 1, PixelFormat::Gray8, data.len(), data).unwrap()
    }
    #[test]
    fn preserves_seeds_and_respects_guide_edges() {
        let mask = row(&[0, 128, 128, 255]);
        let a = matte(row(&[0; 4]), mask, 12, 10.).unwrap();
        assert_eq!(a.as_bytes(), [0, 85, 170, 255]);
        let b = matte(row(&[0, 0, 255, 255]), mask, 12, 10.).unwrap();
        assert_eq!(b.as_bytes(), [0, 0, 255, 255]);
        assert!(matte(mask, row(&[0, 1, 2, 255]), 1, 10.).is_err());
        assert!(matte(mask, row(&[128; 4]), 1, 10.).is_err());
    }
    #[test]
    fn smooths_within_a_region_and_finds_a_bright_patch() {
        assert_eq!(
            fuzzy_smooth(row(&[0, 10, 255]), 20).unwrap().as_bytes(),
            [3, 7, 255]
        );
        assert!(fuzzy_smooth(row(&[1]), 0).is_err());
        assert_eq!(saliency(row(&[10; 5])).unwrap().as_bytes(), [0; 5]);
        let map = saliency(row(&[0, 0, 0, 255, 255, 255, 0, 0, 0])).unwrap();
        assert_eq!(map.as_bytes()[4], 255);
        assert!(map.as_bytes()[0] < 255);
    }
    #[test]
    fn adapts_without_mutating_state_on_shape_error() {
        let mut retina = Retina::new(0.5).unwrap();
        let (s, t) = retina.process(row(&[10])).unwrap();
        assert_eq!((s.as_bytes()[0], t.as_bytes()[0]), (128, 0));
        assert!(retina.process(row(&[10, 10])).is_err());
        for expected in [100, 50, 25] {
            assert_eq!(
                retina.process(row(&[110])).unwrap().1.as_bytes(),
                [expected]
            );
        }
    }
}
