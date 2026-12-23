//! Two-dimensional Fourier analysis and linear restoration.
use crate::{filled, require_gray};
use plimzi_core::{Image, ImageError, ImageView, PixelFormat, numeric::fft};

/// Separable 2D FFT of a packed complex plane, DC in the first bin.
/// Both dimensions must be powers of two. The inverse divides by pixel count.
pub fn fft2(data: &mut [(f64, f64)], width: usize, inverse: bool) -> Result<(), ImageError> {
    if !width.is_power_of_two()
        || data.len() % width != 0
        || !(data.len() / width).is_power_of_two()
    {
        return Err(ImageError::InvalidParameter);
    }
    let mut col = filled(data.len() / width, (0., 0.))?;
    for row in data.chunks_exact_mut(width) {
        fft(row, inverse)?;
    }
    for x in 0..width {
        for (v, &p) in col.iter_mut().zip(data[x..].iter().step_by(width)) {
            *v = p;
        }
        fft(&mut col, inverse)?;
        for (v, &p) in data[x..].iter_mut().step_by(width).zip(&col) {
            *v = p;
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub enum Response {
    Ideal,
    Gaussian,
    Butterworth(u8),
}

#[derive(Clone, Copy, Debug)]
pub enum Pass {
    Low,
    High,
    Band { upper: f64 },
    Reject { upper: f64 },
}

/// Zero-padded Gray8 spectrum. Filtering is circular on the padded plane.
pub struct Spectrum {
    data: Vec<(f64, f64)>,
    width: usize,
    original: [usize; 2],
}

impl Spectrum {
    /// Pad the right and bottom to the next powers of two.
    pub fn forward(input: ImageView<'_>) -> Result<Self, ImageError> {
        Self::map_input(input, f64::from)
    }

    fn map_input(input: ImageView<'_>, value: impl Fn(u8) -> f64) -> Result<Self, ImageError> {
        require_gray(input)?;
        let w = input
            .width()
            .checked_next_power_of_two()
            .ok_or(ImageError::LayoutOverflow)?;
        let h = input
            .height()
            .checked_next_power_of_two()
            .ok_or(ImageError::LayoutOverflow)?;
        let mut data = filled(
            w.checked_mul(h).ok_or(ImageError::LayoutOverflow)?,
            (0., 0.),
        )?;
        for y in 0..input.height() {
            for (dst, &p) in data[y * w..].iter_mut().zip(input.row(y).unwrap()) {
                dst.0 = value(p);
            }
        }
        fft2(&mut data, w, false)?;
        Ok(Self {
            data,
            width: w,
            original: [input.width(), input.height()],
        })
    }

    pub fn shape(&self) -> [usize; 2] {
        [self.width, self.data.len() / self.width]
    }
    pub fn coefficients(&self) -> &[(f64, f64)] {
        &self.data
    }

    /// Center DC and normalize log(1 + magnitude) to Gray8.
    pub fn magnitude(&self) -> Result<Image, ImageError> {
        let [w, h] = self.shape();
        let mut out = Image::zeros(w, h, PixelFormat::Gray8)?;
        let peak = self
            .data
            .iter()
            .map(|&(r, i)| r.hypot(i))
            .fold(0., f64::max)
            .ln_1p();
        if peak > 0. {
            for (i, &(re, im)) in self.data.iter().enumerate() {
                let x = (i % w + w / 2) % w;
                let y = (i / w + h / 2) % h;
                out.as_bytes_mut()[y * w + x] = (255. * re.hypot(im).ln_1p() / peak).round() as u8;
            }
        }
        Ok(out)
    }

    /// Cutoffs are radial cycles per pixel. Bands use the difference
    /// between the two low-pass responses. High and reject are complements.
    pub fn filter(
        &mut self,
        pass: Pass,
        response: Response,
        cutoff: f64,
    ) -> Result<(), ImageError> {
        if !cutoff.is_finite()
            || cutoff <= 0.
            || matches!(response, Response::Butterworth(0))
            || matches!(pass, Pass::Band{upper}|Pass::Reject{upper} if !upper.is_finite() || upper<=cutoff)
        {
            return Err(ImageError::InvalidParameter);
        }
        let [w, h] = self.shape();
        for (i, (re, im)) in self.data.iter_mut().enumerate() {
            let (x, y) = (i % w, i / w);
            let d = (x.min(w - x) as f64 / w as f64).hypot(y.min(h - y) as f64 / h as f64);
            let low = |c: f64| match response {
                Response::Ideal => f64::from(d <= c),
                Response::Gaussian => (-0.5 * (d / c).powi(2)).exp(),
                Response::Butterworth(n) => 1. / (1. + (d / c).powi(2 * i32::from(n))),
            };
            let gain = match pass {
                Pass::Low => low(cutoff),
                Pass::High => 1. - low(cutoff),
                Pass::Band { upper } => low(upper) - low(cutoff),
                Pass::Reject { upper } => 1. - (low(upper) - low(cutoff)),
            };
            *re *= gain;
            *im *= gain;
        }
        Ok(())
    }

    /// Reject a periodic pattern and its conjugate using paired Gaussian
    /// notches. Center coordinates are signed cycles per pixel in −0.5..=0.5.
    /// Distances wrap across the Nyquist boundary. A broad sigma also
    /// attenuates nearby frequencies, including DC if close to the origin.
    pub fn notch_reject(&mut self, [cx, cy]: [f64; 2], sigma: f64) -> Result<(), ImageError> {
        let valid = -0.5..=0.5;
        if !valid.contains(&cx) || !valid.contains(&cy) || !sigma.is_finite() || sigma <= 0. {
            return Err(ImageError::InvalidParameter);
        }
        let [w, h] = self.shape();
        let wrap = |d: f64| d - d.round();
        let coincident = wrap(2. * cx) == 0. && wrap(2. * cy) == 0.;
        for (i, (r, j)) in self.data.iter_mut().enumerate() {
            let x = wrap((i % w) as f64 / w as f64);
            let y = wrap((i / w) as f64 / h as f64);
            let reject = |sign: f64| {
                let distance = wrap(x - sign * cx).hypot(wrap(y - sign * cy));
                -(-0.5 * (distance / sigma).powi(2)).exp_m1()
            };
            let gain = if coincident {
                reject(1.)
            } else {
                reject(1.) * reject(-1.)
            };
            *r *= gain;
            *j *= gain;
        }
        Ok(())
    }

    /// Restore a known point spread function using conjugate(H) / (|H|² + K).
    /// Supply an odd, centered, nonnegative kernel in row-major order.
    /// Its sum is normalized to one. K is the noise-to-signal power ratio.
    /// With K=0, exact zero bins are discarded. Small nonzero bins may amplify noise.
    pub fn wiener(&mut self, kernel: &[f64], columns: usize, k: f64) -> Result<(), ImageError> {
        let [w, h] = self.shape();
        let sum = kernel.iter().sum::<f64>();
        if columns % 2 == 0
            || kernel.len() % columns != 0
            || (kernel.len() / columns) % 2 == 0
            || columns > w
            || kernel.len() / columns > h
            || !k.is_finite()
            || k < 0.
            || !sum.is_finite()
            || sum <= 0.
            || kernel.iter().any(|&x| x < 0.)
        {
            return Err(ImageError::InvalidParameter);
        }
        let rows = kernel.len() / columns;
        let mut psf = filled(w * h, (0., 0.))?;
        for (i, &v) in kernel.iter().enumerate() {
            let x = (i % columns + w - columns / 2) % w;
            let y = (i / columns + h - rows / 2) % h;
            psf[y * w + x].0 = v / sum;
        }
        fft2(&mut psf, w, false)?;
        for (&(r, i), p) in self.data.iter().zip(&mut psf) {
            let (a, b) = *p;
            let denom = a * a + b * b + k;
            *p = if denom == 0. {
                (0., 0.)
            } else {
                ((r * a + i * b) / denom, (i * a - r * b) / denom)
            };
            if !p.0.is_finite() || !p.1.is_finite() {
                return Err(ImageError::InvalidParameter);
            }
        }
        self.data = psf;
        Ok(())
    }

    /// Invert and crop, retaining signed samples for high-pass processing.
    pub fn inverse(mut self) -> Result<Vec<f64>, ImageError> {
        fft2(&mut self.data, self.width, true)?;
        let [w, h] = self.original;
        let mut out = filled(w * h, 0.)?;
        for (row, src) in out
            .chunks_exact_mut(w)
            .zip(self.data.chunks_exact(self.width))
        {
            for (v, &(r, _)) in row.iter_mut().zip(src) {
                *v = r;
            }
        }
        Ok(out)
    }

    /// Invert, crop, round to nearest and saturate to Gray8.
    pub fn image(self) -> Result<Image, ImageError> {
        let [w, h] = self.original;
        let mut out = Image::zeros(w, h, PixelFormat::Gray8)?;
        for (p, v) in out.as_bytes_mut().iter_mut().zip(self.inverse()?) {
            *p = v.round() as u8;
        }
        Ok(out)
    }
}

/// Homomorphic enhancement. Transform log(1 + intensity), blend Gaussian
/// low- and high-pass gains, then exponentiate and saturate to Gray8.
/// The cutoff is in cycles per pixel. Gains must be finite and nonnegative.
/// Reduce the low gain to compress illumination and raise the high gain
/// to emphasize fine reflectance changes. Zero padding can affect borders.
pub fn homomorphic(
    input: ImageView<'_>,
    cutoff: f64,
    low: f64,
    high: f64,
) -> Result<Image, ImageError> {
    if [low, high].iter().any(|&v| !v.is_finite() || v < 0.) || !cutoff.is_finite() || cutoff <= 0.
    {
        return Err(ImageError::InvalidParameter);
    }
    let mut spectrum = Spectrum::map_input(input, |p| f64::from(p).ln_1p())?;
    let [w, h] = spectrum.shape();
    for (i, (r, j)) in spectrum.data.iter_mut().enumerate() {
        let (x, y) = (i % w, i / w);
        let d = (x.min(w - x) as f64 / w as f64).hypot(y.min(h - y) as f64 / h as f64);
        let smooth = (-0.5 * (d / cutoff).powi(2)).exp();
        let gain = low * smooth + high * (1. - smooth);
        *r *= gain;
        *j *= gain;
    }
    let mut output = Image::zeros(input.width(), input.height(), input.format())?;
    for (dst, x) in output.as_bytes_mut().iter_mut().zip(spectrum.inverse()?) {
        if !x.is_finite() {
            return Err(ImageError::InvalidParameter);
        }
        *dst = x.exp_m1().round() as u8;
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use PixelFormat::Gray8;
    #[test]
    fn separates_nyquist_and_dc_with_signed_residuals() {
        let v = ImageView::from_bytes(4, 2, Gray8, 4, &[0, 200, 0, 200, 0, 200, 0, 200]).unwrap();
        let mut low = Spectrum::forward(v).unwrap();
        assert_eq!(low.coefficients()[0], (800., 0.));
        assert_eq!(low.magnitude().unwrap().as_bytes()[6], 255);
        low.filter(Pass::Low, Response::Ideal, 0.25).unwrap();
        assert_eq!(low.image().unwrap().as_bytes(), [100; 8]);
        let mut high = Spectrum::forward(v).unwrap();
        high.filter(Pass::High, Response::Ideal, 0.25).unwrap();
        assert_eq!(
            high.inverse().unwrap(),
            [-100., 100., -100., 100., -100., 100., -100., 100.]
        );
    }
    #[test]
    fn round_trips_rectangles_and_inverts_a_known_circular_shift() {
        let v = ImageView::from_bytes(3, 2, Gray8, 4, &[7, 4, 3, 99, 8, 3, 7]).unwrap();
        let mut net = Spectrum::forward(v).unwrap();
        assert_eq!(net.shape(), [4, 2]);
        assert!(
            net.filter(Pass::Low, Response::Butterworth(0), 0.1)
                .is_err()
        );
        assert_eq!(net.image().unwrap().as_bytes(), [7, 4, 3, 8, 3, 7]);
        let v = ImageView::from_bytes(4, 1, Gray8, 4, &[4, 1, 2, 3]).unwrap();
        let mut net = Spectrum::forward(v).unwrap();
        assert!(net.wiener(&[0.], 1, 0.).is_err());
        net.wiener(&[0., 0., 1.], 3, 0.).unwrap();
        assert_eq!(net.image().unwrap().as_bytes(), [1, 2, 3, 4]);
        assert!(fft2(&mut [(0., 0.); 6], 2, false).is_err());
    }

    #[test]
    fn paired_notches_remove_columns_and_retain_row_variation() {
        let data = [
            140, 120, 100, 120, 120, 100, 80, 100, 100, 80, 60, 80, 120, 100, 80, 100,
        ];
        let v = ImageView::from_bytes(4, 4, Gray8, 4, &data).unwrap();
        let mut s = Spectrum::forward(v).unwrap();
        assert!(s.notch_reject([0., 0.6], 0.02).is_err());
        assert!(s.notch_reject([0., 0.25], 0.).is_err());
        s.notch_reject([0.25, 0.], 0.02).unwrap();
        for index in [1, 3] {
            assert_eq!(s.coefficients()[index], (0., 0.));
        }
        assert_eq!(
            s.image().unwrap().as_bytes(),
            [
                120, 120, 120, 120, 100, 100, 100, 100, 80, 80, 80, 80, 100, 100, 100, 100
            ]
        );
    }
    #[test]
    fn homomorphic_identity_and_constant_brightness() {
        let data = [0, 30, 255, 99, 98, 16, 233];
        let v = ImageView::from_bytes(3, 2, Gray8, 4, &data).unwrap();
        assert_eq!(
            homomorphic(v, 0.1, 1., 1.).unwrap().as_bytes(),
            [0, 30, 255, 98, 16, 233]
        );
        let flat = ImageView::from_bytes(2, 2, Gray8, 2, &[99; 4]).unwrap();
        assert_eq!(homomorphic(flat, 0.1, 0.5, 1.5).unwrap().as_bytes(), [9; 4]);
        assert!(homomorphic(v, 0., 1., 1.).is_err());
        assert!(homomorphic(v, 0.1, -1., 1.).is_err());
    }
}
