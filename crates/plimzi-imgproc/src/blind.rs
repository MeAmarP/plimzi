//! Alternating Richardson–Lucy estimation with circular boundaries.
use crate::{filled, require_gray};
use plimzi_core::{ImageError, ImageView};

/// Row-major nonnegative estimates. The kernel sums to one and has
/// its origin at the center of the requested support.
pub struct Estimate {
    pub samples: Vec<f64>,
    pub kernel: Vec<f64>,
}

struct Model {
    width: usize,
    height: usize,
    columns: usize,
    rows: usize,
}
impl Model {
    // Index of the input sample contributing to output i through tap j.
    fn source(&self, i: usize, j: usize) -> usize {
        let x = (i % self.width + self.width + self.columns / 2 - j % self.columns) % self.width;
        let y = (i / self.width + self.height + self.rows / 2 - j / self.columns) % self.height;
        y * self.width + x
    }
    fn predict(&self, e: &Estimate, i: usize) -> f64 {
        e.kernel
            .iter()
            .enumerate()
            .map(|(j, &k)| k * e.samples[self.source(i, j)])
            .sum()
    }
}

/// Estimate a latent Gray8 plane and a spatially invariant blur of odd
/// support [columns, rows]. Starts with a uniform kernel and a positive
/// image estimate. Each iteration updates the image, then the kernel.
/// Cost is proportional to pixels × taps × iterations. Use small crops
/// and stop early to limit noise amplification. The solution is nonunique.
pub fn deconvolve(
    input: ImageView<'_>,
    [columns, rows]: [usize; 2],
    iterations: usize,
) -> Result<Estimate, ImageError> {
    require_gray(input)?;
    let (width, height) = (input.width(), input.height());
    if iterations == 0 || columns % 2 == 0 || rows % 2 == 0 || columns > width || rows > height {
        return Err(ImageError::InvalidParameter);
    }
    let model = Model {
        width,
        height,
        columns,
        rows,
    };
    let n = width * height;
    let taps = columns * rows;
    let observed = |i: usize| f64::from(input.row(i / width).unwrap()[i % width]);
    let mut e = Estimate {
        samples: filled(n, 0.)?,
        kernel: filled(taps, 1. / taps as f64)?,
    };
    let mass: f64 = (0..n).map(observed).sum();
    if mass == 0. {
        return Ok(e);
    }
    for (i, x) in e.samples.iter_mut().enumerate() {
        *x = observed(i).max(1e-6);
    }
    let mut correction = filled(n, 0.)?;
    let mut weights = filled(taps, 0.)?;
    for _ in 0..iterations {
        correction.fill(0.);
        for i in 0..n {
            let ratio = observed(i) / model.predict(&e, i).max(1e-12);
            for (j, &k) in e.kernel.iter().enumerate() {
                correction[model.source(i, j)] += k * ratio;
            }
        }
        for (x, &v) in e.samples.iter_mut().zip(&correction) {
            *x *= v;
        }
        weights.fill(0.);
        for i in 0..n {
            let ratio = observed(i) / model.predict(&e, i).max(1e-12);
            for (j, v) in weights.iter_mut().enumerate() {
                *v += e.samples[model.source(i, j)] * ratio;
            }
        }
        for (k, &v) in e.kernel.iter_mut().zip(&weights) {
            *k *= v;
        }
        let total = e.kernel.iter().sum::<f64>();
        if !total.is_finite() || total <= 0. {
            return Err(ImageError::InvalidParameter);
        }
        for k in &mut e.kernel {
            *k /= total;
        }
    }
    Ok(e)
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::PixelFormat::Gray8;
    #[test]
    fn learns_a_blurred_impulse_and_reduces_reprojection_error() {
        let data = [0, 0, 40, 120, 40, 0, 0];
        let input = ImageView::from_bytes(7, 1, Gray8, 7, &data).unwrap();
        let model = Model {
            width: 7,
            height: 1,
            columns: 3,
            rows: 1,
        };
        let error = |e: &Estimate| {
            data.iter()
                .enumerate()
                .map(|(i, &p)| (model.predict(e, i) - f64::from(p)).abs())
                .sum::<f64>()
        };
        let first = deconvolve(input, [3, 1], 1).unwrap();
        let last = deconvolve(input, [3, 1], 40).unwrap();
        assert!(error(&last) < error(&first) * 0.1);
        assert!(last.samples[3] > 180.);
        assert!((last.kernel[1] - 0.6).abs() < 0.05);
        assert!((last.kernel.iter().sum::<f64>() - 1.).abs() < 1e-10);
    }
    #[test]
    fn preserves_constant_images_and_validates_support() {
        for v in [0, 123] {
            let pixels = [v; 12];
            let image = ImageView::from_bytes(3, 3, Gray8, 4, &pixels).unwrap();
            let result = deconvolve(image, [3, 3], 3).unwrap();
            assert!(
                result
                    .samples
                    .iter()
                    .all(|x| (x - f64::from(v)).abs() < 1e-9)
            );
            assert!(deconvolve(image, [2, 1], 1).is_err());
            assert!(deconvolve(image, [5, 3], 1).is_err());
            assert!(deconvolve(image, [1, 1], 0).is_err());
        }
    }
}
