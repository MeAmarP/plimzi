//! Parallel-beam projections of Gray8 images and filtered backprojection.
use crate::{filled, require_gray};
use plimzi_core::{ImageError, ImageView, numeric::fft};
use std::f64::consts::PI;

/// Packed projections in angle-major order. The detector has unit spacing
/// and its central sample coincides with the image center.
pub struct Sinogram {
    width: usize,
    height: usize,
    bins: usize,
    data: Vec<f64>,
}

impl Sinogram {
    pub fn bins(&self) -> usize {
        self.bins
    }

    pub fn samples(&self) -> &[f64] {
        &self.data
    }

    /// Apply the transpose of the discrete projector, without normalization.
    pub fn backproject(&self) -> Result<Vec<f64>, ImageError> {
        self.reconstruct(false)
    }

    /// Filter each zero-padded projection with the ramp |frequency| and
    /// integrate over angle. Output is signed, row-major, in input gray units.
    pub fn filtered_backproject(&self) -> Result<Vec<f64>, ImageError> {
        self.reconstruct(true)
    }

    fn reconstruct(&self, ramp: bool) -> Result<Vec<f64>, ImageError> {
        let mut result = filled(self.width * self.height, 0.)?;
        let count = self.data.len() / self.bins;
        let n = self
            .bins
            .checked_mul(2)
            .and_then(usize::checked_next_power_of_two)
            .ok_or(ImageError::LayoutOverflow)?;
        let mut buffer = filled(if ramp { n } else { 0 }, (0., 0.))?;
        for (a, row) in self.data.chunks_exact(self.bins).enumerate() {
            if ramp {
                buffer.fill((0., 0.));
                for (b, &x) in buffer.iter_mut().zip(row) {
                    b.0 = x;
                }
                fft(&mut buffer, false)?;
                for (k, (r, i)) in buffer.iter_mut().enumerate() {
                    let gain = k.min(n - k) as f64 / n as f64 * PI / count as f64;
                    *r *= gain;
                    *i *= gain;
                }
                fft(&mut buffer, true)?;
            }
            let sample = |i: usize| if ramp { buffer[i].0 } else { row[i] };
            let project = projector(self.width, self.height, self.bins, a, count);
            for (i, p) in result.iter_mut().enumerate() {
                let (k, t) = project(i % self.width, i / self.width);
                *p += (1. - t) * sample(k) + t * sample(k + 1);
            }
        }
        Ok(result)
    }
}

// Share weights so the unfiltered backprojection is exactly the adjoint.
fn projector(
    w: usize,
    h: usize,
    bins: usize,
    a: usize,
    count: usize,
) -> impl Fn(usize, usize) -> (usize, f64) {
    let (sin, cos) = (PI * a as f64 / count as f64).sin_cos();
    move |x, y| {
        let dx = x as f64 - (w - 1) as f64 / 2.;
        let dy = y as f64 - (h - 1) as f64 / 2.;
        let d = (bins / 2) as f64 + dx * cos + dy * sin;
        (d as usize, d.fract())
    }
}

/// Pixel-driven Radon transform. Sample equally spaced angles over [0, π),
/// measured from positive x toward positive image y. Each pixel contributes
/// to two neighboring detector bins by linear interpolation. Work scales as
/// pixels times angles, so start with a small crop.
pub fn radon(input: ImageView<'_>, angles: usize) -> Result<Sinogram, ImageError> {
    require_gray(input)?;
    if angles == 0 {
        return Err(ImageError::InvalidParameter);
    }
    let (width, height) = (input.width(), input.height());
    let radius = (((width - 1) as f64).hypot((height - 1) as f64) / 2.).ceil() as usize;
    // Guard bins on both ends allow interpolation at the extreme corners.
    let bins = radius
        .checked_mul(2)
        .and_then(|n| n.checked_add(3))
        .ok_or(ImageError::LayoutOverflow)?;
    let mut data = filled(
        bins.checked_mul(angles).ok_or(ImageError::LayoutOverflow)?,
        0.,
    )?;
    for (a, row) in data.chunks_exact_mut(bins).enumerate() {
        let project = projector(width, height, bins, a, angles);
        for y in 0..height {
            for (x, &val) in input.row(y).unwrap().iter().enumerate() {
                let (k, t) = project(x, y);
                row[k] += (1. - t) * f64::from(val);
                row[k + 1] += t * f64::from(val);
            }
        }
    }
    Ok(Sinogram {
        width,
        height,
        bins,
        data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::PixelFormat::Gray8;
    #[test]
    fn projects_axes_preserves_mass_and_has_an_adjoint() {
        let data = [1, 2, 3, 99, 4, 5, 6, 99, 7, 8, 9];
        let image = ImageView::from_bytes(3, 3, Gray8, 4, &data).unwrap();
        assert!(radon(image, 0).is_err());
        assert!(radon(image, usize::MAX).is_err());
        let s = radon(image, 32).unwrap();
        let rows = s.samples().chunks_exact(s.bins());
        assert_eq!(&rows.clone().next().unwrap()[2..5], &[12., 15., 18.]);
        for (&v, expected) in rows.clone().nth(16).unwrap()[2..5]
            .iter()
            .zip([6., 15., 24.])
        {
            assert!((v - expected).abs() < 1e-12);
        }
        for row in rows {
            assert!((row.iter().sum::<f64>() - 45.).abs() < 1e-10);
        }
        let squared = s.samples().iter().map(|x| x * x).sum::<f64>();
        let inner = s
            .backproject()
            .unwrap()
            .iter()
            .zip(1..=9)
            .map(|(x, v)| x * f64::from(v))
            .sum::<f64>();
        assert!((squared - inner).abs() < 1e-9);
    }
    #[test]
    fn recovers_a_bright_disk_on_dark_background() {
        let disk: [u8; 33 * 33] = std::array::from_fn(|i| {
            if (i % 33).abs_diff(16).pow(2) + (i / 33).abs_diff(16).pow(2) <= 81 {
                200
            } else {
                0
            }
        });
        let v = ImageView::from_bytes(33, 33, Gray8, 33, &disk).unwrap();
        let output = radon(v, 90).unwrap().filtered_backproject().unwrap();
        let mae = output
            .iter()
            .zip(disk)
            .map(|(x, v)| (x - f64::from(v)).abs())
            .sum::<f64>()
            / disk.len() as f64;
        assert!(mae < 10., "{mae}");
    }
}
