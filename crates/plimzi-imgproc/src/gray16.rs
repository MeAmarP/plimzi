//! High precision processing for monochrome u16 sensor data.
use crate::filled;
use plimzi_core::{Image, ImageError, PixelFormat};

/// Borrowed gray plane. Stride counts samples, including row padding.
#[derive(Clone, Copy)]
pub struct Gray16<'a> {
    data: &'a [u16],
    width: usize,
    height: usize,
    stride: usize,
}

impl<'a> Gray16<'a> {
    pub fn new(
        data: &'a [u16],
        width: usize,
        height: usize,
        stride: usize,
    ) -> Result<Self, ImageError> {
        if width == 0 || height == 0 {
            return Err(ImageError::EmptyDimensions);
        }
        if stride < width {
            return Err(ImageError::InvalidStride);
        }
        let len = (height - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(width))
            .ok_or(ImageError::LayoutOverflow)?;
        if len > data.len() {
            return Err(ImageError::InvalidBufferLength);
        }
        Ok(Self {
            data,
            width,
            height,
            stride,
        })
    }
    fn pixels(self) -> impl Iterator<Item = u16> + 'a {
        self.data
            .chunks(self.stride)
            .take(self.height)
            .flat_map(move |r| r[..self.width].iter().copied())
    }
    /// Write a packed floating-point channel directly into a model input.
    /// Map black through white to 0 through 1 and clip outliers. Use the
    /// same calibration across frames when detecting temporal differences.
    pub fn normalize_into(self, dst: &mut [f32], black: u16, white: u16) -> Result<(), ImageError> {
        if dst.len() != self.width * self.height {
            return Err(ImageError::InvalidBufferLength);
        }
        if black >= white {
            return Err(ImageError::InvalidParameter);
        }
        let range = f32::from(white - black);
        for (v, x) in dst.iter_mut().zip(self.pixels()) {
            *v = f32::from(x.clamp(black, white) - black) / range;
        }
        Ok(())
    }

    /// Count all 65,536 possible gray levels.
    pub fn histogram(self) -> Result<Vec<usize>, ImageError> {
        let mut bins = filled(65536, 0)?;
        for v in self.pixels() {
            bins[usize::from(v)] += 1;
        }
        Ok(bins)
    }
    /// Maximize between-class variance. Return the lowest maximizing
    /// cutoff, or the sole occupied level for a constant plane.
    pub fn otsu(self) -> Result<u16, ImageError> {
        let hist = self.histogram()?;
        let sum = self.pixels().map(f64::from).sum::<f64>();
        let total = self.width * self.height;
        let (mut count, mut partial, mut peak, mut cut) = (0, 0., -1., 0);
        for (i, n) in hist.into_iter().enumerate() {
            if n == 0 {
                continue;
            }
            count += n;
            if count == total {
                if peak < 0. {
                    cut = i;
                }
                break;
            }
            partial += i as f64 * n as f64;
            let value = (total as f64 * partial - count as f64 * sum).powi(2)
                / (count as f64 * (total - count) as f64);
            if value > peak {
                peak = value;
                cut = i;
            }
        }
        Ok(cut as u16)
    }
    /// Return a Gray8 mask with 255 for samples strictly above cutoff.
    pub fn threshold(self, cutoff: u16) -> Result<Image, ImageError> {
        let mut out = Image::zeros(self.width, self.height, PixelFormat::Gray8)?;
        for (p, v) in out.as_bytes_mut().iter_mut().zip(self.pixels()) {
            *p = if v > cutoff { 255 } else { 0 };
        }
        Ok(out)
    }
    /// CDF equalization over the full range. Preserve constants.
    /// The result is packed, with no row padding.
    pub fn equalize(self) -> Result<Vec<u16>, ImageError> {
        let mut table = self.histogram()?;
        let first = table.iter().copied().find(|&n| n > 0).unwrap();
        let range = (self.width * self.height - first) as u128;
        let mut sum = 0usize;
        for (i, n) in table.iter_mut().enumerate() {
            sum += *n;
            *n = (sum.saturating_sub(first) as u128 * 65535 + range / 2)
                .checked_div(range)
                .unwrap_or(i as u128) as usize;
        }
        let mut out = filled(self.width * self.height, 0)?;
        for (v, x) in out.iter_mut().zip(self.pixels()) {
            *v = table[usize::from(x)] as u16;
        }
        Ok(out)
    }
    fn stencil<T: Copy>(self, init: T, f: impl Fn([i32; 9]) -> T) -> Result<Vec<T>, ImageError> {
        let mut out = filled(self.width * self.height, init)?;
        for (i, v) in out.iter_mut().enumerate() {
            let (x, y) = (i % self.width, i / self.width);
            *v = f(std::array::from_fn(|j| {
                let u = (x + j % 3).saturating_sub(1).min(self.width - 1);
                let r = (y + j / 3).saturating_sub(1).min(self.height - 1);
                i32::from(self.data[r * self.stride + u])
            }));
        }
        Ok(out)
    }
    /// Replicated 3×3 binomial smoothing, rounded once. Packed result.
    pub fn smooth(self) -> Result<Vec<u16>, ImageError> {
        self.stencil(0, |[a, b, c, d, e, f, g, h, i]| {
            ((a + c + g + i + 2 * (b + d + f + h) + 4 * e + 8) / 16) as u16
        })
    }
    /// Unscaled signed (dx, dy) with replicated borders in raster order.
    pub fn sobel(self) -> Result<Vec<(i32, i32)>, ImageError> {
        self.stencil((0, 0), |[a, b, c, d, _, f, g, h, i]| {
            (c + i - a - g + 2 * (f - d), g + i - a - c + 2 * (h - b))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn separates_low_bits_and_skips_padding() {
        let v = Gray16::new(&[256, 257, 65535, 256, 257], 2, 2, 3).unwrap();
        assert_eq!(v.otsu().unwrap(), 256);
        assert_eq!(v.histogram().unwrap()[65535], 0);
        assert_eq!(v.equalize().unwrap(), [0, 65535, 0, 65535]);
        assert_eq!(v.threshold(256).unwrap().as_bytes(), [0, 255, 0, 255]);
    }
    #[test]
    fn retains_full_gradient_range_and_constant_intensity() {
        let v = Gray16::new(&[0, 0, 65535], 3, 1, 3).unwrap();
        assert_eq!(v.sobel().unwrap()[1], (262140, 0));
        assert_eq!(v.smooth().unwrap(), [0, 16384, 49151]);
        let c = Gray16::new(&[65535], 1, 1, 1).unwrap();
        assert_eq!(c.equalize().unwrap(), [65535]);
        assert_eq!(c.otsu().unwrap(), 65535);
        assert!(Gray16::new(&[], 1, 1, 0).is_err());
        assert!(Gray16::new(&[], 2, 2, usize::MAX).is_err());
        assert!(Gray16::new(&[0; 4], 2, 2, 3).is_err());
    }
}
