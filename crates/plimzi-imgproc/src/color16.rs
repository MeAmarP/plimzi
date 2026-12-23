//! Interleaved RGB16 and straight RGBA16. Conversions ignore alpha.
use crate::filled;
use plimzi_core::{Image, ImageError, PixelFormat};

#[derive(Clone, Copy)]
pub struct Color16<'a> {
    data: &'a [u16],
    width: usize,
    height: usize,
    channels: usize,
    stride: usize,
}

impl<'a> Color16<'a> {
    /// Stride counts u16 samples, including padding. Final padding is optional.
    pub fn new(
        data: &'a [u16],
        width: usize,
        height: usize,
        channels: usize,
        stride: usize,
    ) -> Result<Self, ImageError> {
        if width == 0 || height == 0 {
            return Err(ImageError::EmptyDimensions);
        }
        if !matches!(channels, 3 | 4) {
            return Err(ImageError::InvalidParameter);
        }
        let row = width
            .checked_mul(channels)
            .ok_or(ImageError::LayoutOverflow)?;
        if stride < row {
            return Err(ImageError::InvalidStride);
        }
        let len = (height - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(row))
            .ok_or(ImageError::LayoutOverflow)?;
        if data.len() < len {
            return Err(ImageError::InvalidBufferLength);
        }
        Ok(Self {
            data,
            width,
            height,
            channels,
            stride,
        })
    }
    fn pixels(self) -> impl Iterator<Item = &'a [u16]> {
        self.data
            .chunks(self.stride)
            .take(self.height)
            .flat_map(move |row| row[..self.width * self.channels].chunks_exact(self.channels))
    }
    /// Packed luma using rounded 0.299 R + 0.587 G + 0.114 B.
    pub fn to_gray16(self) -> Result<Vec<u16>, ImageError> {
        let mut out = filled(self.width * self.height, 0)?;
        for (y, p) in out.iter_mut().zip(self.pixels()) {
            *y = ((299 * u32::from(p[0]) + 587 * u32::from(p[1]) + 114 * u32::from(p[2]) + 500)
                / 1000) as u16;
        }
        Ok(out)
    }
    /// Write full-range RGB planes in CHW order, scaling 0..=65535 to 0..=1.
    pub fn normalize_into(self, dst: &mut [f32]) -> Result<(), ImageError> {
        let plane = self.width * self.height;
        if dst.len() != 3 * plane {
            return Err(ImageError::InvalidBufferLength);
        }
        for (i, p) in self.pixels().enumerate() {
            for c in 0..3 {
                dst[c * plane + i] = f32::from(p[c]) / 65535.;
            }
        }
        Ok(())
    }
    /// Round to the nearest full-range 8-bit sample for byte-based pipelines.
    pub fn to_rgb8(self) -> Result<Image, ImageError> {
        let mut out = Image::zeros(self.width, self.height, PixelFormat::Rgb8)?;
        for (rgb, p) in out.as_bytes_mut().chunks_exact_mut(3).zip(self.pixels()) {
            for (v, &s) in rgb.iter_mut().zip(p) {
                *v = ((u32::from(s) + 128) / 257) as u8;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preserves_low_bits_and_skips_alpha_and_padding() {
        let input = Color16::new(&[1, 1, 1, 0, 88, 65535, 128, 129, 7], 1, 2, 4, 5).unwrap();
        assert_eq!(input.to_gray16().unwrap(), [1, 19685]);
        assert_eq!(input.to_rgb8().unwrap().as_bytes(), [0, 0, 0, 255, 0, 1]);
        let mut dst = [0.; 6];
        input.normalize_into(&mut dst).unwrap();
        assert_eq!(
            dst,
            [
                1. / 65535.,
                1.,
                1. / 65535.,
                128. / 65535.,
                1. / 65535.,
                129. / 65535.
            ]
        );
        assert!(input.normalize_into(&mut dst[..5]).is_err());
        assert_eq!(
            Color16::new(&[65535; 3], 1, 1, 3, 3)
                .unwrap()
                .to_gray16()
                .unwrap(),
            [65535]
        );
    }
    #[test]
    fn rejects_invalid_color_layouts() {
        for (w, h, c, s) in [
            (0, 1, 3, 3),
            (1, 1, 2, 3),
            (1, 1, 4, 3),
            (1, 2, 3, 3),
            (usize::MAX, 1, 3, 3),
            (1, 2, 3, usize::MAX),
        ] {
            assert!(Color16::new(&[0; 3], w, h, c, s).is_err());
        }
    }
}
