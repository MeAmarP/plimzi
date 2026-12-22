//! Owned and borrowed images with checked layout.
#![forbid(unsafe_code)]

use std::fmt;

mod ops;
pub use ops::{BinaryOp, Statistics, add, combine, statistics};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PixelFormat {
    Gray8,
    Rgb8,
    /// Straight (unassociated) alpha in the fourth byte.
    Rgba8,
}

impl PixelFormat {
    pub const fn channels(self) -> usize {
        match self {
            Self::Gray8 => 1,
            Self::Rgb8 => 3,
            Self::Rgba8 => 4,
        }
    }
}

#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ImageError {
    EmptyDimensions,
    LayoutOverflow,
    InvalidStride,
    InvalidBufferLength,
    OutOfBounds,
    AllocationFailed,
    ShapeMismatch,
    UnsupportedFormat,
    InvalidParameter,
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::EmptyDimensions => "image dimensions must be positive",
            Self::LayoutOverflow => "image layout overflows addressable memory",
            Self::InvalidStride => "row stride is shorter than the pixel row",
            Self::InvalidBufferLength => "buffer length does not match the image layout",
            Self::OutOfBounds => "image region is outside the image bounds",
            Self::ShapeMismatch => "image dimensions or formats do not match",
            Self::UnsupportedFormat => "unsupported pixel format",
            Self::InvalidParameter => "invalid operation parameter",
            Self::AllocationFailed => "could not allocate the image buffer",
        })
    }
}

impl std::error::Error for ImageError {}

fn row_bytes(width: usize, height: usize, format: PixelFormat) -> Result<usize, ImageError> {
    if width == 0 || height == 0 {
        return Err(ImageError::EmptyDimensions);
    }
    width
        .checked_mul(format.channels())
        .ok_or(ImageError::LayoutOverflow)
}

/// An owned, tightly packed image in row-major order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Image {
    width: usize,
    height: usize,
    format: PixelFormat,
    data: Vec<u8>,
}

impl Image {
    /// Takes ownership of exactly the bytes needed for the image.
    pub fn from_vec(
        width: usize,
        height: usize,
        format: PixelFormat,
        data: Vec<u8>,
    ) -> Result<Self, ImageError> {
        if data.len() != Self::byte_len(width, height, format)? {
            return Err(ImageError::InvalidBufferLength);
        }
        Ok(Self {
            width,
            height,
            format,
            data,
        })
    }

    pub fn byte_len(width: usize, height: usize, format: PixelFormat) -> Result<usize, ImageError> {
        row_bytes(width, height, format)?
            .checked_mul(height)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(ImageError::LayoutOverflow)
    }

    pub fn zeros(width: usize, height: usize, format: PixelFormat) -> Result<Self, ImageError> {
        let len = Self::byte_len(width, height, format)?;
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| ImageError::AllocationFailed)?;
        data.resize(len, 0);
        Self::from_vec(width, height, format, data)
    }

    pub fn view(&self) -> ImageView<'_> {
        ImageView {
            width: self.width,
            height: self.height,
            format: self.format,
            stride: self.width * self.format.channels(),
            data: &self.data,
        }
    }

    pub fn view_mut(&mut self) -> ImageViewMut<'_> {
        ImageViewMut {
            width: self.width,
            height: self.height,
            format: self.format,
            stride: self.width * self.format.channels(),
            data: &mut self.data,
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }
}

/// A read-only image backed by a slice. Strides count bytes, including row padding.
#[derive(Clone, Copy, Debug)]
pub struct ImageView<'a> {
    width: usize,
    height: usize,
    format: PixelFormat,
    stride: usize,
    data: &'a [u8],
}

impl<'a> ImageView<'a> {
    /// Borrows a strided buffer. Padding after the final row is optional.
    pub fn from_bytes(
        width: usize,
        height: usize,
        format: PixelFormat,
        stride: usize,
        data: &'a [u8],
    ) -> Result<Self, ImageError> {
        let row_len = row_bytes(width, height, format)?;
        if stride < row_len {
            return Err(ImageError::InvalidStride);
        }
        let required = stride
            .checked_mul(height - 1)
            .and_then(|offset| offset.checked_add(row_len))
            .ok_or(ImageError::LayoutOverflow)?;
        let data = data
            .get(..required)
            .ok_or(ImageError::InvalidBufferLength)?;
        Ok(Self {
            width,
            height,
            format,
            stride,
            data,
        })
    }

    pub const fn width(self) -> usize {
        self.width
    }

    pub const fn height(self) -> usize {
        self.height
    }

    pub const fn format(self) -> PixelFormat {
        self.format
    }

    pub const fn stride(self) -> usize {
        self.stride
    }

    /// Returns the pixel bytes of a row without its padding.
    pub fn row(self, y: usize) -> Option<&'a [u8]> {
        if y >= self.height {
            return None;
        }
        let start = y * self.stride;
        let end = start + self.width * self.format.channels();
        Some(&self.data[start..end])
    }

    /// Returns a view of a nonempty rectangle without copying pixels.
    pub fn crop(self, x: usize, y: usize, width: usize, height: usize) -> Result<Self, ImageError> {
        if width == 0 || height == 0 {
            return Err(ImageError::EmptyDimensions);
        }
        if width > self.width
            || height > self.height
            || x > self.width - width
            || y > self.height - height
        {
            return Err(ImageError::OutOfBounds);
        }
        let start = y * self.stride + x * self.format.channels();
        Self::from_bytes(width, height, self.format, self.stride, &self.data[start..])
    }
}

/// Exclusive strided image access. Only active pixels are exposed by row access.
#[derive(Debug)]
pub struct ImageViewMut<'a> {
    width: usize,
    height: usize,
    format: PixelFormat,
    stride: usize,
    data: &'a mut [u8],
}

impl<'a> ImageViewMut<'a> {
    /// Uses the same byte-stride and trailing padding rules as [ImageView].
    pub fn from_bytes(
        width: usize,
        height: usize,
        format: PixelFormat,
        stride: usize,
        data: &'a mut [u8],
    ) -> Result<Self, ImageError> {
        let len = ImageView::from_bytes(width, height, format, stride, data)?
            .data
            .len();
        Ok(Self {
            width,
            height,
            format,
            stride,
            data: &mut data[..len],
        })
    }

    pub fn view(&self) -> ImageView<'_> {
        ImageView {
            width: self.width,
            height: self.height,
            format: self.format,
            stride: self.stride,
            data: self.data,
        }
    }

    pub fn row_mut(&mut self, y: usize) -> Option<&mut [u8]> {
        if y >= self.height {
            return None;
        }
        let start = y * self.stride;
        Some(&mut self.data[start..start + self.width * self.format.channels()])
    }

    /// Reborrows a nonempty region, retaining the parent stride.
    pub fn crop(
        &mut self,
        x: usize,
        y: usize,
        width: usize,
        height: usize,
    ) -> Result<ImageViewMut<'_>, ImageError> {
        let len = self.view().crop(x, y, width, height)?.data.len();
        let start = y * self.stride + x * self.format.channels();
        Ok(ImageViewMut {
            width,
            height,
            format: self.format,
            stride: self.stride,
            data: &mut self.data[start..start + len],
        })
    }

    /// Copies active rows after validating the entire destination.
    pub fn copy_from(&mut self, source: ImageView<'_>) -> Result<(), ImageError> {
        if (self.width, self.height, self.format) != (source.width, source.height, source.format) {
            return Err(ImageError::ShapeMismatch);
        }
        for y in 0..self.height {
            self.row_mut(y)
                .unwrap()
                .copy_from_slice(source.row(y).unwrap());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nested_mutable_crops_preserve_every_other_byte() {
        for format in [PixelFormat::Gray8, PixelFormat::Rgb8, PixelFormat::Rgba8] {
            for w in 2..9 {
                for padding in 0..5 {
                    let c = format.channels();
                    let stride = w * c + padding;
                    let mut bytes = vec![42; stride * 3 - padding];
                    let mut parent =
                        ImageViewMut::from_bytes(w, 3, format, stride, &mut bytes).unwrap();
                    assert!(parent.row_mut(3).is_none());
                    assert!(matches!(
                        parent.crop(usize::MAX, 0, 1, 1),
                        Err(ImageError::OutOfBounds)
                    ));
                    let mut region = parent.crop(1, 1, w - 1, 2).unwrap();
                    let mut pixel = region.crop(w - 2, 1, 1, 1).unwrap();
                    pixel.row_mut(0).unwrap().fill(9);
                    assert_eq!(pixel.view().row(0).unwrap(), vec![9; c]);
                    assert!(bytes[..bytes.len() - c].iter().all(|&v| v == 42));
                }
            }
        }
    }

    #[test]
    fn invalid_layouts_and_copies_fail_before_writing() {
        assert_eq!(
            Image::byte_len(isize::MAX as usize, 2, PixelFormat::Gray8),
            Err(ImageError::LayoutOverflow)
        );
        let mut target = Image::zeros(2, 1, PixelFormat::Gray8).unwrap();
        let src = Image::from_vec(1, 1, PixelFormat::Gray8, vec![2]).unwrap();
        assert_eq!(
            target.view_mut().copy_from(src.view()),
            Err(ImageError::ShapeMismatch)
        );
        assert_eq!(target.as_bytes(), [0, 0]);
    }
}

mod least_squares;
pub mod numeric;

pub mod storage;
