//! Owned and borrowed images with checked layout.
#![forbid(unsafe_code)]

use std::fmt;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PixelFormat {
    Gray8,
    Rgb8,
}

impl PixelFormat {
    pub const fn channels(self) -> usize {
        match self {
            Self::Gray8 => 1,
            Self::Rgb8 => 3,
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
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::EmptyDimensions => "image dimensions must be positive",
            Self::LayoutOverflow => "image layout overflows addressable memory",
            Self::InvalidStride => "row stride is shorter than the pixel row",
            Self::InvalidBufferLength => "buffer length does not match the image layout",
            Self::OutOfBounds => "image region is outside the image bounds",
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
