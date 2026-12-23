use image::{ColorType, ImageDecoder, ImageFormat, ImageReader, Limits};
use plimzi_core::{Image, ImageError, ImageView, PixelFormat};
use std::{fmt, io::Cursor};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Png,
    Jpeg,
    Gif,
    Tiff,
    WebP,
}

/// Hard bounds on the encoded input and decoded raster. Decoder scratch space
/// and metadata allocations are separate and depend on format support.
#[derive(Clone, Copy, Debug)]
pub struct DecodeLimits {
    pub input_bytes: usize,
    pub raster_bytes: usize,
}

#[derive(Debug)]
#[non_exhaustive]
pub enum CodecError {
    LimitExceeded,
    UnsupportedFormat,
    Layout(ImageError),
    Codec(image::ImageError),
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitExceeded => f.write_str("image exceeds codec limits"),
            Self::UnsupportedFormat => f.write_str("unsupported format or color type"),
            Self::Layout(e) => e.fmt(f),
            Self::Codec(e) => e.fmt(f),
        }
    }
}
impl std::error::Error for CodecError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Layout(e) => Some(e),
            Self::Codec(e) => Some(e),
            _ => None,
        }
    }
}
impl From<image::ImageError> for CodecError {
    fn from(e: image::ImageError) -> Self {
        if matches!(e, image::ImageError::Limits(_)) {
            Self::LimitExceeded
        } else {
            Self::Codec(e)
        }
    }
}

fn reader(bytes: &[u8], limits: DecodeLimits) -> Result<ImageReader<Cursor<&[u8]>>, CodecError> {
    if bytes.len() > limits.input_bytes || limits.raster_bytes == 0 {
        return Err(CodecError::LimitExceeded);
    }
    let format = image::guess_format(bytes).map_err(|_| CodecError::UnsupportedFormat)?;
    if !matches!(
        format,
        ImageFormat::Png
            | ImageFormat::Jpeg
            | ImageFormat::Tiff
            | ImageFormat::Gif
            | ImageFormat::WebP
    ) {
        return Err(CodecError::UnsupportedFormat);
    }
    let mut reader = ImageReader::with_format(Cursor::new(bytes), format);
    let mut bounds = Limits::default();
    let max_dim = Some(u32::try_from(limits.raster_bytes).unwrap_or(u32::MAX));
    bounds.max_image_width = max_dim;
    bounds.max_image_height = max_dim;
    if format == ImageFormat::Gif {
        bounds.max_alloc = Some(
            bounds
                .max_alloc
                .unwrap_or(u64::MAX)
                .min(limits.raster_bytes as u64),
        );
    }
    reader.limits(bounds);
    Ok(reader)
}

fn check_bytes(decoder: &impl ImageDecoder, limits: DecodeLimits) -> Result<(), CodecError> {
    if decoder.total_bytes() > limits.raster_bytes as u64 {
        return Err(CodecError::LimitExceeded);
    }
    Ok(())
}

mod precision;
pub use precision::{Image16, Metadata, decode16, encode16, metadata};

/// Detects PNG, JPEG, TIFF, GIF or WebP and decodes the first image in stored
/// orientation. Retains 8-bit gray, RGB and RGBA pixels without color management.
pub fn decode(bytes: &[u8], limits: DecodeLimits) -> Result<Image, CodecError> {
    let decoder = reader(bytes, limits)?.into_decoder()?;
    check_bytes(&decoder, limits)?;
    let format = match decoder.color_type() {
        ColorType::L8 => PixelFormat::Gray8,
        ColorType::Rgb8 => PixelFormat::Rgb8,
        ColorType::Rgba8 => PixelFormat::Rgba8,
        _ => return Err(CodecError::UnsupportedFormat),
    };
    let (w, h) = decoder.dimensions();
    let mut image = Image::zeros(w as usize, h as usize, format).map_err(CodecError::Layout)?;
    decoder.read_image(image.as_bytes_mut())?;
    Ok(image)
}

/// Packs active pixels before encoding. JPEG uses the encoder's default quality.
/// GIF may quantize colors and alpha. WebP is lossless.
pub fn encode(view: ImageView<'_>, format: Format) -> Result<Vec<u8>, CodecError> {
    let width = u32::try_from(view.width()).map_err(|_| CodecError::LimitExceeded)?;
    let height = u32::try_from(view.height()).map_err(|_| CodecError::LimitExceeded)?;
    let codec = match format {
        Format::Png => ImageFormat::Png,
        Format::Jpeg => ImageFormat::Jpeg,
        Format::Gif => ImageFormat::Gif,
        Format::WebP => ImageFormat::WebP,
        Format::Tiff => ImageFormat::Tiff,
    };
    let color = match (view.format(), format) {
        (PixelFormat::Rgba8, Format::Jpeg) | (PixelFormat::Gray8, Format::Gif | Format::WebP) => {
            return Err(CodecError::UnsupportedFormat);
        }
        (PixelFormat::Gray8, _) => ColorType::L8,
        (PixelFormat::Rgb8, _) => ColorType::Rgb8,
        (PixelFormat::Rgba8, _) => ColorType::Rgba8,
    };
    let mut packed =
        Image::zeros(view.width(), view.height(), view.format()).map_err(CodecError::Layout)?;
    packed
        .view_mut()
        .copy_from(view)
        .map_err(CodecError::Layout)?;
    let mut output = Cursor::new(Vec::new());
    image::write_buffer_with_format(&mut output, packed.as_bytes(), width, height, color, codec)?;
    Ok(output.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    const LIMITS: DecodeLimits = DecodeLimits {
        input_bytes: 4096,
        raster_bytes: 16,
    };
    #[test]
    fn lossless_formats_preserve_rgba_without_padding() {
        let src = ImageView::from_bytes(
            1,
            2,
            PixelFormat::Rgba8,
            5,
            &[1, 2, 3, 255, 88, 4, 5, 6, 127],
        )
        .unwrap();
        for format in [Format::Png, Format::Tiff, Format::WebP] {
            let bytes = encode(src, format).unwrap();
            assert_eq!(
                decode(&bytes, LIMITS).unwrap().as_bytes(),
                [1, 2, 3, 255, 4, 5, 6, 127]
            );
            assert!(matches!(
                decode(
                    &bytes,
                    DecodeLimits {
                        raster_bytes: 7,
                        ..LIMITS
                    }
                ),
                Err(CodecError::LimitExceeded)
            ));
            assert!(matches!(
                decode(
                    &bytes,
                    DecodeLimits {
                        input_bytes: bytes.len() - 1,
                        ..LIMITS
                    }
                ),
                Err(CodecError::LimitExceeded)
            ));
        }
        assert!(matches!(
            encode(src, Format::Jpeg),
            Err(CodecError::UnsupportedFormat)
        ));
        assert!(crate::encode_netpbm(src, Vec::new()).is_err());
    }

    #[test]
    fn jpeg_and_gif_decode_known_solid_color() {
        let src =
            ImageView::from_bytes(2, 1, PixelFormat::Rgb8, 6, &[210, 21, 40, 210, 21, 40]).unwrap();
        for format in [Format::Jpeg, Format::Gif] {
            let bytes = encode(src, format).unwrap();
            let image = decode(&bytes, LIMITS).unwrap();
            assert_eq!((image.view().width(), image.view().height()), (2, 1));
            for pixel in image
                .as_bytes()
                .chunks_exact(image.view().format().channels())
            {
                for (&v, expected) in pixel.iter().zip([210, 21, 40]) {
                    assert!(v.abs_diff(expected) <= 3);
                }
            }
            assert!(decode(&bytes[..8], LIMITS).is_err());
        }
    }
}

mod animation;
pub use animation::{AnimationFrame, decode_animation, encode_gif};
