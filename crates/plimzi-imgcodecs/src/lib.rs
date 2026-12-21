//! Binary Netpbm and optional pure Rust image codecs.
#![forbid(unsafe_code)]

#[cfg(feature = "formats")]
mod formats;
#[cfg(feature = "formats")]
pub use formats::{
    AnimationFrame, CodecError, DecodeLimits, Format, Image16, Metadata, decode, decode_animation,
    decode16, encode, encode_gif, encode16, metadata,
};

use std::{fmt, io::Write, str};

use plimzi_core::{Image, ImageError, ImageView, PixelFormat};

#[non_exhaustive]
#[derive(Debug)]
pub enum DecodeError {
    InvalidHeader,
    UnsupportedFormat,
    InvalidRasterSize,
    LimitExceeded,
    Image(ImageError),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHeader => f.write_str("invalid Netpbm header"),
            Self::UnsupportedFormat => f.write_str("expected P5 or P6 with maximum value 255"),
            Self::InvalidRasterSize => f.write_str("Netpbm raster size differs from the header"),
            Self::LimitExceeded => f.write_str("decoded image would exceed the byte limit"),
            Self::Image(error) => fmt::Display::fmt(error, f),
        }
    }
}

impl std::error::Error for DecodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Image(error) => Some(error),
            _ => None,
        }
    }
}

/// Decodes one P5 or P6 image with Maxval 255 and a caller-selected raster byte limit.
/// A single ASCII whitespace byte separates the final header token from the raster.
pub fn decode_netpbm(bytes: &[u8], max_raster_bytes: usize) -> Result<Image, DecodeError> {
    let mut input = bytes;
    let format = match next_token(&mut input).ok_or(DecodeError::InvalidHeader)? {
        b"P5" => PixelFormat::Gray8,
        b"P6" => PixelFormat::Rgb8,
        _ => return Err(DecodeError::UnsupportedFormat),
    };
    let width = parse_number(&mut input)?;
    let height = parse_number(&mut input)?;
    if parse_number(&mut input)? != 255 {
        return Err(DecodeError::UnsupportedFormat);
    }
    let Some((&separator, raster)) = input.split_first() else {
        return Err(DecodeError::InvalidHeader);
    };
    if !separator.is_ascii_whitespace() {
        return Err(DecodeError::InvalidHeader);
    }
    let len = Image::byte_len(width, height, format).map_err(DecodeError::Image)?;
    if len > max_raster_bytes {
        return Err(DecodeError::LimitExceeded);
    }
    if len != raster.len() {
        return Err(DecodeError::InvalidRasterSize);
    }
    let mut image = Image::zeros(width, height, format).map_err(DecodeError::Image)?;
    image.as_bytes_mut().copy_from_slice(raster);
    Ok(image)
}

fn parse_number(input: &mut &[u8]) -> Result<usize, DecodeError> {
    let token = next_token(input).ok_or(DecodeError::InvalidHeader)?;
    if !token.iter().all(u8::is_ascii_digit) {
        return Err(DecodeError::InvalidHeader);
    }
    str::from_utf8(token)
        .ok()
        .and_then(|value| value.parse().ok())
        .ok_or(DecodeError::InvalidHeader)
}

fn next_token<'a>(input: &mut &'a [u8]) -> Option<&'a [u8]> {
    loop {
        let start = input.iter().position(|byte| !byte.is_ascii_whitespace())?;
        *input = &input[start..];
        if input[0] != b'#' {
            break;
        }
        let end = input
            .iter()
            .position(|&byte| byte == b'\n' || byte == b'\r')?;
        *input = &input[end..];
    }
    let end = input
        .iter()
        .position(|byte| byte.is_ascii_whitespace() || *byte == b'#')
        .unwrap_or(input.len());
    let (token, rest) = input.split_at(end);
    *input = rest;
    Some(token)
}

/// Writes a single packed P5 or P6 image to a caller-provided output.
pub fn encode_netpbm(image: ImageView<'_>, mut writer: impl Write) -> std::io::Result<()> {
    let magic = match image.format() {
        PixelFormat::Gray8 => "P5",
        PixelFormat::Rgb8 => "P6",
        PixelFormat::Rgba8 => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "PGM and PPM cannot represent alpha",
            ));
        }
    };
    write!(
        writer,
        "{magic}\n{} {}\n255\n",
        image.width(),
        image.height()
    )?;
    for y in 0..image.height() {
        writer.write_all(image.row(y).expect("row within image height"))?;
    }
    Ok(())
}
