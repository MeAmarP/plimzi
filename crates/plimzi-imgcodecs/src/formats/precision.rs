use super::{CodecError, DecodeLimits, Format, check_bytes, reader};
use image::{ColorType, ImageDecoder, ImageFormat};
use std::io::Cursor;

/// Interleaved, row-major u16 samples. Channels are gray (1), gray and
/// alpha (2), RGB (3) or RGBA (4). Alpha is straight.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image16 {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub samples: Vec<u16>,
}

/// Preserve the original sample depth. Reject 8-bit and floating-point images.
pub fn decode16(bytes: &[u8], limits: DecodeLimits) -> Result<Image16, CodecError> {
    let decoder = reader(bytes, limits)?.into_decoder()?;
    check_bytes(&decoder, limits)?;
    let channels = match decoder.color_type() {
        ColorType::L16 => 1,
        ColorType::La16 => 2,
        ColorType::Rgb16 => 3,
        ColorType::Rgba16 => 4,
        _ => return Err(CodecError::UnsupportedFormat),
    };
    let (width, height) = decoder.dimensions();
    let len = decoder.total_bytes() as usize;
    let mut raw = Vec::new();
    raw.try_reserve_exact(len)
        .map_err(|_| CodecError::LimitExceeded)?;
    raw.resize(len, 0);
    decoder.read_image(&mut raw)?;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(len / 2)
        .map_err(|_| CodecError::LimitExceeded)?;
    samples.extend(
        raw.chunks_exact(2)
            .map(|p| u16::from_ne_bytes([p[0], p[1]])),
    );
    Ok(Image16 {
        width,
        height,
        channels,
        samples,
    })
}

/// Lossless PNG and TIFF encoding. TIFF does not support gray plus alpha.
pub fn encode16(input: &Image16, format: Format) -> Result<Vec<u8>, CodecError> {
    let codec = match format {
        Format::Png => ImageFormat::Png,
        Format::Tiff => ImageFormat::Tiff,
        _ => return Err(CodecError::UnsupportedFormat),
    };
    let color = match input.channels {
        1 => ColorType::L16,
        2 if format == Format::Png => ColorType::La16,
        3 => ColorType::Rgb16,
        4 => ColorType::Rgba16,
        _ => return Err(CodecError::UnsupportedFormat),
    };
    if input.width == 0
        || input.height == 0
        || (input.width as usize)
            .checked_mul(input.height as usize)
            .and_then(|n| n.checked_mul(input.channels as usize))
            != Some(input.samples.len())
    {
        return Err(CodecError::Layout(
            plimzi_core::ImageError::InvalidBufferLength,
        ));
    }
    let raw: Vec<_> = input.samples.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let mut out = Cursor::new(Vec::new());
    image::write_buffer_with_format(&mut out, &raw, input.width, input.height, color, codec)?;
    Ok(out.into_inner())
}

/// Raw chunks as exposed by the decoder. Orientation uses EXIF values 1–8
/// and defaults to 1. No automatic rotation or color conversion.
#[derive(Debug)]
pub struct Metadata {
    pub width: u32,
    pub height: u32,
    pub orientation: u8,
    pub exif: Option<Vec<u8>>,
    pub icc: Option<Vec<u8>>,
    pub xmp: Option<Vec<u8>>,
}

/// Inspect headers without decoding pixels. The combined byte cap applies
/// to returned chunks. Codec-internal allocations are separate.
pub fn metadata(
    bytes: &[u8],
    limits: DecodeLimits,
    max_metadata_bytes: usize,
) -> Result<Metadata, CodecError> {
    let mut decoder = reader(bytes, limits)?.into_decoder()?;
    check_bytes(&decoder, limits)?;
    let (width, height) = decoder.dimensions();
    let orientation = decoder.orientation()?.to_exif();
    let mut remaining = max_metadata_bytes;
    let mut bounded = |data: Option<Vec<u8>>| {
        remaining = remaining
            .checked_sub(data.as_ref().map_or(0, Vec::len))
            .ok_or(CodecError::LimitExceeded)?;
        Ok::<_, CodecError>(data)
    };
    Ok(Metadata {
        width,
        height,
        orientation,
        exif: bounded(decoder.exif_metadata()?)?,
        icc: bounded(decoder.icc_profile()?)?,
        xmp: bounded(decoder.xmp_metadata()?)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    const LIMITS: DecodeLimits = DecodeLimits {
        input_bytes: 16384,
        raster_bytes: 16,
    };
    #[test]
    fn preserves_all_16_bits_and_rejects_short_buffers() {
        for format in [Format::Png, Format::Tiff] {
            for channels in [1, 2, 3, 4] {
                let mut image = Image16 {
                    width: 2,
                    height: 1,
                    channels,
                    samples: vec![0, 65535, 257, 256, 1, 5000, 91, 32768][..2 * channels as usize]
                        .to_vec(),
                };
                if channels == 2 && format == Format::Tiff {
                    assert!(encode16(&image, format).is_err());
                    continue;
                }
                let bytes = encode16(&image, format).unwrap();
                assert_eq!(decode16(&bytes, LIMITS).unwrap(), image);
                assert!(matches!(
                    decode16(
                        &bytes,
                        DecodeLimits {
                            raster_bytes: image.samples.len() * 2 - 1,
                            ..LIMITS
                        }
                    ),
                    Err(CodecError::LimitExceeded)
                ));
                image.samples.pop();
                assert!(encode16(&image, format).is_err());
            }
        }
    }
    #[test]
    fn reads_exif_without_rotating_stored_dimensions() {
        use image::{ImageEncoder, codecs::png::PngEncoder};
        let exif = vec![
            73, 73, 42, 0, 8, 0, 0, 0, 1, 0, 18, 1, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
        ];
        let mut bytes = Vec::new();
        let mut encoder = PngEncoder::new(&mut bytes);
        encoder.set_exif_metadata(exif.clone()).unwrap();
        encoder
            .write_image(&[1, 2], 2, 1, ColorType::L8.into())
            .unwrap();
        let info = metadata(&bytes, LIMITS, exif.len()).unwrap();
        assert_eq!((info.width, info.height, info.orientation), (2, 1, 6));
        assert_eq!(info.exif, Some(exif));
        assert!(matches!(
            metadata(&bytes, LIMITS, 1),
            Err(CodecError::LimitExceeded)
        ));
        assert!(matches!(
            decode16(&bytes, LIMITS),
            Err(CodecError::UnsupportedFormat)
        ));
    }
}
