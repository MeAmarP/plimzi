use super::{CodecError, DecodeLimits};
use image::{
    AnimationDecoder, ImageDecoder, ImageFormat,
    codecs::{
        gif::{GifDecoder, GifEncoder},
        png::PngDecoder,
        webp::WebPDecoder,
    },
};
use plimzi_core::{Image, ImageError, PixelFormat};
use std::{io::Cursor, time::Duration};

/// One fully composited RGBA8 canvas and its display duration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnimationFrame {
    pub image: Image,
    pub delay: Duration,
}

fn capacity(
    decoder: &impl ImageDecoder,
    limits: DecodeLimits,
    max_frames: usize,
) -> Result<usize, CodecError> {
    let (w, h) = decoder.dimensions();
    let size =
        Image::byte_len(w as usize, h as usize, PixelFormat::Rgba8).map_err(CodecError::Layout)?;
    let count = max_frames.min(limits.raster_bytes / size);
    if count == 0 {
        return Err(CodecError::LimitExceeded);
    }
    Ok(count)
}

/// Read GIF, animated WebP or APNG in display order. Raster budget covers
/// the sum of all returned canvases. Decoder scratch and one lookahead frame
/// are additional. Excess frames fail the entire call. Loop counts are ignored.
pub fn decode_animation(
    bytes: &[u8],
    limits: DecodeLimits,
    max_frames: usize,
) -> Result<Vec<AnimationFrame>, CodecError> {
    if bytes.len() > limits.input_bytes || limits.raster_bytes == 0 || max_frames == 0 {
        return Err(CodecError::LimitExceeded);
    }
    let src = Cursor::new(bytes);
    let (frames, count) =
        match image::guess_format(bytes).map_err(|_| CodecError::UnsupportedFormat)? {
            ImageFormat::Gif => {
                let mut decoder = GifDecoder::new(src)?;
                let n = capacity(&decoder, limits, max_frames)?;
                // The GIF descriptor has independent dimensions. Account for
                // the previous canvas, decoded subframe and composited output.
                let mut bounds = image::Limits::default();
                bounds.max_alloc = Some(decoder.total_bytes().saturating_mul(3));
                decoder.set_limits(bounds)?;
                (decoder.into_frames(), n)
            }
            ImageFormat::Png => {
                let decoder = PngDecoder::new(src)?;
                if !decoder.is_apng()? {
                    return Err(CodecError::UnsupportedFormat);
                }
                let n = capacity(&decoder, limits, max_frames)?;
                (decoder.apng()?.into_frames(), n)
            }
            ImageFormat::WebP => {
                let decoder = WebPDecoder::new(src)?;
                if !decoder.has_animation() {
                    return Err(CodecError::UnsupportedFormat);
                }
                let n = capacity(&decoder, limits, max_frames)?;
                (decoder.into_frames(), n)
            }
            _ => return Err(CodecError::UnsupportedFormat),
        };
    let mut result = Vec::new();
    let mut remaining = limits.raster_bytes;
    for frame in frames {
        if result.len() >= count {
            return Err(CodecError::LimitExceeded);
        }
        let frame = frame?;
        let (num, den) = frame.delay().numer_denom_ms();
        let delay = Duration::from_nanos(u64::from(num) * 1_000_000 / u64::from(den));
        let rgba = frame.into_buffer();
        remaining = remaining
            .checked_sub(rgba.len())
            .ok_or(CodecError::LimitExceeded)?;
        let image = Image::from_vec(
            rgba.width() as usize,
            rgba.height() as usize,
            PixelFormat::Rgba8,
            rgba.into_raw(),
        )
        .map_err(CodecError::Layout)?;
        result
            .try_reserve(1)
            .map_err(|_| CodecError::LimitExceeded)?;
        result.push(AnimationFrame { image, delay });
    }
    if result.is_empty() {
        return Err(CodecError::UnsupportedFormat);
    }
    Ok(result)
}

/// Encode one pass of equal-size RGBA8 frames as GIF. Delays must be
/// exact multiples of 10 ms up to 655350 ms. GIF quantizes colors and alpha.
pub fn encode_gif(frames: &[AnimationFrame]) -> Result<Vec<u8>, CodecError> {
    let first = frames
        .first()
        .ok_or(CodecError::Layout(ImageError::InvalidParameter))?
        .image
        .view();
    let mut bytes = Vec::new();
    let mut encoder = GifEncoder::new(&mut bytes);
    for frame in frames {
        let v = frame.image.view();
        if v.format() != PixelFormat::Rgba8 {
            return Err(CodecError::UnsupportedFormat);
        }
        if (v.width(), v.height()) != (first.width(), first.height()) {
            return Err(CodecError::Layout(ImageError::ShapeMismatch));
        }
        if v.width().max(v.height()) > u16::MAX as usize {
            return Err(CodecError::LimitExceeded);
        }
        if frame.delay.as_nanos() % 10_000_000 != 0 || frame.delay.as_millis() > 655350 {
            return Err(CodecError::Layout(ImageError::InvalidParameter));
        }
        let rgba = image::RgbaImage::from_raw(
            v.width() as u32,
            v.height() as u32,
            frame.image.as_bytes().to_vec(),
        )
        .ok_or(CodecError::Layout(ImageError::InvalidBufferLength))?;
        encoder.encode_frame(image::Frame::from_parts(
            rgba,
            0,
            0,
            image::Delay::from_numer_denom_ms(frame.delay.as_millis() as u32, 1),
        ))?;
    }
    drop(encoder);
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn limits_gif_subframe_scratch_independently_of_output_count() {
        let frame = AnimationFrame {
            image: Image::zeros(4, 4, PixelFormat::Rgba8).unwrap(),
            delay: Duration::from_millis(20),
        };
        let mut bytes = encode_gif(&[frame]).unwrap();
        let limits = DecodeLimits {
            input_bytes: bytes.len(),
            raster_bytes: 64,
        };
        assert_eq!(decode_animation(&bytes, limits, 1).unwrap().len(), 1);
        // Keep the encoded frame, reduce only the logical screen to 1x1.
        bytes[6..10].copy_from_slice(&[1, 0, 1, 0]);
        assert!(matches!(
            decode_animation(&bytes, limits, 1),
            Err(CodecError::LimitExceeded)
        ));
        assert!(matches!(
            super::super::decode(
                &bytes,
                DecodeLimits {
                    raster_bytes: 4,
                    ..limits
                }
            ),
            Err(CodecError::LimitExceeded)
        ));
    }

    #[test]
    fn timing_order_and_cumulative_limits() {
        let mut frames = [(40, 255), (90, 0)].map(|(ms, r)| AnimationFrame {
            image: Image::from_vec(1, 1, PixelFormat::Rgba8, vec![r, 0, 0, 255]).unwrap(),
            delay: Duration::from_millis(ms),
        });
        let bytes = encode_gif(&frames).unwrap();
        let limits = DecodeLimits {
            input_bytes: bytes.len(),
            raster_bytes: 8,
        };
        assert_eq!(decode_animation(&bytes, limits, 2).unwrap(), frames);
        for (n, b) in [(1, 8), (2, 7), (2, 3), (0, 8)] {
            assert!(matches!(
                decode_animation(
                    &bytes,
                    DecodeLimits {
                        raster_bytes: b,
                        ..limits
                    },
                    n
                ),
                Err(CodecError::LimitExceeded)
            ));
        }
        assert!(decode_animation(&bytes[..6], limits, 2).is_err());
        frames[1].delay = Duration::from_millis(9);
        assert!(encode_gif(&frames).is_err());
        assert!(encode_gif(&[]).is_err());
    }

    #[test]
    fn decodes_composited_apng_and_webp() {
        // Synthetic lossless 1x1 red and blue frames generated with Pillow 9.
        let png = &[
            137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1,
            8, 6, 0, 0, 0, 31, 21, 196, 137, 0, 0, 0, 8, 97, 99, 84, 76, 0, 0, 0, 2, 0, 0, 0, 0,
            243, 141, 147, 112, 0, 0, 0, 26, 102, 99, 84, 76, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 40, 3, 232, 0, 0, 46, 125, 214, 133, 0, 0, 0, 13, 73, 68,
            65, 84, 120, 156, 99, 248, 207, 192, 240, 31, 0, 5, 0, 1, 255, 137, 153, 61, 29, 0, 0,
            0, 26, 102, 99, 84, 76, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            90, 3, 232, 0, 0, 54, 28, 143, 254, 0, 0, 0, 17, 102, 100, 65, 84, 0, 0, 0, 2, 120,
            156, 99, 96, 96, 248, 255, 31, 0, 3, 2, 1, 255, 245, 123, 165, 215, 0, 0, 0, 0, 73, 69,
            78, 68, 174, 66, 96, 130,
        ];
        let webp = &[
            82, 73, 70, 70, 132, 0, 0, 0, 87, 69, 66, 80, 86, 80, 56, 88, 10, 0, 0, 0, 2, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 65, 78, 73, 77, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 65, 78, 77, 70, 40, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 40, 0, 0, 2, 86, 80, 56, 76, 15, 0, 0, 0, 47,
            0, 0, 0, 0, 7, 16, 253, 143, 254, 7, 34, 162, 255, 1, 0, 65, 78, 77, 70, 40, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 90, 0, 0, 0, 86, 80, 56, 76, 15, 0, 0, 0, 47, 0, 0,
            0, 0, 7, 16, 209, 255, 254, 7, 34, 162, 255, 1, 0,
        ];

        for bytes in [png.as_slice(), webp.as_slice()] {
            let limits = DecodeLimits {
                input_bytes: bytes.len(),
                raster_bytes: 8,
            };
            let frames = decode_animation(bytes, limits, 2).unwrap();
            assert_eq!(frames.len(), 2);
            assert_eq!(frames[0].image.as_bytes(), [255, 0, 0, 255]);
            assert_eq!(frames[1].image.as_bytes(), [0, 0, 255, 255]);
            assert_eq!(frames[1].delay, Duration::from_millis(90));
        }
    }
}
