//! Simple left-to-right labels using a caller-supplied outline font.
use ab_glyph::{Font, FontRef, ScaleFont, point};
use plimzi_core::{ImageError, ImageViewMut, PixelFormat};

/// Draw one antialiased Gray8 line at a baseline origin in pixels and return
/// the horizontal advance before clipping. Supply trusted TrueType/OpenType
/// bytes. Height includes ascent and descent and must be in 1..=512 px.
/// Supports pair kerning. Rejects controls and missing glyphs before drawing.
/// Does not perform script shaping or bidirectional layout.
pub fn label(
    mut dest: ImageViewMut<'_>,
    font: &[u8],
    text: &str,
    origin: [i32; 2],
    height: u16,
    ink: u8,
) -> Result<f32, ImageError> {
    if dest.view().format() != PixelFormat::Gray8 {
        return Err(ImageError::UnsupportedFormat);
    }
    if !(1..=512).contains(&height) {
        return Err(ImageError::InvalidParameter);
    }
    let face = FontRef::try_from_slice(font).map_err(|_| ImageError::InvalidParameter)?;
    let scaled = face.as_scaled(f32::from(height));
    if text
        .chars()
        .any(|ch| ch.is_control() || scaled.glyph_id(ch).0 == 0)
    {
        return Err(ImageError::InvalidParameter);
    }
    let mut advance = 0.;
    let mut previous = None;
    for ch in text.chars() {
        let id = scaled.glyph_id(ch);
        if let Some(prev) = previous {
            advance += scaled.kern(prev, id);
        }
        let glyph = id.with_scale_and_position(scaled.scale(), point(advance, 0.));
        if let Some(outline) = face.outline_glyph(glyph) {
            let bounds = outline.px_bounds();
            let left = i64::from(origin[0]) + bounds.min.x as i64;
            let top = i64::from(origin[1]) + bounds.min.y as i64;
            outline.draw(|x, y, coverage| {
                let (Ok(x), Ok(y)) = (
                    usize::try_from(left + i64::from(x)),
                    usize::try_from(top + i64::from(y)),
                ) else {
                    return;
                };
                if let Some(pixel) = dest.row_mut(y).and_then(|row| row.get_mut(x)) {
                    let old = f32::from(*pixel);
                    *pixel = (old + (f32::from(ink) - old) * coverage.clamp(0., 1.)).round() as u8;
                }
            });
        }
        previous = Some(id);
        advance += scaled.h_advance(id);
    }
    Ok(advance)
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::Image;

    #[test]
    fn rejects_invalid_fonts_without_overwriting_pixels() {
        let mut image = Image::zeros(12, 12, PixelFormat::Gray8).unwrap();
        assert_eq!(
            label(image.view_mut(), b"invalid", "A", [0, 10], 10, 255),
            Err(ImageError::InvalidParameter)
        );
        assert_eq!(image.as_bytes(), &[0; 144]);
    }

    #[test]
    #[ignore = "set PLIMZI_FONT to a local TrueType font with Latin glyphs"]
    fn clips_antialiased_labels_to_padded_rows() {
        let font = std::fs::read(std::env::var_os("PLIMZI_FONT").unwrap()).unwrap();
        let mut pixels = [0; 40 * 32];
        let mut run = |s| {
            label(
                ImageViewMut::from_bytes(32, 32, PixelFormat::Gray8, 40, &mut pixels).unwrap(),
                &font,
                s,
                [-5, 24],
                30,
                255,
            )
        };
        assert!(run("A\n").is_err());
        assert!(run("AV").unwrap() > 10.);
        assert!(pixels.iter().any(|&v| v > 0 && v < 255));
        assert!(pixels.chunks_exact(40).all(|row| row[32..] == [0; 8]));
    }
}
