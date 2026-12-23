//! Compare two intermediate images without opening a window.
use plimzi_core::{Image, ImageError, ImageView, PixelFormat};

pub struct Comparison {
    /// Maximum absolute channel difference at each pixel as Gray8.
    pub difference: Image,
    /// Number of pixels whose difference exceeds the tolerance.
    pub changed: usize,
    /// First largest difference in row-major order, or None for identical images.
    pub peak: Option<(usize, usize, u8)>,
}

/// Compare like-sized images of the same format. Alpha is included. Tolerance
/// affects the changed pixel count only. Both views may have row padding.
pub fn compare(
    a: ImageView<'_>,
    b: ImageView<'_>,
    tolerance: u8,
) -> Result<Comparison, ImageError> {
    let (width, height, format) = (a.width(), a.height(), a.format());
    if (width, height, format) != (b.width(), b.height(), b.format()) {
        return Err(ImageError::ShapeMismatch);
    }
    let mut difference = Image::zeros(width, height, PixelFormat::Gray8)?;
    let mut changed = 0;
    let mut peak = None;
    for y in 0..height {
        let pixels = a
            .row(y)
            .unwrap()
            .chunks_exact(format.channels())
            .zip(b.row(y).unwrap().chunks_exact(format.channels()));
        for (x, (left, right)) in pixels.enumerate() {
            let d = left
                .iter()
                .zip(right)
                .map(|(&l, &r)| l.abs_diff(r))
                .max()
                .unwrap();
            difference.as_bytes_mut()[y * width + x] = d;
            changed += usize::from(d > tolerance);
            if d > peak.map_or(0, |(_, _, v)| v) {
                peak = Some((x, y, d));
            }
        }
    }
    Ok(Comparison {
        difference,
        changed,
        peak,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ignores_padding_includes_alpha_and_reports_first_peak() {
        let a = ImageView::from_bytes(1, 3, PixelFormat::Rgba8, 5, &[0; 14]).unwrap();
        let b = ImageView::from_bytes(
            1,
            3,
            PixelFormat::Rgba8,
            5,
            &[1, 2, 3, 0, 255, 0, 0, 0, 5, 255, 4, 5, 5, 0],
        )
        .unwrap();
        let result = compare(a, b, 3).unwrap();
        assert_eq!(result.difference.as_bytes(), &[3, 5, 5]);
        assert_eq!(result.changed, 2);
        assert_eq!(result.peak, Some((0, 1, 5)));
        assert!(compare(b, b, 0).unwrap().peak.is_none());
        assert!(matches!(
            compare(a, b.crop(0, 0, 1, 1).unwrap(), 0),
            Err(ImageError::ShapeMismatch)
        ));
    }
}
