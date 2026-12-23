use crate::Descriptor;
use plimzi_core::{ImageError, ImageView, PixelFormat};

/// Binary appearance along a supplied line. Canonical endpoint order makes
/// reversal invariant. Samples eight pairs of offsets across the normal at
/// 32 evenly spaced centers with nearest rounding. Rejects clipped support.
/// Use [crate::nearest] with a training set of the same descriptor type.
pub fn line_descriptor(
    image: ImageView<'_>,
    start: (usize, usize),
    end: (usize, usize),
) -> Result<Descriptor, ImageError> {
    if image.format() != PixelFormat::Gray8 {
        return Err(ImageError::UnsupportedFormat);
    }
    if start == end {
        return Err(ImageError::InvalidParameter);
    }
    if [start, end]
        .iter()
        .any(|&(x, y)| x >= image.width() || y >= image.height())
    {
        return Err(ImageError::OutOfBounds);
    }
    let (a, b) = (start.min(end), start.max(end));
    let (dx, dy) = (b.0 as f64 - a.0 as f64, b.1 as f64 - a.1 as f64);
    let length = dx.hypot(dy);
    if length == 0. {
        return Err(ImageError::InvalidParameter);
    }
    let (nx, ny) = (-dy / length, dx / length);
    let mut descriptor = [0; 32];
    for (i, byte) in descriptor.iter_mut().enumerate() {
        let t = (i as f64 + 0.5) / 32.;
        let sample = |offset: f64| -> Result<u8, ImageError> {
            let u = (a.0 as f64 + t * dx + nx * offset).round();
            let v = (a.1 as f64 + t * dy + ny * offset).round();
            if u < 0. || v < 0. {
                return Err(ImageError::OutOfBounds);
            }
            image
                .row(v as usize)
                .and_then(|row| row.get(u as usize))
                .copied()
                .ok_or(ImageError::OutOfBounds)
        };
        for bit in 0..8 {
            let distance = f64::from(bit + 1);
            *byte |= u8::from(sample(-distance)? < sample(distance)?) << bit;
        }
    }
    Ok(descriptor)
}

#[test]
fn matches_reversed_translated_edges_with_a_distractor() {
    let data: Vec<u8> = (0..36 * 21)
        .map(|i| if i / 36 >= 10 { 200 } else { 10 })
        .collect();
    let view = ImageView::from_bytes(35, 21, PixelFormat::Gray8, 36, &data).unwrap();
    let query = line_descriptor(view, (1, 9), (33, 9)).unwrap();
    let moved = view.crop(1, 1, 34, 20).unwrap();
    let correct = line_descriptor(moved, (32, 8), (0, 8)).unwrap();
    assert_eq!(query, [255; 32]);
    assert_eq!(crate::nearest(&query, &[[0; 32], correct]), Some((1, 0)));
    assert_eq!(
        line_descriptor(view, (4, 4), (4, 4)),
        Err(ImageError::InvalidParameter)
    );
    assert_eq!(
        line_descriptor(view, (0, 1), (33, 1)),
        Err(ImageError::OutOfBounds)
    );
}
