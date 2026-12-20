use crate::{Image, ImageError, ImageView, PixelFormat};

/// Adds matching images channel by channel, saturating at 255.
pub fn add(a: ImageView<'_>, b: ImageView<'_>) -> Result<Image, ImageError> {
    if (a.width, a.height, a.format) != (b.width, b.height, b.format) {
        return Err(ImageError::ShapeMismatch);
    }
    let mut out = Image::zeros(a.width, a.height, a.format)?;
    for (y, row) in out
        .data
        .chunks_exact_mut(a.width * a.format.channels())
        .enumerate()
    {
        for ((dst, &left), &right) in row.iter_mut().zip(a.row(y).unwrap()).zip(b.row(y).unwrap()) {
            *dst = left.saturating_add(right);
        }
    }
    Ok(out)
}

/// Exact scalar statistics for a nonempty set of Gray8 pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Statistics {
    pub count: usize,
    pub sum: u128,
    pub min: u8,
    pub max: u8,
}

impl Statistics {
    pub fn mean(&self) -> f64 {
        self.sum as f64 / self.count as f64
    }
}

/// Selects pixels using nonzero Gray8 mask values. An empty selection returns None.
pub fn statistics(
    input: ImageView<'_>,
    mask: Option<ImageView<'_>>,
) -> Result<Option<Statistics>, ImageError> {
    if input.format != PixelFormat::Gray8 {
        return Err(ImageError::UnsupportedFormat);
    }
    if mask.is_some_and(|m| {
        (m.width, m.height, m.format) != (input.width, input.height, PixelFormat::Gray8)
    }) {
        return Err(ImageError::ShapeMismatch);
    }
    let mut stats = Statistics {
        count: 0,
        sum: 0,
        min: 255,
        max: 0,
    };
    for y in 0..input.height {
        let selection = mask.and_then(|m| m.row(y));
        for (x, &v) in input.row(y).unwrap().iter().enumerate() {
            if selection.is_some_and(|m| m[x] == 0) {
                continue;
            }
            stats.count += 1;
            stats.sum += u128::from(v);
            stats.min = stats.min.min(v);
            stats.max = stats.max.max(v);
        }
    }
    Ok((stats.count > 0).then_some(stats))
}

#[test]
fn masks_and_addition_skip_padding() {
    let view = |data| ImageView::from_bytes(2, 2, PixelFormat::Gray8, 3, data).unwrap();
    let a = view(&[1, 200, 77, 5, 20]);
    assert_eq!(add(a, a).unwrap().as_bytes(), [2, 255, 10, 40]);
    let stats = statistics(a, Some(view(&[1, 0, 1, 0, 255])))
        .unwrap()
        .unwrap();
    assert_eq!((stats.min, stats.max, stats.mean()), (1, 20, 10.5));
    assert_eq!(statistics(a, Some(view(&[0; 5]))), Ok(None));
    assert_eq!(
        statistics(a, Some(a.crop(0, 0, 1, 1).unwrap())),
        Err(ImageError::ShapeMismatch)
    );
}
