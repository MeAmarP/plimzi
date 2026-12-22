use crate::{Image, ImageError, ImageView, PixelFormat};

/// Adds matching images channel by channel, saturating at 255.
pub fn add(a: ImageView<'_>, b: ImageView<'_>) -> Result<Image, ImageError> {
    combine(a, b, BinaryOp::Add)
}

/// Pointwise operations on matching images, treating alpha independently.
#[derive(Clone, Copy, Debug)]
pub enum BinaryOp {
    Add,
    Subtract,
    AbsoluteDifference,
    /// Scale a product by 1/255 and round to nearest.
    Multiply,
    /// Scale a quotient by 255 and saturate. A zero divisor produces zero.
    Divide,
    Min,
    Max,
    And,
    Or,
    Xor,
    /// The fraction of the second image, between zero and one inclusive.
    Blend(f64),
}

/// Combine two strided views. Addition and subtraction saturate.
pub fn combine(a: ImageView<'_>, b: ImageView<'_>, op: BinaryOp) -> Result<Image, ImageError> {
    use BinaryOp::*;
    if matches!(op,Blend(f) if !(0.0..=1.0).contains(&f)) {
        return Err(ImageError::InvalidParameter);
    }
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
            *dst = match op {
                Add => left.saturating_add(right),
                Subtract => left.saturating_sub(right),
                AbsoluteDifference => left.abs_diff(right),
                Multiply => ((u16::from(left) * u16::from(right) + 127) / 255) as u8,
                Divide => {
                    let d = u16::from(right);
                    (u16::from(left) * 255 + d / 2)
                        .checked_div(d)
                        .unwrap_or(0)
                        .min(255) as u8
                }
                Min => left.min(right),
                Max => left.max(right),
                And => left & right,
                Or => left | right,
                Xor => left ^ right,
                Blend(t) => (f64::from(left) * (1. - t) + f64::from(right) * t).round() as u8,
            };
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

#[test]
fn combines_pixels_with_saturation_and_zero_divisors() {
    use BinaryOp::*;
    let a = ImageView::from_bytes(2, 2, PixelFormat::Gray8, 3, &[10, 255, 99, 0, 128]).unwrap();
    let b = ImageView::from_bytes(2, 2, PixelFormat::Gray8, 2, &[20, 0, 255, 255]).unwrap();
    for (op, expected) in [
        (Subtract, [0, 255, 0, 0]),
        (Multiply, [1, 0, 0, 128]),
        (Divide, [128, 0, 0, 128]),
        (Xor, [30, 255, 255, 127]),
        (Blend(0.5), [15, 128, 128, 192]),
        (AbsoluteDifference, [10, 255, 255, 127]),
    ] {
        assert_eq!(combine(a, b, op).unwrap().as_bytes(), expected);
    }
    assert!(combine(a, b, Blend(f64::NAN)).is_err());
    assert!(combine(a, b.crop(0, 0, 1, 1).unwrap(), And).is_err());
}
