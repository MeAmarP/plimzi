use crate::require_gray;
use plimzi_core::{Image, ImageError, ImageView};

#[derive(Clone, Copy, Debug)]
pub enum Mean {
    Geometric,
    Harmonic,
    /// Weight each intensity p by p^q. Positive q suppresses dark impulses,
    /// negative q suppresses bright impulses. Accepts orders from −32 to 32.
    Contraharmonic(f64),
}

/// Average a replicated Gray8 square of radius 0–128. The geometric mean
/// and negative orders give zero if the window contains any zero. Order
/// zero gives the arithmetic mean. An all-black window always stays black.
pub fn mean_filter(input: ImageView<'_>, radius: usize, method: Mean) -> Result<Image, ImageError> {
    require_gray(input)?;
    let q = match method {
        Mean::Geometric => None,
        Mean::Harmonic => Some(-1.),
        Mean::Contraharmonic(order) => Some(order),
    };
    if radius > 128 || q.is_some_and(|order| !(-32.0..=32.0).contains(&order)) {
        return Err(ImageError::InvalidParameter);
    }
    // Cache powers and logarithms once, including the limiting cases at zero.
    let terms: [(f64, f64); 256] = std::array::from_fn(|i| {
        let p = i as f64;
        match q {
            None => (p.ln(), 1.),
            Some(order) if i == 0 && order < 0. => (0., f64::INFINITY),
            Some(order) => {
                let weight = p.powf(order);
                (p * weight, weight)
            }
        }
    });
    let (w, h) = (input.width(), input.height());
    let mut output = Image::zeros(w, h, input.format())?;
    let r = radius as isize;
    for (i, dst) in output.as_bytes_mut().iter_mut().enumerate() {
        let (x, y) = (i % w, i / w);
        let (mut numerator, mut denominator) = (0., 0.);
        for dy in -r..=r {
            let row = input.row(y.saturating_add_signed(dy).min(h - 1)).unwrap();
            for dx in -r..=r {
                let (a, b) = terms[usize::from(row[x.saturating_add_signed(dx).min(w - 1)])];
                numerator += a;
                denominator += b;
            }
        }
        if denominator > 0. {
            let ratio = numerator / denominator;
            let value = if q.is_none() { ratio.exp() } else { ratio };
            *dst = value.round() as u8;
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use Mean::*;
    use plimzi_core::PixelFormat::Gray8;

    #[test]
    fn checks_means_against_hand_computed_values() {
        let v = ImageView::from_bytes(3, 1, Gray8, 3, &[1, 8, 64]).unwrap();
        for (method, expected) in [
            (Geometric, 8),
            (Harmonic, 3),
            (Contraharmonic(0.), 24),
            (Contraharmonic(1.), 57),
        ] {
            assert_eq!(mean_filter(v, 1, method).unwrap().as_bytes()[1], expected);
        }
    }

    #[test]
    fn handles_zeros_and_rejects_invalid_orders() {
        let v = ImageView::from_bytes(3, 1, Gray8, 3, &[0, 0, 30]).unwrap();
        for method in [Geometric, Harmonic, Contraharmonic(-2.)] {
            assert_eq!(mean_filter(v, 1, method).unwrap().as_bytes(), [0; 3]);
        }
        assert_eq!(
            mean_filter(v, 1, Contraharmonic(1.)).unwrap().as_bytes(),
            [0, 30, 30]
        );
        assert_eq!(
            mean_filter(v, 1, Contraharmonic(0.)).unwrap().as_bytes(),
            [0, 10, 20]
        );
        assert!(mean_filter(v, 1, Contraharmonic(f64::NAN)).is_err());
        assert!(mean_filter(v, 129, Harmonic).is_err());
    }
}
