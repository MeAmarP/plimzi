//! Point operations and histogram transforms for strided Gray8 images.
pub use crate::clahe::clahe;
use crate::{filled, histogram, require_gray};
use plimzi_core::{Image, ImageError, ImageView};

/// Map intensities through a caller-defined table. Padding is never sampled.
pub fn lookup(input: ImageView<'_>, table: &[u8; 256]) -> Result<Image, ImageError> {
    require_gray(input)?;
    let mut out = Image::zeros(input.width(), input.height(), input.format())?;
    for (y, dst) in out
        .as_bytes_mut()
        .chunks_exact_mut(input.width())
        .enumerate()
    {
        for (v, &x) in dst.iter_mut().zip(input.row(y).unwrap()) {
            *v = table[x as usize];
        }
    }
    Ok(out)
}

/// Intensity transforms saturate to 0–255 and round once. Bit zero is the LSB.
#[derive(Debug, Clone, Copy)]
pub enum Transform {
    Negative,
    /// Map 0 and 255 to themselves, with a logarithmic curve between them.
    Log,
    /// Raise normalized intensities to a positive exponent.
    Gamma(f64),
    /// Clip to the given interval and stretch to the full range.
    Stretch {
        low: u8,
        high: u8,
    },
    /// Retain this inclusive intensity band as white on black.
    Slice {
        low: u8,
        high: u8,
    },
    BitPlane(u8),
    /// Uniformly spaced reconstruction levels, including both endpoints.
    Quantize(u16),
}

impl Transform {
    pub fn table(self) -> Result<[u8; 256], ImageError> {
        use Transform::*;
        match self {
            Gamma(g) if !g.is_finite() || g <= 0. => return Err(ImageError::InvalidParameter),
            Stretch { low, high } if low >= high => return Err(ImageError::InvalidParameter),
            Slice { low, high } if low > high => return Err(ImageError::InvalidParameter),
            BitPlane(bit) if bit > 7 => return Err(ImageError::InvalidParameter),
            Quantize(n) if !(2..=256).contains(&n) => return Err(ImageError::InvalidParameter),
            _ => {}
        }
        Ok(std::array::from_fn(|i| {
            let x = i as f64;
            let v = i as u8;
            match self {
                Negative => 255 - v,
                Log => (255. * x.ln_1p() / 256f64.ln()).round() as u8,
                Gamma(g) => (255. * (x / 255.).powf(g)).round() as u8,
                Stretch { low, high } => {
                    (255. * f64::from(v.saturating_sub(low)) / f64::from(high - low)).round() as u8
                }
                Slice { low, high } => 255 * u8::from((low..=high).contains(&v)),
                BitPlane(bit) => 255 * ((v >> bit) & 1),
                Quantize(n) => {
                    let steps = f64::from(n - 1);
                    ((x * steps / 255.).round() * 255. / steps).round() as u8
                }
            }
        }))
    }

    pub fn apply(self, input: ImageView<'_>) -> Result<Image, ImageError> {
        lookup(input, &self.table()?)
    }
}

fn cumulative(mut bins: [usize; 256]) -> [usize; 256] {
    for i in 1..256 {
        bins[i] += bins[i - 1];
    }
    bins
}

/// Scale the cumulative distribution after subtracting its first nonzero
/// value. A constant image keeps its original value.
pub fn equalize(input: ImageView<'_>) -> Result<Image, ImageError> {
    let cdf = cumulative(histogram(input)?);
    let min = cdf.iter().copied().find(|&n| n != 0).unwrap();
    let range = (cdf[255] - min) as u128;
    let table = std::array::from_fn(|i| {
        (cdf[i].saturating_sub(min) as u128 * 255 + range / 2)
            .checked_div(range)
            .unwrap_or(i as u128) as u8
    });
    lookup(input, &table)
}

/// Map each level to the lowest reference intensity attaining its cumulative
/// probability. Image sizes may differ. Equal input levels remain equal.
pub fn match_histogram(
    input: ImageView<'_>,
    reference: ImageView<'_>,
) -> Result<Image, ImageError> {
    let a = cumulative(histogram(input)?);
    let b = cumulative(histogram(reference)?);
    let mut j = 0;
    let table = std::array::from_fn(|i| {
        while j < 255 && (b[j] as u128 * a[255] as u128) < (a[i] as u128 * b[255] as u128) {
            j += 1;
        }
        j as u8
    });
    lookup(input, &table)
}

/// Assign the exact target counts by intensity rank, breaking ties in
/// raster order. Target counts must sum to the number of active pixels.
pub fn specify(input: ImageView<'_>, counts: &[usize; 256]) -> Result<Image, ImageError> {
    let bins = histogram(input)?;
    let n = input.width() * input.height();
    if counts.iter().try_fold(0usize, |s, &v| s.checked_add(v)) != Some(n) {
        return Err(ImageError::InvalidParameter);
    }
    let mut next = cumulative(bins);
    for (pos, count) in next.iter_mut().zip(bins) {
        *pos -= count;
    }
    let mut ranks = filled(n, 0u8)?;
    let mut start = 0;
    for (level, &len) in counts.iter().enumerate() {
        ranks[start..start + len].fill(level as u8);
        start += len;
    }
    let mut out = Image::zeros(input.width(), input.height(), input.format())?;
    for (i, dst) in out.as_bytes_mut().iter_mut().enumerate() {
        let v = input.row(i / input.width()).unwrap()[i % input.width()];
        let pos = &mut next[v as usize];
        *dst = ranks[*pos];
        *pos += 1;
    }
    Ok(out)
}

/// Empirical zero-order entropy in bits per sample.
pub fn entropy(input: ImageView<'_>) -> Result<f64, ImageError> {
    let n = (input.width() * input.height()) as f64;
    Ok(histogram(input)?
        .into_iter()
        .filter(|&k| k > 0)
        .map(|k| {
            let p = k as f64 / n;
            -p * p.log2()
        })
        .sum())
}

#[cfg(test)]
mod tests {
    use super::*;
    use Transform::*;
    use plimzi_core::PixelFormat::Gray8;
    #[test]
    fn maps_endpoints_and_checks_parameters() {
        for f in [Gamma(0.5), Log, Quantize(2), Stretch { low: 10, high: 200 }] {
            let t = f.table().unwrap();
            assert_eq!((t[0], t[255]), (0, 255));
            assert!(t.windows(2).all(|v| v[0] <= v[1]));
        }
        assert_eq!(BitPlane(7).table().unwrap()[128], 255);
        assert_eq!(Negative.table().unwrap()[30], 225);
        for f in [
            Quantize(1),
            BitPlane(8),
            Gamma(f64::NAN),
            Stretch { low: 1, high: 1 },
        ] {
            assert_eq!(f.table(), Err(ImageError::InvalidParameter));
        }
    }
    #[test]
    fn handles_padding_and_split_ties() {
        let v = ImageView::from_bytes(2, 2, Gray8, 3, &[20, 10, 99, 20, 30]).unwrap();
        let flat = ImageView::from_bytes(3, 1, Gray8, 3, &[42; 3]).unwrap();
        assert_eq!(equalize(v).unwrap().as_bytes(), [170, 0, 170, 255]);
        assert_eq!(equalize(flat).unwrap().as_bytes(), [42; 3]);
        assert_eq!(match_histogram(v, flat).unwrap().as_bytes(), [42; 4]);
        assert_eq!(entropy(v).unwrap(), 1.5);
        let mut counts = [0; 256];
        counts[0] = 2;
        counts[255] = 2;
        assert_eq!(specify(v, &counts).unwrap().as_bytes(), [0, 0, 255, 255]);
        counts[0] = usize::MAX;
        assert_eq!(specify(v, &counts), Err(ImageError::InvalidParameter));
    }
}
