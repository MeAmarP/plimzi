//! Local enhancement, restoration and signed derivatives on Gray8 images.
pub use crate::means::{Mean, mean_filter};
use crate::{filled, gaussian_plane, require_gray};
use plimzi_core::{Image, ImageError, ImageView};

/// Local statistics use a clipped square of side 2 × radius + 1.
#[derive(Clone, Copy, Debug)]
pub enum Local {
    Mean,
    /// White when the sample exceeds the local mean minus the offset.
    Threshold(f64),
    /// Threshold at mean × (1 + k × (standard deviation / range − 1)).
    Sauvola {
        k: f64,
        range: f64,
    },
    /// Adaptive local noise reduction. Supply noise variance in gray levels squared.
    Wiener(f64),
    /// Scale the local deviation by a fixed gain, retaining the local mean.
    Contrast(f64),
}

/// Use sliding column sums and squared sums. Work is linear in the number
/// of pixels, with auxiliary storage proportional to the image width.
pub fn local(input: ImageView<'_>, radius: usize, method: Local) -> Result<Image, ImageError> {
    require_gray(input)?;
    use Local::*;
    let valid = match method {
        Mean => true,
        Threshold(offset) => offset.is_finite(),
        Sauvola { k, range } => {
            k.is_finite() && range.is_finite() && range > 0. && (k / range * 256.).is_finite()
        }
        Wiener(v) | Contrast(v) => v.is_finite() && v >= 0.,
    };
    if !valid {
        return Err(ImageError::InvalidParameter);
    }
    let (w, h) = (input.width(), input.height());
    let mut out = Image::zeros(w, h, input.format())?;
    let mut cols = filled(w, (0u128, 0u128))?;
    let add_row = |y: usize, add: bool, cols: &mut [(u128, u128)]| {
        for ((s, q), &p) in cols.iter_mut().zip(input.row(y).unwrap()) {
            let v = u128::from(p);
            if add {
                *s += v;
                *q += v * v;
            } else {
                *s -= v;
                *q -= v * v;
            }
        }
    };
    for y in 0..h {
        if y == 0 {
            for j in 0..=radius.min(h - 1) {
                add_row(j, true, &mut cols);
            }
        } else if y.saturating_add(radius) < h {
            add_row(y + radius, true, &mut cols);
        }
        if y > radius {
            add_row(y - radius - 1, false, &mut cols);
        }
        let rows = y.saturating_add(radius).min(h - 1) + 1 - y.saturating_sub(radius);
        let mut sum = 0u128;
        let mut sq = 0u128;
        let mut right = 0;
        for (x, &sample) in input.row(y).unwrap().iter().enumerate() {
            while right <= x.saturating_add(radius).min(w - 1) {
                sum += cols[right].0;
                sq += cols[right].1;
                right += 1;
            }
            if x > radius {
                sum -= cols[x - radius - 1].0;
                sq -= cols[x - radius - 1].1;
            }
            let count = (rows * (right - x.saturating_sub(radius))) as f64;
            let mean = sum as f64 / count;
            let variance = (sq as f64 / count - mean * mean).max(0.);
            let v = f64::from(sample);
            let binary = |cutoff| if v > cutoff { 255. } else { 0. };
            let value = match method {
                Mean => mean,
                Threshold(c) => binary(mean - c),
                Sauvola { k, range } => binary(mean * (1. + k * (variance.sqrt() / range - 1.))),
                Wiener(noise) => {
                    if variance > noise {
                        v - noise / variance * (v - mean)
                    } else {
                        mean
                    }
                }
                Contrast(gain) => mean + gain * (v - mean),
            };
            out.as_bytes_mut()[y * w + x] = value.round() as u8;
        }
    }
    Ok(out)
}

/// Rank statistics on a replicated square, including repeated edge samples.
#[derive(Clone, Copy, Debug)]
pub enum Order {
    Minimum,
    Maximum,
    Median,
    Midpoint,
    /// Remove this many samples from each tail before averaging.
    TrimmedMean(usize),
    /// Increase the window until its median lies strictly between its
    /// extrema. Retain an interior center value, otherwise use the median.
    AdaptiveMedian,
}

pub fn order_filter(
    input: ImageView<'_>,
    radius: usize,
    method: Order,
) -> Result<Image, ImageError> {
    require_gray(input)?;
    if radius > 128 {
        return Err(ImageError::InvalidParameter);
    }
    let area = (2 * radius + 1).pow(2);
    if matches!(method, Order::TrimmedMean(t) if t>area/2) {
        return Err(ImageError::InvalidParameter);
    }
    let (w, h) = (input.width(), input.height());
    let mut out = Image::zeros(w, h, input.format())?;
    for (i, dst) in out.as_bytes_mut().iter_mut().enumerate() {
        let (x, y) = (i % w, i / w);
        let pixel = |dx: isize, dy: isize| {
            input.row(y.saturating_add_signed(dy).min(h - 1)).unwrap()
                [x.saturating_add_signed(dx).min(w - 1)]
        };
        let center = pixel(0, 0);
        let mut bins = [0usize; 256];
        bins[center as usize] = 1;
        let (mut lo, mut hi) = (center, center);
        for r in 0..=radius as isize {
            let mut visit = |v: u8| {
                bins[v as usize] += 1;
                lo = lo.min(v);
                hi = hi.max(v);
            };
            for t in -r..r {
                visit(pixel(t, -r));
                visit(pixel(r, t));
                visit(pixel(-t, r));
                visit(pixel(-r, -t));
            }
            if r != radius as isize && !matches!(method, Order::AdaptiveMedian) {
                continue;
            }
            let count = (2 * r + 1).pow(2) as usize;
            let median = || {
                let mut total = 0;
                bins.iter()
                    .position(|&n| {
                        total += n;
                        total > count / 2
                    })
                    .unwrap() as u8
            };
            *dst = match method {
                Order::Minimum => lo,
                Order::Maximum => hi,
                Order::Midpoint => ((u16::from(lo) + u16::from(hi)).div_ceil(2)) as u8,
                Order::Median => median(),
                Order::AdaptiveMedian => {
                    let m = median();
                    if lo < m && m < hi {
                        if lo < center && center < hi {
                            center
                        } else {
                            m
                        }
                    } else if r == radius as isize {
                        m
                    } else {
                        continue;
                    }
                }
                Order::TrimmedMean(t) => {
                    let (mut rank, mut sum) = (0, 0);
                    for (v, n) in bins.iter().enumerate() {
                        let next = rank + n;
                        sum += v * next.min(count - t).saturating_sub(rank.max(t));
                        rank = next;
                    }
                    ((sum + count / 2 - t) / (count - 2 * t)) as u8
                }
            };
            break;
        }
    }
    Ok(out)
}

/// Four-neighbor Laplacian with replicated borders. Preserve negative
/// responses in a signed, packed plane for sharpening or zero crossings.
pub fn laplacian(input: ImageView<'_>) -> Result<Vec<i16>, ImageError> {
    require_gray(input)?;
    let (w, h) = (input.width(), input.height());
    let mut out = filled(w * h, 0i16)?;
    for y in 0..h {
        let [a, b, c] = [y.saturating_sub(1), y, (y + 1).min(h - 1)].map(|j| input.row(j).unwrap());
        for x in 0..w {
            out[y * w + x] = i16::from(a[x])
                + i16::from(c[x])
                + i16::from(b[x.saturating_sub(1)])
                + i16::from(b[(x + 1).min(w - 1)])
                - 4 * i16::from(b[x]);
        }
    }
    Ok(out)
}

/// Add gain times the Gaussian high-frequency residual. Clip only once.
pub fn unsharp(input: ImageView<'_>, sigma: f64, gain: f64) -> Result<Image, ImageError> {
    require_gray(input)?;
    if !gain.is_finite() || gain < 0. {
        return Err(ImageError::InvalidParameter);
    }
    let (w, h) = (input.width(), input.height());
    let mut samples = filled(w * h, 0.)?;
    for (y, chunk) in samples.chunks_exact_mut(w).enumerate() {
        for (v, &b) in chunk.iter_mut().zip(input.row(y).unwrap()) {
            *v = f64::from(b);
        }
    }
    let blurred = gaussian_plane(&samples, w, sigma)?;
    let mut out = Image::zeros(w, h, input.format())?;
    for ((dst, p), low) in out.as_bytes_mut().iter_mut().zip(samples).zip(blurred) {
        *dst = (p + gain * (p - low)).round() as u8;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::PixelFormat::Gray8;
    #[test]
    fn clipped_windows_include_only_active_pixels() {
        let v = ImageView::from_bytes(3, 2, Gray8, 4, &[0, 30, 90, 255, 6, 36, 96]).unwrap();
        assert_eq!(
            local(v, 1, Local::Mean).unwrap().as_bytes(),
            [18, 43, 63, 18, 43, 63]
        );
        assert_eq!(
            local(v, usize::MAX, Local::Mean).unwrap().as_bytes(),
            [43; 6]
        );
        assert_eq!(
            local(v, 1, Local::Threshold(0.)).unwrap().as_bytes(),
            [0, 0, 255, 0, 0, 255]
        );
        assert_eq!(
            local(v, 1, Local::Wiener(0.)).unwrap().as_bytes(),
            [0, 30, 90, 6, 36, 96]
        );
        assert!(local(v, 1, Local::Wiener(-1.)).is_err());
        assert_eq!(
            local(v, 1, Local::Sauvola { k: 0., range: 128. }).unwrap(),
            local(v, 1, Local::Threshold(0.)).unwrap()
        );
    }
    #[test]
    fn restores_impulses_and_preserves_signed_derivatives() {
        let v =
            ImageView::from_bytes(3, 3, Gray8, 3, &[10, 10, 10, 10, 255, 10, 10, 10, 10]).unwrap();
        for method in [Order::Median, Order::AdaptiveMedian, Order::TrimmedMean(1)] {
            assert_eq!(order_filter(v, 1, method).unwrap().as_bytes(), [10; 9]);
        }
        assert_eq!(
            laplacian(v).unwrap(),
            [0, 245, 0, 245, -980, 245, 0, 245, 0]
        );
        assert_eq!(
            unsharp(v, 1., 0.).unwrap().as_bytes(),
            [10, 10, 10, 10, 255, 10, 10, 10, 10]
        );
        assert!(order_filter(v, 1, Order::TrimmedMean(5)).is_err());
    }
}
