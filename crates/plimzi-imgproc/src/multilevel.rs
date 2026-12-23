//! Global threshold selection for more than two intensity classes.
use crate::{filled, histogram, otsu_threshold};
use plimzi_core::{ImageError, ImageView};

/// Maximize between-class variance for 2–256 nonempty intensity classes.
/// Returns the inclusive upper level of each class except the last. A
/// pixel's class index is `cuts.partition_point(|&t| t < pixel)`.
/// Rejects images with fewer distinct levels than requested classes.
/// Ties favor the lowest final cut, then the lowest preceding cut.
pub fn multi_otsu(input: ImageView<'_>, classes: usize) -> Result<Vec<u8>, ImageError> {
    let bins = histogram(input)?;
    let mut levels = [0u8; 256];
    let mut count = [0usize; 257];
    let mut sum = [0.; 257];
    let mut n = 0;
    for (value, frequency) in bins.into_iter().enumerate() {
        if frequency > 0 {
            levels[n] = value as u8;
            count[n + 1] = count[n] + frequency;
            sum[n + 1] = sum[n] + value as f64 * frequency as f64;
            n += 1;
        }
    }
    if !(2..=n).contains(&classes) {
        return Err(ImageError::InvalidParameter);
    }
    if classes == 2 {
        return Ok(vec![otsu_threshold(input)?]);
    }
    // The global mean is fixed. Each interval contributes mass * mean².
    let score = |i: usize, j: usize| (sum[j] - sum[i]).powi(2) / (count[j] - count[i]) as f64;
    let mut best = [0.; 257];
    for (end, v) in best.iter_mut().enumerate().take(n + 1).skip(1) {
        *v = score(0, end);
    }
    let mut splits = filled(classes - 1, [0u8; 257])?;
    for (step, row) in splits.iter_mut().enumerate() {
        let k = step + 2;
        // Descending endpoints preserve the previous stage for every start.
        for end in (k..=n).rev() {
            let mut peak = f64::NEG_INFINITY;
            for (start, &prior) in best.iter().enumerate().take(end).skip(k - 1) {
                let candidate = prior + score(start, end);
                if candidate > peak {
                    peak = candidate;
                    row[end] = start as u8;
                }
            }
            best[end] = peak;
        }
    }
    let mut cuts = filled(classes - 1, 0)?;
    for (t, row) in cuts.iter_mut().zip(splits).rev() {
        n = row[n] as usize;
        *t = levels[n - 1];
    }
    Ok(cuts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::PixelFormat::Gray8;
    #[test]
    fn separates_clusters_and_handles_the_entire_byte_range() {
        let v = ImageView::from_bytes(3, 2, Gray8, 4, &[0, 1, 100, 77, 101, 254, 255]).unwrap();
        assert_eq!(multi_otsu(v, 3).unwrap(), [1, 101]);
        assert_eq!(multi_otsu(v, 2).unwrap(), [otsu_threshold(v).unwrap()]);
        for n in [0, 1, 7, usize::MAX] {
            assert!(multi_otsu(v, n).is_err());
        }
        let values = std::array::from_fn::<_, 256, _>(|i| i as u8);
        let ramp = ImageView::from_bytes(256, 1, Gray8, 256, &values).unwrap();
        assert_eq!(multi_otsu(ramp, 256).unwrap(), values[..255]);
    }
    #[test]
    fn matches_exhaustive_three_way_variance_on_small_histograms() {
        for mask in 0u32..256 {
            if mask.count_ones() < 3 {
                continue;
            }
            let pixels: Vec<u8> = (0..8)
                .filter(|i| mask & (1 << i) != 0)
                .map(|i| i * 30)
                .collect();
            let image =
                ImageView::from_bytes(pixels.len(), 1, Gray8, pixels.len(), &pixels).unwrap();
            let t = multi_otsu(image, 3).unwrap();
            let cost = |v: &[u8]| {
                let mean = v.iter().map(|&p| f64::from(p)).sum::<f64>() / v.len() as f64;
                v.iter()
                    .map(|&p| (f64::from(p) - mean).powi(2))
                    .sum::<f64>()
            };
            let error = |a, b| cost(&pixels[..a]) + cost(&pixels[a..b]) + cost(&pixels[b..]);
            let actual = error(
                pixels.partition_point(|&p| p <= t[0]),
                pixels.partition_point(|&p| p <= t[1]),
            );
            for b in 2..pixels.len() {
                for a in 1..b {
                    assert!(actual <= error(a, b) + 1e-8);
                }
            }
        }
    }
}
