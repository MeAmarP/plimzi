use plimzi_core::{ImageError, ImageView, PixelFormat};

fn census(view: ImageView<'_>) -> Result<Vec<u32>, ImageError> {
    let (w, h) = (view.width(), view.height());
    let mut codes = Vec::new();
    codes
        .try_reserve_exact(w * h)
        .map_err(|_| ImageError::AllocationFailed)?;
    codes.resize(w * h, 0u32);
    for y in 2..h - 2 {
        for x in 2..w - 2 {
            let center = view.row(y).unwrap()[x];
            let mut bits = 0;
            for row in y - 2..=y + 2 {
                for &v in &view.row(row).unwrap()[x - 2..=x + 2] {
                    bits = (bits << 1) | u32::from(v < center);
                }
            }
            codes[y * w + x] = bits;
        }
    }
    Ok(codes)
}

/// Rectified 5×5 Census stereo. Matches local order comparisons by Hamming
/// distance, so strictly increasing intensity changes preserve the cost.
/// Returns packed left-minus-right disparities. Borders and ties are None.
/// A unique best match can still be incorrect on occlusions.
pub fn census_stereo(
    left: ImageView<'_>,
    right: ImageView<'_>,
    max_disparity: usize,
) -> Result<Vec<Option<usize>>, ImageError> {
    let (w, h) = (left.width(), left.height());
    if (w, h) != (right.width(), right.height()) {
        return Err(ImageError::ShapeMismatch);
    }
    if left.format() != PixelFormat::Gray8 || right.format() != PixelFormat::Gray8 {
        return Err(ImageError::UnsupportedFormat);
    }
    if w < 5 || h < 5 || max_disparity > w - 5 {
        return Err(ImageError::InvalidParameter);
    }
    let a = census(left)?;
    let b = census(right)?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(w * h)
        .map_err(|_| ImageError::AllocationFailed)?;
    result.resize(w * h, None);
    for y in 2..h - 2 {
        for x in 2..w - 2 {
            let i = y * w + x;
            let mut best = u32::MAX;
            for d in 0..=max_disparity.min(x - 2) {
                let cost = (a[i] ^ b[i - d]).count_ones();
                match cost.cmp(&best) {
                    std::cmp::Ordering::Less => {
                        best = cost;
                        result[i] = Some(d);
                    }
                    std::cmp::Ordering::Equal => result[i] = None,
                    std::cmp::Ordering::Greater => {}
                }
            }
        }
    }
    Ok(result)
}

#[test]
fn recovers_shift_after_exposure_change_and_rejects_ties() {
    let data: Vec<u8> = (0..13 * 9)
        .map(|i| ((i * i + 31 * i + 5) % 119) as u8)
        .collect();
    let bright: Vec<_> = data.iter().map(|v| 2 * v + 10).collect();
    let left = ImageView::from_bytes(10, 9, PixelFormat::Gray8, 13, &data).unwrap();
    let right = ImageView::from_bytes(10, 9, PixelFormat::Gray8, 13, &bright[2..]).unwrap();
    let result = census_stereo(left, right, 4).unwrap();
    assert_eq!(result[0], None);
    assert_eq!(result[45], Some(2));
    let flat = ImageView::from_bytes(10, 9, PixelFormat::Gray8, 10, &[5; 90]).unwrap();
    assert_eq!(census_stereo(flat, flat, 4).unwrap()[45], None);
    assert!(census_stereo(flat, left, 6).is_err());
}
