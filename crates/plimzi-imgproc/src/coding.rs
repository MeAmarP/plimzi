//! Educational Gray8 coding primitives. Store dimensions and prediction
//! mode separately. Use plimzi-imgcodecs for standard file interchange.
use crate::require_gray;
use plimzi_core::{Image, ImageError, ImageView, PixelFormat};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prediction {
    /// Code the samples directly.
    None,
    /// Subtract the left neighbor modulo 256, predicting zero at row starts.
    Left,
}

/// Encode pairs of (positive run length, value) in raster order. Runs may
/// cross rows and split at 255 samples. Noisy input can double in size.
pub fn encode_runs(
    input: ImageView<'_>,
    prediction: Prediction,
) -> Result<Vec<[u8; 2]>, ImageError> {
    require_gray(input)?;
    let mut runs: Vec<[u8; 2]> = Vec::new();
    for y in 0..input.height() {
        let mut left = 0;
        for &p in input.row(y).unwrap() {
            let value = p.wrapping_sub(left);
            if prediction == Prediction::Left {
                left = p;
            }
            if let Some([n, prev]) = runs.last_mut() {
                if *prev == value && *n < u8::MAX {
                    *n += 1;
                    continue;
                }
            }
            runs.try_reserve(1)
                .map_err(|_| ImageError::AllocationFailed)?;
            runs.push([1, value]);
        }
    }
    Ok(runs)
}

/// Check expansion length and the caller's raster byte budget before allocating.
pub fn decode_runs(
    runs: &[[u8; 2]],
    width: usize,
    height: usize,
    prediction: Prediction,
    max_bytes: usize,
) -> Result<Image, ImageError> {
    let size = width
        .checked_mul(height)
        .ok_or(ImageError::LayoutOverflow)?;
    if size > max_bytes {
        return Err(ImageError::InvalidParameter);
    }
    let mut total = 0usize;
    for &[n, _] in runs {
        let n = usize::from(n);
        if n == 0 || n > size - total {
            return Err(ImageError::InvalidBufferLength);
        }
        total += n;
    }
    if total != size {
        return Err(ImageError::InvalidBufferLength);
    }
    let mut output = Image::zeros(width, height, PixelFormat::Gray8)?;
    let mut tail = output.as_bytes_mut();
    for &[n, v] in runs {
        let (block, rest) = tail.split_at_mut(usize::from(n));
        block.fill(v);
        tail = rest;
    }
    if prediction == Prediction::Left {
        for row in output.as_bytes_mut().chunks_exact_mut(width) {
            for i in 1..width {
                row[i] = row[i].wrapping_add(row[i - 1]);
            }
        }
    }
    Ok(output)
}

/// Insert a fragile binary watermark into the least significant bit.
/// Nonzero mark pixels set the bit. Recover with `intensity::Transform::BitPlane(0)`.
/// Lossy compression or resizing can destroy this mark.
pub fn watermark(input: ImageView<'_>, mark: ImageView<'_>) -> Result<Image, ImageError> {
    require_gray(input)?;
    require_gray(mark)?;
    let (w, h) = (input.width(), input.height());
    if (w, h) != (mark.width(), mark.height()) {
        return Err(ImageError::ShapeMismatch);
    }
    let mut output = Image::zeros(w, h, PixelFormat::Gray8)?;
    for (y, row) in output.as_bytes_mut().chunks_exact_mut(w).enumerate() {
        for ((p, &src), &bit) in row
            .iter_mut()
            .zip(input.row(y).unwrap())
            .zip(mark.row(y).unwrap())
        {
            *p = (src & !1) | u8::from(bit != 0);
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use PixelFormat::Gray8;
    use Prediction::Left;
    #[test]
    fn splits_long_runs_and_resets_prediction_at_row_starts() {
        let flat = ImageView::from_bytes(256, 1, Gray8, 256, &[55; 256]).unwrap();
        assert_eq!(
            encode_runs(flat, Prediction::None).unwrap(),
            [[255, 55], [1, 55]]
        );
        let ramp =
            ImageView::from_bytes(3, 2, Gray8, 4, &[255, 254, 253, 99, 255, 254, 253]).unwrap();
        let runs = encode_runs(ramp, Left).unwrap();
        assert_eq!(runs, [[6, 255]]);
        assert_eq!(
            decode_runs(&runs, 3, 2, Left, 6).unwrap().as_bytes(),
            [255, 254, 253].repeat(2)
        );
    }
    #[test]
    fn rejects_invalid_counts_or_oversized_expansion() {
        for n in [0, 1, 3] {
            assert!(decode_runs(&[[n, 4]], 2, 1, Left, 2).is_err());
        }
        assert!(decode_runs(&[[2, 4]], 2, 1, Left, 1).is_err());
        assert!(decode_runs(&[], usize::MAX, 2, Left, 2).is_err());
    }
    #[test]
    fn mark_changes_samples_by_at_most_one() {
        let src = ImageView::from_bytes(4, 1, Gray8, 4, &[255, 0, 22, 23]).unwrap();
        let mark = ImageView::from_bytes(4, 1, Gray8, 4, &[0, 255, 0, 1]).unwrap();
        let dst = watermark(src, mark).unwrap();
        assert_eq!(dst.as_bytes(), [254, 1, 22, 23]);
        let bits = crate::intensity::Transform::BitPlane(0)
            .apply(dst.view())
            .unwrap();
        assert_eq!(bits.as_bytes(), [0, 255, 0, 255]);
    }
}
