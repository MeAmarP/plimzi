use plimzi_core::{Image, ImageError, ImageView};

/// Compute the next pyramid level by filtering every channel with the
/// separable binomial weights `[1,4,6,4,1]` and retaining even coordinates.
/// Uses replicated edges, nearest rounding and ceiling half dimensions.
pub fn pyr_down(input: ImageView<'_>) -> Result<Image, ImageError> {
    let (w, h, c) = (input.width(), input.height(), input.format().channels());
    let mut result = Image::zeros(w.div_ceil(2), h.div_ceil(2), input.format())?;
    let weights = [1u32, 4, 6, 4, 1];
    for (y, row) in result
        .as_bytes_mut()
        .chunks_exact_mut(w.div_ceil(2) * c)
        .enumerate()
    {
        for (j, out) in row.iter_mut().enumerate() {
            let mut sum = 0;
            for (dy, wy) in weights.into_iter().enumerate() {
                let v = (2 * y + dy).saturating_sub(2).min(h - 1);
                let src = input.row(v).unwrap();
                for (dx, wx) in weights.into_iter().enumerate() {
                    let u = (2 * (j / c) + dx).saturating_sub(2).min(w - 1);
                    sum += wx * wy * u32::from(src[u * c + j % c]);
                }
            }
            *out = ((sum + 128) / 256) as u8;
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::PixelFormat;
    #[test]
    fn rounds_once_after_both_axes_and_preserves_last_odd_sample() {
        let src = ImageView::from_bytes(
            3,
            3,
            PixelFormat::Gray8,
            4,
            &[255, 0, 0, 99, 0, 0, 0, 99, 0, 0, 0],
        )
        .unwrap();
        assert_eq!(pyr_down(src).unwrap().as_bytes(), &[121, 11, 11, 1]);
        let corner = src.crop(0, 0, 1, 1).unwrap();
        assert_eq!(pyr_down(corner).unwrap().as_bytes(), &[255]);
    }
}
