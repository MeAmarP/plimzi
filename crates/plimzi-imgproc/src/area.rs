use plimzi_core::{Image, ImageError, ImageView};

// Express each source pixel in units of 1 / target so even fractional
// contributions to a destination cell have exact integer weights.
fn span(i: usize, source: usize, target: usize) -> impl Iterator<Item = (usize, u128)> {
    let step = target as u128;
    let left = i as u128 * source as u128;
    let right = left + source as u128;
    let first = (left / step) as usize;
    let end = right.div_ceil(step) as usize;
    (first..end).map(move |j| {
        let start = j as u128 * step;
        (j, right.min(start + step) - left.max(start))
    })
}

/// Reduce an image by averaging the exact area covered by each output pixel.
/// Channels (including alpha) are independent. Round once, with ties upward.
/// Reject enlargement along either axis.
pub fn resize_area(input: ImageView<'_>, width: usize, height: usize) -> Result<Image, ImageError> {
    if width > input.width() || height > input.height() {
        return Err(ImageError::InvalidParameter);
    }
    let mut output = Image::zeros(width, height, input.format())?;
    let c = input.format().channels();
    let area = input.width() as u128 * input.height() as u128;
    for (i, pixel) in output.as_bytes_mut().chunks_exact_mut(c).enumerate() {
        let mut sums = [0u128; 4];
        for (y, wy) in span(i / width, input.height(), height) {
            let row = input.row(y).unwrap();
            for (x, wx) in span(i % width, input.width(), width) {
                for k in 0..c {
                    sums[k] += u128::from(row[x * c + k]) * wx * wy;
                }
            }
        }
        for k in 0..c {
            pixel[k] = ((sums[k] + area / 2) / area) as u8;
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::PixelFormat;

    #[test]
    fn averages_partial_cells_and_skips_row_padding() {
        let v = ImageView::from_bytes(3, 2, PixelFormat::Gray8, 4, &[0, 30, 90, 255, 6, 36, 96])
            .unwrap();
        assert_eq!(resize_area(v, 2, 1).unwrap().as_bytes(), [13, 73]);
        assert_eq!(
            resize_area(v, 3, 2).unwrap().as_bytes(),
            [0, 30, 90, 6, 36, 96]
        );
        assert_eq!(resize_area(v, 0, 1), Err(ImageError::EmptyDimensions));
        assert_eq!(resize_area(v, 4, 1), Err(ImageError::InvalidParameter));
    }

    #[test]
    fn averages_color_and_alpha_with_ties_upward() {
        let v = ImageView::from_bytes(
            2,
            1,
            PixelFormat::Rgba8,
            8,
            &[0, 30, 90, 255, 255, 40, 90, 0],
        )
        .unwrap();
        assert_eq!(resize_area(v, 1, 1).unwrap().as_bytes(), [128, 35, 90, 128]);
    }
}
