use plimzi_core::{Image, ImageError, ImageView};

/// Inverse map from integer destination centers to source pixel coordinates.
/// Nearest ties round away from zero. Invalid and out-of-bounds samples are zero.
pub fn remap_nearest(
    input: ImageView<'_>,
    width: usize,
    height: usize,
    mut map: impl FnMut(usize, usize) -> (f64, f64),
) -> Result<Image, ImageError> {
    let mut output = Image::zeros(width, height, input.format())?;
    let c = input.format().channels();
    for (i, pixel) in output.as_bytes_mut().chunks_exact_mut(c).enumerate() {
        let (x, y) = map(i % width, i / width);
        let (x, y) = (x.round(), y.round());
        if x >= 0. && y >= 0. && x < input.width() as f64 && y < input.height() as f64 {
            let start = x as usize * c;
            pixel.copy_from_slice(&input.row(y as usize).unwrap()[start..start + c]);
        }
    }
    Ok(output)
}

/// Applies a destination-to-source homography with nearest sampling.
/// Affine maps have final row [0, 0, 1]. Points at infinity become zero.
pub fn warp_perspective(
    input: ImageView<'_>,
    width: usize,
    height: usize,
    inverse: [[f64; 3]; 3],
) -> Result<Image, ImageError> {
    if !inverse.iter().flatten().all(|v| v.is_finite()) {
        return Err(ImageError::InvalidParameter);
    }
    remap_nearest(input, width, height, |x, y| {
        let [u, v, w] = inverse.map(|[a, b, c]| a * x as f64 + b * y as f64 + c);
        (u / w, v / w)
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TemplateMatch {
    pub x: usize,
    pub y: usize,
    pub squared_error: u128,
}

/// Finds the first raster-order minimum of summed squared channel differences
/// over all fully contained patches. Includes alpha for RGBA.
pub fn match_template(
    input: ImageView<'_>,
    template: ImageView<'_>,
) -> Result<TemplateMatch, ImageError> {
    if input.format() != template.format()
        || input.width() < template.width()
        || input.height() < template.height()
    {
        return Err(ImageError::ShapeMismatch);
    }
    let mut best = TemplateMatch {
        x: 0,
        y: 0,
        squared_error: u128::MAX,
    };
    for y in 0..=input.height() - template.height() {
        for x in 0..=input.width() - template.width() {
            let start = x * input.format().channels();
            let mut squared_error = 0;
            for row in 0..template.height() {
                let src = &input.row(y + row).unwrap()[start..];
                for (&a, &b) in src.iter().zip(template.row(row).unwrap()) {
                    squared_error += u128::from(a.abs_diff(b)).pow(2);
                }
                if squared_error >= best.squared_error {
                    break;
                }
            }
            if squared_error < best.squared_error {
                best = TemplateMatch {
                    x,
                    y,
                    squared_error,
                };
                if squared_error == 0 {
                    return Ok(best);
                }
            }
        }
    }
    Ok(best)
}

#[test]
fn inverse_translation_and_patch_match_preserve_channels() {
    use plimzi_core::PixelFormat;
    let src = ImageView::from_bytes(1, 2, PixelFormat::Rgb8, 4, &[1, 2, 3, 255, 4, 5, 6]).unwrap();
    let moved = warp_perspective(src, 2, 2, [[1., 0., -1.], [0., 1., 0.], [0., 0., 1.]]).unwrap();
    assert_eq!(moved.as_bytes(), [0, 0, 0, 1, 2, 3, 0, 0, 0, 4, 5, 6]);
    assert_eq!(
        match_template(moved.view(), src),
        Ok(TemplateMatch {
            x: 1,
            y: 0,
            squared_error: 0
        })
    );
    assert_eq!(
        match_template(src, moved.view()),
        Err(ImageError::ShapeMismatch)
    );
    assert_eq!(
        remap_nearest(src, 1, 1, |_, _| (f64::NAN, 0.))
            .unwrap()
            .as_bytes(),
        [0; 3]
    );
}
