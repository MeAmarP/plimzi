//! Scalar photo restoration, exposure fusion and translated panoramas.
#![forbid(unsafe_code)]
use plimzi_core::{Image, ImageError, ImageView, PixelFormat};
pub mod stitching;

fn same(a: ImageView<'_>, b: ImageView<'_>) -> Result<(), ImageError> {
    if (a.width(), a.height(), a.format()) != (b.width(), b.height(), b.format()) {
        return Err(ImageError::ShapeMismatch);
    }
    Ok(())
}

/// Per-channel 3×3 median denoising with edge replication.
pub fn median(input: ImageView<'_>) -> Result<Image, ImageError> {
    let (w, h, c) = (input.width(), input.height(), input.format().channels());
    let mut out = Image::zeros(w, h, input.format())?;
    for (i, dst) in out.as_bytes_mut().iter_mut().enumerate() {
        let (x, y) = (i / c % w, i / c / w);
        let mut sample = [0; 9];
        for (j, s) in sample.iter_mut().enumerate() {
            let u = (x + j % 3).saturating_sub(1).min(w - 1);
            let v = (y + j / 3).saturating_sub(1).min(h - 1);
            *s = input.row(v).unwrap()[u * c + i % c];
        }
        *dst = *sample.select_nth_unstable(4).1;
    }
    Ok(out)
}

/// Fills nonzero Gray8 mask pixels from the nearest known sample by Manhattan
/// distance. Ties prefer earlier seeds in raster order. Rejects all-missing masks.
pub fn inpaint(input: ImageView<'_>, mask: ImageView<'_>) -> Result<Image, ImageError> {
    let (w, h, c) = (input.width(), input.height(), input.format().channels());
    if (mask.width(), mask.height(), mask.format()) != (w, h, PixelFormat::Gray8) {
        return Err(ImageError::ShapeMismatch);
    }
    let mut out = Image::zeros(w, h, input.format())?;
    out.view_mut().copy_from(input)?;
    let mut flags = Image::zeros(w, h, PixelFormat::Gray8)?;
    flags.view_mut().copy_from(mask)?;
    let unknown = flags.as_bytes_mut();
    let mut queue = std::collections::VecDeque::new();
    queue
        .try_reserve(w * h)
        .map_err(|_| ImageError::AllocationFailed)?;
    for (i, &m) in unknown.iter().enumerate() {
        if m == 0 {
            queue.push_back(i);
        }
    }
    if queue.is_empty() {
        return Err(ImageError::InvalidParameter);
    }
    while let Some(i) = queue.pop_front() {
        let (x, y) = (i % w, i / w);
        for (u, v) in [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ] {
            if u < w && v < h && unknown[v * w + u] != 0 {
                let j = v * w + u;
                unknown[j] = 0;
                out.as_bytes_mut().copy_within(i * c..(i + 1) * c, j * c);
                queue.push_back(j);
            }
        }
    }
    Ok(out)
}

/// Fuses aligned Gray8 or RGB8 exposures with per-pixel triangular weights
/// favoring midtones. Rounds each channel to nearest.
pub fn fuse(inputs: &[ImageView<'_>]) -> Result<Image, ImageError> {
    let &first = inputs.first().ok_or(ImageError::InvalidParameter)?;
    if first.format() == PixelFormat::Rgba8 {
        return Err(ImageError::UnsupportedFormat);
    }
    for &image in inputs {
        same(first, image)?;
    }
    let (w, h, c) = (first.width(), first.height(), first.format().channels());
    let mut out = Image::zeros(w, h, first.format())?;
    for (i, dst) in out.as_bytes_mut().chunks_exact_mut(c).enumerate() {
        let mut sums = [0u128; 3];
        let mut total = 0;
        for image in inputs {
            let start = i % w * c;
            let pixel = &image.row(i / w).unwrap()[start..start + c];
            let weight = pixel
                .iter()
                .map(|&v| 1 + u128::from(v.min(255 - v)))
                .sum::<u128>();
            total += weight;
            for (s, &v) in sums.iter_mut().zip(pixel) {
                *s += weight * u128::from(v);
            }
        }
        for (v, s) in dst.iter_mut().zip(sums) {
            *v = ((s + total / 2) / total) as u8;
        }
    }
    Ok(out)
}

/// Global Reinhard curve x/(1+x) on nonnegative linear luminance.
pub fn tonemap(
    width: usize,
    height: usize,
    luminance: &[f32],
    exposure: f32,
) -> Result<Image, ImageError> {
    if Image::byte_len(width, height, PixelFormat::Gray8)? != luminance.len() {
        return Err(ImageError::InvalidBufferLength);
    }
    if !exposure.is_finite()
        || exposure <= 0.
        || luminance.iter().any(|&v| v < 0. || !v.is_finite())
    {
        return Err(ImageError::InvalidParameter);
    }
    let mut out = Image::zeros(width, height, PixelFormat::Gray8)?;
    for (dst, &v) in out.as_bytes_mut().iter_mut().zip(luminance) {
        let x = f64::from(v) * f64::from(exposure);
        *dst = (255. * x / (1. + x)).round() as u8;
    }
    Ok(out)
}

/// Peak signal-to-noise ratio in dB over all channels. Identical images yield infinity.
pub fn psnr(a: ImageView<'_>, b: ImageView<'_>) -> Result<f64, ImageError> {
    same(a, b)?;
    let mut sum = 0u128;
    for y in 0..a.height() {
        for (&v, &u) in a.row(y).unwrap().iter().zip(b.row(y).unwrap()) {
            sum += u128::from(v.abs_diff(u)).pow(2);
        }
    }
    let n = a.width() * a.height() * a.format().channels();
    Ok(10. * (65025. * n as f64 / sum as f64).log10())
}

#[test]
fn repairs_impulse_and_measures_quality() {
    let a = ImageView::from_bytes(3, 1, PixelFormat::Gray8, 3, &[1, 255, 1]).unwrap();
    let b = ImageView::from_bytes(3, 1, PixelFormat::Gray8, 3, &[1; 3]).unwrap();
    let mask = ImageView::from_bytes(3, 1, PixelFormat::Gray8, 3, &[0, 1, 0]).unwrap();
    assert_eq!(inpaint(a, mask).unwrap().as_bytes(), [1; 3]);
    assert_eq!(inpaint(a, b), Err(ImageError::InvalidParameter));
    assert_eq!(median(a).unwrap().as_bytes(), [1; 3]);
    assert!(psnr(a, b).unwrap() < 5.);
    assert_eq!(psnr(b, b), Ok(f64::INFINITY));
    assert_eq!(fuse(&[a, b]).unwrap().as_bytes(), [1, 86, 1]);
    assert_eq!(tonemap(2, 1, &[0., 1.], 1.).unwrap().as_bytes(), [0, 128]);
}
