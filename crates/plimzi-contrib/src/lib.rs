//! Extended imaging, quality and reconstruction algorithms.
#![forbid(unsafe_code)]
use plimzi_core::{Image, ImageError, ImageView, PixelFormat};
use plimzi_imgproc::resize_nearest;

fn gray(input: ImageView<'_>) -> Result<(), ImageError> {
    if input.format() != PixelFormat::Gray8 {
        return Err(ImageError::UnsupportedFormat);
    }
    Ok(())
}

/// Gray-world RGB white balancing. Absent channels remain zero.
/// Other gains target the mean of the three channel averages.
pub fn white_balance(input: ImageView<'_>) -> Result<Image, ImageError> {
    if input.format() != PixelFormat::Rgb8 {
        return Err(ImageError::UnsupportedFormat);
    }
    let mut out = Image::zeros(input.width(), input.height(), input.format())?;
    out.view_mut().copy_from(input)?;
    let mut sums = [0u128; 3];
    for (i, &v) in out.as_bytes().iter().enumerate() {
        sums[i % 3] += u128::from(v);
    }
    let total = sums.iter().sum::<u128>();
    for (i, v) in out.as_bytes_mut().iter_mut().enumerate() {
        let denom = 3 * sums[i % 3];
        if let Some(value) = (u128::from(*v) * total + denom / 2).checked_div(denom) {
            *v = value.min(255) as u8;
        }
    }
    Ok(out)
}

/// Applies 255*(v/255)^gamma, rounding to nearest. Alpha is preserved.
pub fn gamma(input: ImageView<'_>, exponent: f64) -> Result<Image, ImageError> {
    if !exponent.is_finite() || exponent <= 0. {
        return Err(ImageError::InvalidParameter);
    }
    let table: [u8; 256] =
        std::array::from_fn(|v| (255. * (v as f64 / 255.).powf(exponent)).round() as u8);
    let mut out = Image::zeros(input.width(), input.height(), input.format())?;
    out.view_mut().copy_from(input)?;
    for pixel in out
        .as_bytes_mut()
        .chunks_exact_mut(input.format().channels())
    {
        for v in pixel.iter_mut().take(3) {
            *v = table[*v as usize];
        }
    }
    Ok(out)
}

/// 64-bit horizontal difference hash. Resizes Gray8 to 9×8 using nearest
/// sampling. Bit zero is the top-left comparison, set if left exceeds right.
pub fn difference_hash(input: ImageView<'_>) -> Result<u64, ImageError> {
    gray(input)?;
    let small = resize_nearest(input, 9, 8)?;
    let mut hash = 0;
    for (y, row) in small.as_bytes().chunks_exact(9).enumerate() {
        for (x, p) in row.windows(2).enumerate() {
            hash |= u64::from(p[0] > p[1]) << (8 * y + x);
        }
    }
    Ok(hash)
}

/// Single-window Gray8 SSIM with population moments, K1=0.01 and K2=0.03.
/// Uses online centered sums. This is a global score, without Gaussian windows.
pub fn global_ssim(a: ImageView<'_>, b: ImageView<'_>) -> Result<f64, ImageError> {
    gray(a)?;
    gray(b)?;
    if (a.width(), a.height()) != (b.width(), b.height()) {
        return Err(ImageError::ShapeMismatch);
    }
    let (mut n, mut mx, mut my, mut xx, mut yy, mut xy) = (0., 0., 0., 0., 0., 0.);
    for row in 0..a.height() {
        for (&x, &y) in a.row(row).unwrap().iter().zip(b.row(row).unwrap()) {
            n += 1.;
            let (x, y) = (f64::from(x), f64::from(y));
            let (dx, dy) = (x - mx, y - my);
            mx += dx / n;
            my += dy / n;
            xx += dx * (x - mx);
            yy += dy * (y - my);
            xy += dx * (y - my);
        }
    }
    let c1 = 2.55f64.powi(2);
    let c2 = 7.65f64.powi(2) * n;
    Ok((2. * mx * my + c1) * (2. * xy + c2) / ((mx * mx + my * my + c1) * (xx + yy + c2)))
}

/// Zhang–Suen binary thinning. Nonzero samples are foreground. The outer
/// pixel ring is preserved. Output samples are zero or 255.
pub fn thin(mask: ImageView<'_>) -> Result<Image, ImageError> {
    let mut result = plimzi_imgproc::threshold(mask, 0)?;
    let (w, h) = (mask.width(), mask.height());
    let data = result.as_bytes_mut();
    let mut remove = Vec::new();
    loop {
        let mut changed = false;
        for phase in 0..2 {
            for y in 1..h - 1 {
                for x in 1..w - 1 {
                    let i = y * w + x;
                    if data[i] == 0 {
                        continue;
                    }
                    let p = [
                        i - w,
                        i - w + 1,
                        i + 1,
                        i + w + 1,
                        i + w,
                        i + w - 1,
                        i - 1,
                        i - w - 1,
                    ]
                    .map(|j| data[j] != 0);
                    let count = p.iter().filter(|&&v| v).count();
                    let transitions = (0..8).filter(|&j| !p[j] && p[(j + 1) % 8]).count();
                    let preserve = if phase == 0 {
                        p[2] && p[4] && (p[0] || p[6])
                    } else {
                        p[0] && p[6] && (p[2] || p[4])
                    };
                    if (2..=6).contains(&count) && transitions == 1 && !preserve {
                        remove.push(i);
                    }
                }
            }
            changed |= !remove.is_empty();
            for i in remove.drain(..) {
                data[i] = 0;
            }
        }
        if !changed {
            break;
        }
    }
    Ok(result)
}

/// Recovers projector coordinates from MSB-first Gray-code pattern pairs.
/// Each pair contains the normal and inverted brightness at one camera pixel.
/// Ambiguous or low-contrast measurements return None.
pub fn gray_coordinate(samples: &[(u8, u8)], min_contrast: u8) -> Option<u32> {
    if samples.is_empty() || samples.len() > 32 {
        return None;
    }
    let (mut index, mut bit) = (0, 0);
    for &(a, b) in samples {
        if a == b || a.abs_diff(b) < min_contrast {
            return None;
        }
        bit ^= u32::from(a > b);
        index = (index << 1) | bit;
    }
    Some(index)
}

/// Unwraps one finite phase scan line in radians using shortest successive jumps.
/// A half-turn tie follows the negative direction.
pub fn unwrap_phase(samples: &[f64]) -> Result<Vec<f64>, ImageError> {
    use std::f64::consts::{PI, TAU};
    if !samples.iter().all(|x| x.is_finite()) {
        return Err(ImageError::InvalidParameter);
    }
    let mut result = samples.to_vec();
    for i in 1..samples.len() {
        let delta = (samples[i] - samples[i - 1] + PI).rem_euclid(TAU) - PI;
        result[i] = result[i - 1] + delta;
        if !result[i].is_finite() {
            return Err(ImageError::InvalidParameter);
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn balances_cast_and_preserves_alpha() {
        let src = ImageView::from_bytes(1, 1, PixelFormat::Rgb8, 3, &[10, 20, 30]).unwrap();
        assert_eq!(white_balance(src).unwrap().as_bytes(), [20; 3]);
        let red = ImageView::from_bytes(1, 1, PixelFormat::Rgb8, 3, &[255, 0, 0]).unwrap();
        assert_eq!(white_balance(red).unwrap().as_bytes(), [85, 0, 0]);
        let rgba = ImageView::from_bytes(1, 1, PixelFormat::Rgba8, 4, &[0, 128, 255, 42]).unwrap();
        assert_eq!(gamma(rgba, 2.).unwrap().as_bytes(), [0, 64, 255, 42]);
        assert!(gamma(rgba, f64::NAN).is_err());
    }
    #[test]
    fn measures_identity_and_horizontal_order() {
        let data = [9, 8, 7, 6, 5, 4, 3, 2, 1].repeat(8);
        let a = ImageView::from_bytes(9, 8, PixelFormat::Gray8, 9, &data).unwrap();
        assert_eq!(difference_hash(a), Ok(u64::MAX));
        assert!((global_ssim(a, a).unwrap() - 1.).abs() < 1e-12);
        assert!(
            global_ssim(a, Image::zeros(9, 8, PixelFormat::Gray8).unwrap().view()).unwrap() < 0.3
        );
    }
    #[test]
    fn thinning_converges_to_the_center() {
        let mut image = Image::zeros(5, 5, PixelFormat::Gray8).unwrap();
        for y in 1..4 {
            image.view_mut().row_mut(y).unwrap()[1..4].fill(1);
        }
        let skeleton = thin(image.view()).unwrap();
        assert_eq!(skeleton.as_bytes()[12], 255);
        assert_eq!(skeleton.as_bytes().iter().filter(|&&v| v != 0).count(), 1);
        assert_eq!(thin(skeleton.view()).unwrap(), skeleton);
    }
    #[test]
    fn reconstructs_wrapped_samples_and_rejects_low_contrast() {
        let phase = unwrap_phase(&[3., -3., -2.]).unwrap();
        assert!((phase[2] + 2. - std::f64::consts::TAU).abs() < 1e-10);
        assert_eq!(
            gray_coordinate(&[(200, 1), (200, 1), (200, 1)], 20),
            Some(5)
        );
        assert_eq!(gray_coordinate(&[(20, 15)], 10), None);
    }
}

mod descriptors;
pub use descriptors::{hausdorff, hog};

pub mod datasets;

pub mod guided;
pub mod imaging;

pub mod regions;

mod color;
pub use color::ColorCorrection;

pub mod inspect;

#[cfg(feature = "fonts")]
pub mod fonts;

pub mod parts;
