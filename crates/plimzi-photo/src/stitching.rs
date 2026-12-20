//! Two-view registration for integer translation without perspective changes.
use plimzi_core::{Image, ImageError, ImageView};
use plimzi_features::{Descriptor, Detector, brief, nearest};
use plimzi_imgproc::grayscale;

type Feature = ((isize, isize), Descriptor);
fn describe(img: ImageView<'_>) -> Result<Vec<Feature>, ImageError> {
    let gray = grayscale(img)?;
    let mut list = Vec::new();
    for p in Detector::ShiTomasi.detect(gray.view(), 0.03, 500)? {
        if p.x >= 7 && p.y >= 7 && p.x + 7 < img.width() && p.y + 7 < img.height() {
            list.push(((p.x as isize, p.y as isize), brief(gray.view(), p.x, p.y)?));
        }
    }
    Ok(list)
}

/// Estimates the second view's origin in the first by mutual nearest
/// descriptors and voting. Requires three matches agreeing on a shift.
pub fn translation(
    a: ImageView<'_>,
    b: ImageView<'_>,
) -> Result<Option<(isize, isize)>, ImageError> {
    let (ap, ad): (Vec<_>, Vec<_>) = describe(a)?.into_iter().unzip();
    let (bp, bd): (Vec<_>, Vec<_>) = describe(b)?.into_iter().unzip();
    let mut votes = std::collections::BTreeMap::new();
    for (i, d) in ad.iter().enumerate() {
        if let Some((j, dist)) = nearest(d, &bd) {
            if dist <= 48 && nearest(&bd[j], &ad) == Some((i, dist)) {
                *votes
                    .entry((ap[i].0 - bp[j].0, ap[i].1 - bp[j].1))
                    .or_insert(0) += 1;
            }
        }
    }
    Ok(votes
        .into_iter()
        .filter(|&(_, n)| n >= 3)
        .max_by_key(|&(_, n)| n)
        .map(|(p, _)| p))
}

/// Blends two overlapping translated images. Channels in the overlap
/// are averaged with nearest rounding. Uncovered pixels remain zero.
pub fn blend(
    a: ImageView<'_>,
    b: ImageView<'_>,
    (dx, dy): (isize, isize),
) -> Result<Image, ImageError> {
    if a.format() != b.format() {
        return Err(ImageError::ShapeMismatch);
    }
    let (ax, ay) = (dx.min(0).unsigned_abs(), dy.min(0).unsigned_abs());
    let (bx, by) = (dx.max(0) as usize, dy.max(0) as usize);
    if ax >= b.width() || ay >= b.height() || bx >= a.width() || by >= a.height() {
        return Err(ImageError::OutOfBounds);
    }
    let w = (ax + a.width()).max(bx + b.width());
    let h = (ay + a.height()).max(by + b.height());
    let mut out = Image::zeros(w, h, a.format())?;
    out.view_mut()
        .crop(ax, ay, a.width(), a.height())?
        .copy_from(a)?;
    let c = a.format().channels();
    for y in 0..b.height() {
        let offset = ((y + by) * w + bx) * c;
        for (i, &v) in b.row(y).unwrap().iter().enumerate() {
            let dst = &mut out.as_bytes_mut()[offset + i];
            *dst = if (ax..ax + a.width()).contains(&(bx + i / c))
                && (ay..ay + a.height()).contains(&(by + y))
            {
                (u16::from(*dst) + u16::from(v)).div_ceil(2) as u8
            } else {
                v
            };
        }
    }
    Ok(out)
}

#[test]
fn recovers_overlapping_texture() {
    let mut seed = 71u32;
    let bytes = (0..64 * 40)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        })
        .collect();
    let img = Image::from_vec(64, 40, plimzi_core::PixelFormat::Gray8, bytes).unwrap();
    let a = img.view().crop(0, 0, 52, 40).unwrap();
    let b = img.view().crop(12, 0, 52, 40).unwrap();
    let shift = translation(a, b).unwrap().unwrap();
    assert_eq!(shift, (12, 0));
    assert_eq!(blend(a, b, shift).unwrap(), img);
    assert_eq!(blend(b, a, (-12, 0)).unwrap(), img);
    assert_eq!(blend(a, b, (isize::MIN, 0)), Err(ImageError::OutOfBounds));
}
