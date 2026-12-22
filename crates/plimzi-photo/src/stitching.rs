//! Two-view registration for translation without perspective changes.
mod refine;
use plimzi_core::{Image, ImageError, ImageView};
use plimzi_features::{Descriptor, Detector, brief, nearest};
use plimzi_imgproc::grayscale;
pub use refine::refine_translation;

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
    assert_eq!(stitch(a, b).unwrap().unwrap(), img);
    assert_eq!(blend(a, b, shift).unwrap(), img);
    assert_eq!(blend(b, a, (-12, 0)).unwrap(), img);
    assert_eq!(blend(a, b, (isize::MIN, 0)), Err(ImageError::OutOfBounds));
}

/// Register translated views and choose a minimum-difference seam. Returns
/// None if fewer than three mutual matches agree on the translation.
pub fn stitch(a: ImageView<'_>, b: ImageView<'_>) -> Result<Option<Image>, ImageError> {
    translation(a, b)?
        .map(|shift| seam(a, b, shift))
        .transpose()
}

/// Join translated views without averaging moving objects. The seam crosses
/// the overlap perpendicular to the dominant shift. Each step may move one
/// pixel sideways. Cost is summed absolute difference over all channels.
/// Backtracking uses one byte per overlap pixel.
pub fn seam(
    a: ImageView<'_>,
    b: ImageView<'_>,
    (dx, dy): (isize, isize),
) -> Result<Image, ImageError> {
    let mut out = blend(a, b, (dx, dy))?;
    let (ax, ay) = (dx.max(0) as usize, dy.max(0) as usize);
    let (bx, by) = (dx.min(0).unsigned_abs(), dy.min(0).unsigned_abs());
    let w = (a.width() - ax).min(b.width() - bx);
    let h = (a.height() - ay).min(b.height() - by);
    let vertical = dx.unsigned_abs() >= dy.unsigned_abs();
    let (width, height, shift) = if vertical { (w, h, dx) } else { (h, w, dy) };
    let c = a.format().channels();
    let out_width = out.view().width();
    let pixels = |i: usize, j: usize| {
        let (x, y) = if vertical { (i, j) } else { (j, i) };
        let left = &a.row(y + ay).unwrap()[(x + ax) * c..][..c];
        let right = &b.row(y + by).unwrap()[(x + bx) * c..][..c];
        let offset = ((y + ay + by) * out_width + (x + ax + bx)) * c;
        (left, right, offset)
    };
    let mut parents = Vec::new();
    parents
        .try_reserve_exact(w * h)
        .map_err(|_| ImageError::AllocationFailed)?;
    let mut costs = vec![0u64; width];
    let mut next = costs.clone();
    for j in 0..height {
        for (i, cost) in next.iter_mut().enumerate() {
            let (left, right, _) = pixels(i, j);
            let error = left
                .iter()
                .zip(right)
                .map(|(&a, &b)| u64::from(a.abs_diff(b)))
                .sum::<u64>();
            let parent = (i.saturating_sub(1)..=(i + 1).min(width - 1))
                .min_by_key(|&p| (costs[p], i.abs_diff(p)))
                .unwrap();
            parents.push((parent + 1 - i) as u8);
            *cost = costs[parent].saturating_add(error);
        }
        std::mem::swap(&mut costs, &mut next);
    }
    let mut cut = (0..width)
        .min_by_key(|&i| (costs[i], i.abs_diff(width / 2)))
        .unwrap();
    for j in (0..height).rev() {
        for i in 0..width {
            let (left, right, offset) = pixels(i, j);
            let src = if (i < cut) == (shift >= 0) {
                left
            } else {
                right
            };
            out.as_bytes_mut()[offset..offset + c].copy_from_slice(src);
        }
        cut = cut + usize::from(parents[j * width + cut]) - 1;
    }
    Ok(out)
}

#[test]
fn avoids_a_ghost_across_both_seam_directions() {
    use plimzi_core::PixelFormat;
    for (w, h, shift, index) in [(6, 3, (2, 0), 3), (3, 6, (0, 2), 9)] {
        let mut a = Image::zeros(w, h, PixelFormat::Rgb8).unwrap();
        let b = a.clone();
        a.as_bytes_mut()[index * 3] = 255;
        let joined = seam(a.view(), b.view(), shift).unwrap();
        assert!(joined.as_bytes().iter().all(|&v| v == 0 || v == 255));
        assert_eq!(
            joined,
            seam(b.view(), a.view(), (-shift.0, -shift.1)).unwrap()
        );
        assert_ne!(joined, blend(a.view(), b.view(), shift).unwrap());
        assert!(seam(a.view(), b.view(), (isize::MAX, 0)).is_err());
        assert_eq!(stitch(b.view(), b.view()).unwrap(), None);
    }
}
