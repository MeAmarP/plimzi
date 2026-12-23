//! Translation-only motion compensation and registered burst reconstruction.
use plimzi_core::{Image, ImageError, ImageView, PixelFormat};
use plimzi_imgproc::remap_nearest;

/// Integer displacement of source content relative to the reference and
/// the corrected full-size image with zero-filled exposed edges.
#[derive(Debug)]
pub struct Stabilized {
    pub shift: (isize, isize),
    pub image: Image,
}

fn search_offsets(
    radius: usize,
    mut cost: impl FnMut(isize, isize) -> Option<u128>,
) -> Option<(isize, isize)> {
    let r = radius as isize;
    let mut best = None;
    let mut minimum = u128::MAX;
    for dy in -r..=r {
        for dx in -r..=r {
            let Some(score) = cost(dx, dy) else {
                continue;
            };
            match score.cmp(&minimum) {
                std::cmp::Ordering::Less => {
                    minimum = score;
                    best = Some((dx, dy));
                }
                std::cmp::Ordering::Equal => best = None,
                std::cmp::Ordering::Greater => {}
            }
        }
    }
    best
}

/// Aligns a Gray8 frame to a fixed anchor by minimizing absolute differences
/// on the same interior for every candidate. Returns None for tied minima.
/// Suitable for small jitter on a static background.
pub fn stabilize(
    anchor: ImageView<'_>,
    frame: ImageView<'_>,
    radius: usize,
) -> Result<Option<Stabilized>, ImageError> {
    let (w, h) = (anchor.width(), anchor.height());
    if (w, h) != (frame.width(), frame.height()) {
        return Err(ImageError::ShapeMismatch);
    }
    if anchor.format() != PixelFormat::Gray8 || frame.format() != PixelFormat::Gray8 {
        return Err(ImageError::UnsupportedFormat);
    }
    if radius > (w.min(h) - 1) / 2 {
        return Err(ImageError::InvalidParameter);
    }
    let shift = search_offsets(radius, |dx, dy| {
        let mut error = 0u128;
        for y in radius..h - radius {
            let row = &anchor.row(y)?[radius..w - radius];
            let start = radius.wrapping_add_signed(dx);
            let other = &frame.row(y.wrapping_add_signed(dy))?[start..start + row.len()];
            for (&a, &b) in row.iter().zip(other) {
                error += u128::from(a.abs_diff(b));
            }
        }
        Some(error)
    });
    let Some((dx, dy)) = shift else {
        return Ok(None);
    };
    let image = remap_nearest(frame, w, h, |x, y| {
        (x as f64 + dx as f64, y as f64 + dy as f64)
    })?;
    Ok(Some(Stabilized {
        shift: (dx, dy),
        image,
    }))
}

/// Finds a 2D translation of predicted silhouette samples against a Gray8
/// binary edge mask using summed Manhattan distances. Returns None on ties,
/// absent edges, or when the whole contour cannot fit. No 3D pose fitting.
pub fn track_silhouette(
    edges: ImageView<'_>,
    points: &[(usize, usize)],
    radius: usize,
) -> Result<Option<(isize, isize)>, ImageError> {
    if edges.format() != PixelFormat::Gray8 {
        return Err(ImageError::UnsupportedFormat);
    }
    let (w, h) = (edges.width(), edges.height());
    if points.is_empty() || radius >= w.max(h) {
        return Err(ImageError::InvalidParameter);
    }
    if points.iter().any(|&(x, y)| x >= w || y >= h) {
        return Err(ImageError::OutOfBounds);
    }
    let mut distances = Vec::new();
    distances
        .try_reserve_exact(w * h)
        .map_err(|_| ImageError::AllocationFailed)?;
    distances.resize(w * h, usize::MAX);
    let mut found = false;
    for i in 0..w * h {
        let (x, y) = (i % w, i / w);
        if edges.row(y).unwrap()[x] != 0 {
            distances[i] = 0;
            found = true;
            continue;
        }
        if x > 0 {
            distances[i] = distances[i - 1].saturating_add(1);
        }
        if y > 0 {
            distances[i] = distances[i].min(distances[i - w].saturating_add(1));
        }
    }
    if !found {
        return Ok(None);
    }
    for i in (0..w * h).rev() {
        if i % w + 1 < w {
            distances[i] = distances[i].min(distances[i + 1].saturating_add(1));
        }
        if i / w + 1 < h {
            distances[i] = distances[i].min(distances[i + w].saturating_add(1));
        }
    }
    Ok(search_offsets(radius, |dx, dy| {
        let mut score = 0;
        for &(x, y) in points {
            let (u, v) = (x.checked_add_signed(dx)?, y.checked_add_signed(dy)?);
            if u >= w || v >= h {
                return None;
            }
            score += distances[v * w + u] as u128;
        }
        Some(score)
    }))
}

/// Reconstructs a 2× raster from registered half-pixel phase samples.
/// A sample at (x,y) with phase (u,v) measures output (2x+u,2y+v).
/// All four phases must be present. Repeated measurements are averaged,
/// rounding halves up. Assumes a static scene and point sampling.
pub fn super_resolution_2x(frames: &[(ImageView<'_>, (u8, u8))]) -> Result<Image, ImageError> {
    let &(first, _) = frames.first().ok_or(ImageError::InvalidParameter)?;
    let (w, h, format) = (first.width(), first.height(), first.format());
    let mut groups: [Vec<ImageView<'_>>; 4] = Default::default();
    for &(frame, (x, y)) in frames {
        if x > 1 || y > 1 {
            return Err(ImageError::InvalidParameter);
        }
        if (frame.width(), frame.height(), frame.format()) != (w, h, format) {
            return Err(ImageError::ShapeMismatch);
        }
        groups[usize::from(2 * y + x)].push(frame);
    }
    if groups.iter().any(Vec::is_empty) {
        return Err(ImageError::InvalidParameter);
    }
    let mut output = Image::zeros(w * 2, h * 2, format)?;
    let c = format.channels();
    for (phase, group) in groups.iter().enumerate() {
        let count = group.len() as u128;
        for y in 0..h {
            let row = (2 * y + phase / 2) * w * 2;
            for x in 0..w {
                for channel in 0..c {
                    let sum = group
                        .iter()
                        .map(|frame| u128::from(frame.row(y).unwrap()[x * c + channel]))
                        .sum::<u128>();
                    output.as_bytes_mut()[(row + 2 * x + phase % 2) * c + channel] =
                        ((sum + count / 2) / count) as u8;
                }
            }
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn removes_jitter_and_tracks_a_shifted_outline() {
        let mut anchor = Image::zeros(9, 7, PixelFormat::Gray8).unwrap();
        let points = [(2, 2), (2, 3), (3, 3), (4, 3), (4, 2)];
        for (x, y) in points {
            anchor.as_bytes_mut()[y * 9 + x] = 255;
        }
        let shifted =
            remap_nearest(anchor.view(), 9, 7, |x, y| (x as f64 - 2., y as f64 + 1.)).unwrap();
        let fit = stabilize(anchor.view(), shifted.view(), 2)
            .unwrap()
            .unwrap();
        assert_eq!(fit.shift, (2, -1));
        assert_eq!(fit.image, anchor);
        assert_eq!(
            track_silhouette(shifted.view(), &points, 2),
            Ok(Some((2, -1)))
        );
        let flat = Image::zeros(9, 7, PixelFormat::Gray8).unwrap();
        assert!(stabilize(flat.view(), flat.view(), 1).unwrap().is_none());
        assert_eq!(track_silhouette(flat.view(), &points, 2), Ok(None));
        assert!(stabilize(flat.view(), flat.view(), usize::MAX).is_err());
    }
    #[test]
    fn reconstructs_four_phases_and_averages_repeats() {
        let src = ImageView::from_bytes(
            2,
            4,
            PixelFormat::Gray8,
            3,
            &[1, 3, 0, 2, 4, 0, 5, 7, 0, 6, 8],
        )
        .unwrap();
        let mut frames = Vec::new();
        for i in 0..4 {
            frames.push((
                src.crop(0, i, 2, 1).unwrap(),
                ((i % 2) as u8, (i / 2) as u8),
            ));
        }
        assert_eq!(
            super_resolution_2x(&frames).unwrap().as_bytes(),
            [1, 2, 3, 4, 5, 6, 7, 8]
        );
        assert!(super_resolution_2x(&frames[..3]).is_err());
        frames.push((frames[1].0, (0, 0)));
        assert_eq!(super_resolution_2x(&frames).unwrap().as_bytes()[0], 2);
    }
}
