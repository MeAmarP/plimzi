//! Distance maps, region growing, seeded watershed and active contours.
use crate::{Connectivity, filled, morphology::neighbors, require_gray};
use plimzi_core::{Image, ImageError, ImageView};
use std::{cmp::Reverse, collections::BinaryHeap};

// Lower envelope of equal-curvature parabolas. Sites with infinite
// cost cannot contribute, which also handles rows with no background.
fn transform(src: &[f64], dst: &mut [f64], sites: &mut Vec<(usize, f64)>) {
    sites.clear();
    for (q, &cost) in src.iter().enumerate() {
        if !cost.is_finite() {
            continue;
        }
        let mut start = f64::NEG_INFINITY;
        while let Some(&(p, left)) = sites.last() {
            let meet = 0.5 * (q as f64 + p as f64 + (cost - src[p]) / (q - p) as f64);
            if meet > left {
                start = meet;
                break;
            }
            sites.pop();
        }
        sites.push((q, start));
    }
    if sites.is_empty() {
        dst.fill(f64::INFINITY);
        return;
    }
    let mut k = 0;
    for (i, d) in dst.iter_mut().enumerate() {
        while k + 1 < sites.len() && sites[k + 1].1 <= i as f64 {
            k += 1;
        }
        let j = sites[k].0;
        *d = src[j] + (i.abs_diff(j) as f64).powi(2);
    }
}

/// Euclidean distances to the nearest zero pixel center, packed row-major.
/// No implicit outside background. An all-foreground image returns infinity.
/// Two separable linear-time passes, with a single final square root.
pub fn distance_transform(input: ImageView<'_>) -> Result<Vec<f64>, ImageError> {
    require_gray(input)?;
    let (w, h) = (input.width(), input.height());
    let mut data = filled(w * h, 0.)?;
    let mut src = filled(w.max(h), 0.)?;
    let mut dst = filled(h, 0.)?;
    let mut sites = Vec::new();
    sites
        .try_reserve_exact(w.max(h))
        .map_err(|_| ImageError::AllocationFailed)?;
    for (y, row) in data.chunks_exact_mut(w).enumerate() {
        for (v, &b) in src.iter_mut().zip(input.row(y).unwrap()) {
            *v = if b == 0 { 0. } else { f64::INFINITY };
        }
        transform(&src[..w], row, &mut sites);
    }
    for x in 0..w {
        for (v, &d) in src.iter_mut().zip(data[x..].iter().step_by(w)) {
            *v = d;
        }
        transform(&src[..h], &mut dst, &mut sites);
        for (v, &d) in data[x..].iter_mut().step_by(w).zip(&dst) {
            *v = d.sqrt();
        }
    }
    Ok(data)
}

/// Return a white mask of connected pixels within an inclusive gray-level
/// tolerance of the original seed at [x, y]. The reference is fixed.
pub fn grow(
    input: ImageView<'_>,
    [x, y]: [usize; 2],
    tolerance: u8,
    conn: Connectivity,
) -> Result<Image, ImageError> {
    require_gray(input)?;
    let (w, h) = (input.width(), input.height());
    let &seed = input
        .row(y)
        .and_then(|r| r.get(x))
        .ok_or(ImageError::OutOfBounds)?;
    let mut mask = Image::zeros(w, h, input.format())?;
    let pixels = mask.as_bytes_mut();
    let mut stack = vec![y * w + x];
    pixels[y * w + x] = 255;
    while let Some(i) = stack.pop() {
        for j in neighbors(i, w, h, conn) {
            if pixels[j] == 0 && input.row(j / w).unwrap()[j % w].abs_diff(seed) <= tolerance {
                stack
                    .try_reserve(1)
                    .map_err(|_| ImageError::AllocationFailed)?;
                pixels[j] = 255;
                stack.push(j);
            }
        }
    }
    Ok(mask)
}

/// Flood a Gray8 elevation map from nonzero markers. Low values fill first.
/// The priority is the maximum elevation along the path from a seed.
/// Seed order and equal-priority ties use raster order and FIFO respectively.
/// Each pixel belongs to one basin. No separate ridge label is inserted.
pub fn watershed(
    elevation: ImageView<'_>,
    markers: &[u32],
    conn: Connectivity,
) -> Result<Vec<u32>, ImageError> {
    require_gray(elevation)?;
    let (w, h) = (elevation.width(), elevation.height());
    if markers.len() != w * h {
        return Err(ImageError::ShapeMismatch);
    }
    if markers.iter().all(|&m| m == 0) {
        return Err(ImageError::InvalidParameter);
    }
    let mut labels = filled(w * h, 0)?;
    labels.copy_from_slice(markers);
    let height = |i: usize| elevation.row(i / w).unwrap()[i % w];
    let mut queue = BinaryHeap::new();
    let mut seq = 0;
    for (i, &m) in markers.iter().enumerate() {
        if m != 0 {
            queue
                .try_reserve(1)
                .map_err(|_| ImageError::AllocationFailed)?;
            queue.push(Reverse((height(i), seq, i)));
            seq += 1;
        }
    }
    while let Some(Reverse((level, _, i))) = queue.pop() {
        for j in neighbors(i, w, h, conn) {
            if labels[j] == 0 {
                labels[j] = labels[i];
                queue
                    .try_reserve(1)
                    .map_err(|_| ImageError::AllocationFailed)?;
                queue.push(Reverse((level.max(height(j)), seq, j)));
                seq += 1;
            }
        }
    }
    Ok(labels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::PixelFormat::Gray8;
    #[test]
    fn matches_brute_force_for_all_small_masks() {
        for bits in 0..512 {
            let pixels: [u8; 9] = std::array::from_fn(|i| ((bits >> i) & 1) as u8);
            let v = ImageView::from_bytes(3, 3, Gray8, 3, &pixels).unwrap();
            for (i, d) in distance_transform(v).unwrap().iter().enumerate() {
                let expected = (0..9usize)
                    .filter(|&j| pixels[j] == 0)
                    .map(|j| {
                        (((i % 3).abs_diff(j % 3).pow(2) + (i / 3).abs_diff(j / 3).pow(2)) as f64)
                            .sqrt()
                    })
                    .fold(f64::INFINITY, f64::min);
                assert_eq!(*d, expected);
            }
        }
    }
    #[test]
    fn grow_uses_seed_and_rejects_disconnected_matches() {
        let v = ImageView::from_bytes(4, 1, Gray8, 4, &[0, 5, 10, 0]).unwrap();
        assert_eq!(
            grow(v, [0, 0], 5, Connectivity::Four).unwrap().as_bytes(),
            [255, 255, 0, 0]
        );
        assert_eq!(
            grow(v, [4, 0], 1, Connectivity::Four),
            Err(ImageError::OutOfBounds)
        );
    }
    #[test]
    fn flood_respects_barriers_seeds_and_fifo_plateaus() {
        let v = ImageView::from_bytes(7, 1, Gray8, 7, &[0, 9, 1, 1, 1, 1, 0]).unwrap();
        let seeds = [5, 0, 0, 0, 0, 0, 7];
        assert_eq!(
            watershed(v, &seeds, Connectivity::Four).unwrap(),
            [5, 5, 7, 7, 7, 7, 7]
        );
        let flat = ImageView::from_bytes(7, 1, Gray8, 7, &[0; 7]).unwrap();
        assert_eq!(
            watershed(flat, &seeds, Connectivity::Four).unwrap(),
            [5, 5, 5, 5, 7, 7, 7]
        );
        assert!(watershed(flat, &[0; 7], Connectivity::Four).is_err());
        assert!(watershed(flat, &seeds[..5], Connectivity::Four).is_err());
    }
}

/// Two-phase Chan–Vese segmentation by discrete boundary descent on Gray8.
///
/// The initial mask must have both nonzero foreground and zero background.
/// Each sweep estimates one mean per phase and visits boundary pixels in
/// row-major order. A flip must reduce squared gray-level residuals plus
/// `perimeter` times the number of unlike four-neighbor pairs, with means
/// fixed during the sweep. Neither phase may disappear. No exterior penalty.
/// Stops at a local minimum or after `sweeps` passes. Returns a 0/255 mask.
pub fn chan_vese(
    input: ImageView<'_>,
    initial: ImageView<'_>,
    perimeter: f64,
    sweeps: usize,
) -> Result<Image, ImageError> {
    require_gray(input)?;
    require_gray(initial)?;
    let (w, h) = (input.width(), input.height());
    if (w, h) != (initial.width(), initial.height()) {
        return Err(ImageError::ShapeMismatch);
    }
    if !perimeter.is_finite() || perimeter < 0. || sweeps == 0 {
        return Err(ImageError::InvalidParameter);
    }
    let mut mask = crate::threshold(initial, 0)?;
    let labels = mask.as_bytes_mut();
    let mut count = [0usize; 2];
    let mut sum = [0.; 2];
    let sample = |i: usize| f64::from(input.row(i / w).unwrap()[i % w]);
    for (i, &label) in labels.iter().enumerate() {
        let phase = usize::from(label != 0);
        count[phase] += 1;
        sum[phase] += sample(i);
    }
    if count.contains(&0) {
        return Err(ImageError::InvalidParameter);
    }
    for _ in 0..sweeps {
        let mean = [sum[0] / count[0] as f64, sum[1] / count[1] as f64];
        let mut changed = false;
        for i in 0..labels.len() {
            let from = usize::from(labels[i] != 0);
            if count[from] == 1 {
                continue;
            }
            let to = 1 - from;
            let (mut same, mut other) = (0, 0);
            for j in neighbors(i, w, h, Connectivity::Four) {
                if labels[i] == labels[j] {
                    same += 1;
                } else {
                    other += 1;
                }
            }
            if other == 0 {
                continue;
            }
            let p = sample(i);
            let cost = (p - mean[to]).powi(2) - (p - mean[from]).powi(2)
                + perimeter * f64::from(same - other);
            if cost < 0. {
                labels[i] ^= 255;
                count[from] -= 1;
                count[to] += 1;
                sum[from] -= p;
                sum[to] += p;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    Ok(mask)
}

#[cfg(test)]
mod contour_tests {
    use super::*;
    use plimzi_core::PixelFormat::Gray8;

    #[test]
    fn grows_inside_a_step_and_removes_an_isolated_defect() {
        let pixels = [
            10, 200, 200, 200, 10, 0, 10, 200, 10, 200, 10, 0, 10, 200, 200, 200, 10,
        ];
        let seed = [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0];
        let image = ImageView::from_bytes(5, 3, Gray8, 6, &pixels).unwrap();
        let marker = ImageView::from_bytes(5, 3, Gray8, 6, &seed).unwrap();
        let rough = chan_vese(image, marker, 0., 10).unwrap();
        assert_eq!(rough.as_bytes()[7], 0);
        let smooth = chan_vese(image, rough.view(), 10000., 10).unwrap();
        assert_eq!(smooth.as_bytes(), [0, 255, 255, 255, 0].repeat(3));
        assert_eq!(
            chan_vese(image, smooth.view(), 10000., 1)
                .unwrap()
                .as_bytes(),
            smooth.as_bytes()
        );
    }

    #[test]
    fn rejects_missing_phase_bad_dimensions_and_parameters() {
        let v = ImageView::from_bytes(2, 1, Gray8, 2, &[0, 1]).unwrap();
        let flat = ImageView::from_bytes(2, 1, Gray8, 2, &[1, 2]).unwrap();
        let one = ImageView::from_bytes(1, 1, Gray8, 1, &[0]).unwrap();
        assert!(chan_vese(v, flat, 0., 1).is_err());
        assert!(chan_vese(v, one, 0., 1).is_err());
        assert!(chan_vese(v, v, f64::NAN, 1).is_err());
        assert!(chan_vese(v, v, 1., 0).is_err());
    }
}
