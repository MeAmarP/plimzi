//! Binary shape descriptors and Hough voting. Nonzero Gray8 samples are foreground.
use crate::{filled, require_gray};
use plimzi_core::{ImageError, ImageView};
use std::f64::consts::PI;

#[derive(Clone, Debug, PartialEq)]
pub struct Moments {
    pub area: usize,
    pub centroid: [f64; 2],
    /// Principal axis angle in radians, measured toward positive image y.
    /// Isotropic regions have no unique orientation.
    pub angle: Option<f64>,
    /// Hu's seven normalized moment invariants in conventional order.
    pub hu: [f64; 7],
}

/// Measure a binary shape at integer pixel centers. Empty masks return None.
pub fn moments(input: ImageView<'_>) -> Result<Option<Moments>, ImageError> {
    require_gray(input)?;
    let points = || {
        (0..input.height()).flat_map(|y| {
            input
                .row(y)
                .unwrap()
                .iter()
                .enumerate()
                .filter_map(move |(x, &v)| (v != 0).then_some((x as f64, y as f64)))
        })
    };
    let (mut area, mut sx, mut sy) = (0usize, 0., 0.);
    for (x, y) in points() {
        area += 1;
        sx += x;
        sy += y;
    }
    if area == 0 {
        return Ok(None);
    }
    let n = area as f64;
    let (cx, cy) = (sx / n, sy / n);
    let mut central = [0.; 7];
    for (x, y) in points() {
        let (u, v) = (x - cx, y - cy);
        for (s, z) in central.iter_mut().zip([
            u * u,
            v * v,
            u * v,
            u * u * u,
            u * v * v,
            u * u * v,
            v * v * v,
        ]) {
            *s += z;
        }
    }
    let [a, b, c, d, e, f, g] =
        std::array::from_fn(|i| central[i] / if i < 3 { n * n } else { n * n * n.sqrt() });
    let (p, q, r, s) = (d - 3. * e, 3. * f - g, d + e, f + g);
    let (t, z) = (r * (r * r - 3. * s * s), s * (3. * r * r - s * s));
    let hu = [
        a + b,
        (a - b).powi(2) + 4. * c * c,
        p * p + q * q,
        r * r + s * s,
        p * t + q * z,
        (a - b) * (r * r - s * s) + 4. * c * r * s,
        q * t - p * z,
    ];
    Ok(Some(Moments {
        area,
        centroid: [cx, cy],
        angle: ((a - b).hypot(2. * c) > f64::EPSILON * (a + b))
            .then(|| 0.5 * (2. * c).atan2(a - b)),
        hu,
    }))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Line {
    /// Signed distance from the origin, in pixels.
    pub rho: isize,
    /// Normal angle in [0, π), measured toward positive image y.
    pub theta: f64,
    pub votes: usize,
}

/// Vote for x cos(theta) + y sin(theta) = rho using one-pixel rho bins.
/// Suppress weaker 3×3 peaks, reflecting rho at the angle seam. Tied
/// neighbors favor the earlier bin. The accumulator is limited to 16M bins.
pub fn hough_lines(
    edges: ImageView<'_>,
    angles: usize,
    min_votes: usize,
    limit: usize,
) -> Result<Vec<Line>, ImageError> {
    require_gray(edges)?;
    if angles < 2 || min_votes == 0 || limit == 0 {
        return Err(ImageError::InvalidParameter);
    }
    let (w, h) = (edges.width(), edges.height());
    let radius = ((w - 1) as f64).hypot((h - 1) as f64).ceil() as usize;
    let bins = radius
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        .ok_or(ImageError::LayoutOverflow)?;
    let len = bins
        .checked_mul(angles)
        .filter(|&v| v <= 16_000_000)
        .ok_or(ImageError::InvalidParameter)?;
    let mut acc = filled(len, 0usize)?;
    let angle = |i: usize| i as f64 * PI / angles as f64;
    for (a, row) in acc.chunks_exact_mut(bins).enumerate() {
        let (s, c) = angle(a).sin_cos();
        for y in 0..h {
            for (x, &p) in edges.row(y).unwrap().iter().enumerate() {
                if p != 0 {
                    let rho = (x as f64 * c + y as f64 * s).round() as isize;
                    row[radius.wrapping_add_signed(rho)] += 1;
                }
            }
        }
    }
    let mut peaks = Vec::new();
    'candidate: for (i, &votes) in acc.iter().enumerate() {
        if votes < min_votes {
            continue;
        }
        let a = i / bins;
        let bin = i % bins;
        for j in [a.wrapping_sub(1), a, a + 1] {
            let (other, center) = if j == angles {
                (0, bins - 1 - bin)
            } else if j == usize::MAX {
                (angles - 1, bins - 1 - bin)
            } else {
                (j, bin)
            };
            for r in center.saturating_sub(1)..=(center + 1).min(bins - 1) {
                let k = other * bins + r;
                if acc[k] > votes || (acc[k] == votes && k < i) {
                    continue 'candidate;
                }
            }
        }
        peaks
            .try_reserve(1)
            .map_err(|_| ImageError::AllocationFailed)?;
        peaks.push(Line {
            rho: bin as isize - radius as isize,
            theta: angle(a),
            votes,
        });
    }
    peaks.sort_by_key(|p| std::cmp::Reverse(p.votes));
    peaks.truncate(limit);
    Ok(peaks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::PixelFormat::Gray8;
    #[test]
    fn detects_vertical_and_horizontal_lines_across_angle_seam() {
        let mut pixels = [0u8; 9 * 8];
        for i in 0..8 {
            pixels[i * 9 + 3] = 255;
        }
        pixels[4 * 9..5 * 9].fill(255);
        let v = ImageView::from_bytes(9, 8, Gray8, 9, &pixels).unwrap();
        let lines = hough_lines(v, 18, 8, 2).unwrap();
        assert_eq!(lines.len(), 2);
        assert_eq!(
            lines[0],
            Line {
                rho: 4,
                theta: PI / 2.,
                votes: 9
            }
        );
        assert_eq!(
            lines[1],
            Line {
                rho: 3,
                theta: 0.,
                votes: 8
            }
        );
        assert!(hough_lines(v, usize::MAX, 1, 2).is_err());
    }
    #[test]
    fn hu_survives_translation_and_quarter_turn() {
        let a = ImageView::from_bytes(3, 3, Gray8, 3, &[1, 0, 0, 1, 0, 0, 1, 1, 0]).unwrap();
        let b =
            ImageView::from_bytes(4, 3, Gray8, 4, &[0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0]).unwrap();
        let m = moments(a).unwrap().unwrap();
        assert_eq!(m.area, 4);
        assert_eq!(m.centroid, [0.25, 1.25]);
        let other = moments(b).unwrap().unwrap();
        for (x, y) in m.hu.iter().zip(other.hu) {
            assert!((x - y).abs() < 1e-12);
        }
        assert_eq!(
            moments(ImageView::from_bytes(1, 1, Gray8, 1, &[0]).unwrap()).unwrap(),
            None
        );
    }
}

/// Fourier magnitudes for a closed polygon such as a loop from `contours`.
/// Sample uniformly by arc length using a power of two (at least four).
/// Drop DC and normalize the remaining FFT bins to unit Euclidean norm.
/// Preserves traversal direction. Rotation, translation, uniform scaling
/// and integer sample shifts preserve magnitudes up to rounding.
pub fn fourier_descriptor(path: &[(usize, usize)], samples: usize) -> Result<Vec<f64>, ImageError> {
    if samples < 4 || !samples.is_power_of_two() || path.len() < 3 {
        return Err(ImageError::InvalidParameter);
    }
    let edge = |i: usize| {
        let (x, y) = path[i];
        let (u, v) = path[(i + 1) % path.len()];
        let dx = (u as i128 - x as i128) as f64;
        let dy = (v as i128 - y as i128) as f64;
        (dx, dy, dx.hypot(dy))
    };
    let length: f64 = (0..path.len()).map(|i| edge(i).2).sum();
    if length == 0. {
        return Err(ImageError::InvalidParameter);
    }
    let mut data = filled(samples, (0., 0.))?;
    let (mut start, mut i) = (0., 0);
    for (j, p) in data.iter_mut().enumerate() {
        let d = length * (j as f64 / samples as f64);
        while i + 1 < path.len() && start + edge(i).2 <= d {
            start += edge(i).2;
            i += 1;
        }
        let (dx, dy, len) = edge(i);
        let t = if len == 0. { 0. } else { (d - start) / len };
        *p = (
            (path[i].0 as i128 - path[0].0 as i128) as f64 + t * dx,
            (path[i].1 as i128 - path[0].1 as i128) as f64 + t * dy,
        );
    }
    plimzi_core::numeric::fft(&mut data, false)?;
    let mut out = filled(samples - 1, 0.)?;
    for (v, &(x, y)) in out.iter_mut().zip(&data[1..]) {
        *v = x.hypot(y);
    }
    let norm = out.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm == 0. {
        return Err(ImageError::InvalidParameter);
    }
    for v in &mut out {
        *v /= norm;
    }
    Ok(out)
}

#[test]
fn fourier_descriptor_ignores_pose_and_scale_but_distinguishes_aspect() {
    let a = fourier_descriptor(&[(0, 0), (3, 0), (3, 1), (0, 1), (0, 0)], 32).unwrap();
    let b = fourier_descriptor(&[(5, 8), (3, 8), (3, 2), (5, 2)], 32).unwrap();
    let square = fourier_descriptor(&[(0, 0), (1, 0), (1, 1), (0, 1)], 32).unwrap();
    assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12));
    assert!(a.iter().zip(square).any(|(x, y)| (x - y).abs() > 0.1));
    assert!(fourier_descriptor(&[(1, 1); 4], 32).is_err());
    assert!(fourier_descriptor(&[(1, 1); 4], 7).is_err());
}
