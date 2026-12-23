//! Local interpolation of chessboard intersections from decoded markers.
use crate::markers::Marker;
use plimzi_core::ImageError;
use plimzi_geometry::{Point, homography, project};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Corner {
    /// Zero-based row-major index among all interior board intersections.
    pub id: usize,
    /// Coordinates in square lengths from the outer top-left board corner.
    pub grid: [usize; 2],
    /// Interpolated pixel center in the input marker coordinate system.
    pub pixel: Point,
}

/// Estimate ChArUco corners for a board of `[columns, rows]` squares.
/// The upper-left square is black. White squares contain centered, upright
/// markers numbered from zero in row-major order. `ratio` is marker side
/// length (including its black border) divided by square side length.
///
/// Each marker predicts the four corners of its square by homography.
/// Return the midpoint only when both adjacent markers predict the same
/// intersection within `max_gap` pixels. Results are ordered by corner ID.
/// Missing markers leave gaps. This does not refine corners against an image.
///
/// Reject invalid dimensions, repeated or out-of-board IDs, non-clockwise
/// or degenerate marker quads and projections crossing the horizon.
pub fn interpolate(
    markers: &[Marker],
    [cols, rows]: [usize; 2],
    ratio: f64,
    max_gap: f64,
) -> Result<Vec<Corner>, ImageError> {
    let invalid = ImageError::InvalidParameter;
    let cells = cols.checked_mul(rows).ok_or(invalid)?;
    if cols < 2 || rows < 2 || !(0. < ratio && ratio < 1.) || !max_gap.is_finite() || max_gap < 0. {
        return Err(invalid);
    }
    let lo = (1. - ratio) / 2.;
    let hi = 1. - lo;
    let inner = [[lo, lo], [hi, lo], [hi, hi], [lo, hi]];
    let mut squares = BTreeMap::new();
    for marker in markers {
        if marker.id >= cells / 2 {
            return Err(invalid);
        }
        // Each pair of cells contains one white square. For even widths,
        // odd rows start on white. For odd widths the linear parity suffices.
        let first = 2 * marker.id;
        let cell = first + usize::from(cols % 2 == 1 || (first / cols) % 2 == 0);
        let (x, y) = (cell % cols, cell / cols);
        let [a, b, c, _] = marker.corners;
        let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if !cross.is_finite() || cross <= 0. {
            return Err(invalid);
        }
        let h =
            homography(std::array::from_fn(|i| (inner[i], marker.corners[i]))).ok_or(invalid)?;
        let mut outer = [[0., 0.]; 4];
        for (corner, [u, v]) in outer
            .iter_mut()
            .zip([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
        {
            if h[2][0] * u + h[2][1] * v + 1. <= 0. {
                return Err(invalid);
            }
            *corner = project(h, [u, v]).ok_or(invalid)?;
        }
        if squares.insert((x, y), outer).is_some() {
            return Err(invalid);
        }
    }

    // Visit each diagonal pair once, from the marker on its left.
    let mut corners = Vec::new();
    for (&(x, y), points) in &squares {
        for (row, left, right, line) in [(y.checked_sub(1), 1, 3, y), (Some(y + 1), 2, 0, y + 1)] {
            let Some(other) = row.and_then(|r| squares.get(&(x + 1, r))) else {
                continue;
            };
            let [u, v] = points[left];
            let [s, t] = other[right];
            if (u - s).hypot(v - t) <= max_gap {
                corners.push(Corner {
                    id: (line - 1) * (cols - 1) + x,
                    grid: [x + 1, line],
                    pixel: [u.midpoint(s), v.midpoint(t)],
                });
            }
        }
    }
    corners.sort_unstable_by_key(|c| c.id);
    Ok(corners)
}
