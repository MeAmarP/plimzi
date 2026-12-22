//! Discrete parametric active contours.
use crate::require_gray;
use plimzi_core::{ImageError, ImageView};

type Point = (usize, usize);

/// Fit a closed polygon to a Gray8 edge-strength map. Supply distinct
/// adjacent pixel centers without repeating the first vertex. Each sweep
/// visits vertices in order and tries their eight neighbors. Minimize
/// tension times squared segment lengths plus rigidity times squared
/// second differences minus the edge strengths (0–255). Nonnegative
/// weights. A local method that permits self-intersections.
pub fn fit(
    edges: ImageView<'_>,
    initial: &[Point],
    tension: f64,
    rigidity: f64,
    sweeps: usize,
) -> Result<Vec<Point>, ImageError> {
    require_gray(edges)?;
    let n = initial.len();
    if n < 3
        || sweeps == 0
        || [tension, rigidity]
            .iter()
            .any(|&v| !v.is_finite() || v < 0.)
        || initial.iter().enumerate().any(|(i, &(x, y))| {
            x >= edges.width() || y >= edges.height() || initial[(i + 1) % n] == (x, y)
        })
    {
        return Err(ImageError::InvalidParameter);
    }
    let mut points = crate::filled(n, (0, 0))?;
    points.copy_from_slice(initial);
    let norm = |x: f64, y: f64| x * x + y * y;
    let dist = |a: Point, b: Point| norm(a.0 as f64 - b.0 as f64, a.1 as f64 - b.1 as f64);
    let bend = |a: Point, b: Point, c: Point| {
        norm(
            a.0 as f64 + c.0 as f64 - 2. * b.0 as f64,
            a.1 as f64 + c.1 as f64 - 2. * b.1 as f64,
        )
    };
    for _ in 0..sweeps {
        let mut moved = false;
        for i in 0..n {
            let a = points[(i + n - 2) % n];
            let b = points[(i + n - 1) % n];
            let c = points[(i + 1) % n];
            let d = points[(i + 2) % n];
            // Moving p affects two segments and three bends.
            let cost = |p: Point| {
                tension * (dist(b, p) + dist(p, c))
                    + rigidity * (bend(a, b, p) + bend(b, p, c) + bend(p, c, d))
                    - f64::from(edges.row(p.1).unwrap()[p.0])
            };
            let (x, y) = points[i];
            let mut best = cost((x, y));
            if !best.is_finite() {
                return Err(ImageError::InvalidParameter);
            }
            for v in y.saturating_sub(1)..=(y + 1).min(edges.height() - 1) {
                for u in x.saturating_sub(1)..=(x + 1).min(edges.width() - 1) {
                    let p = (u, v);
                    if p == b || p == c {
                        continue;
                    }
                    let score = cost(p);
                    if score < best {
                        points[i] = p;
                        best = score;
                        moved = true;
                    }
                }
            }
        }
        if !moved {
            break;
        }
    }
    Ok(points)
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::PixelFormat::Gray8;
    #[test]
    fn snaps_to_corners_with_small_smoothing_cost() {
        let mut pixels = [0; 30];
        for i in [0, 4, 24, 28] {
            pixels[i] = 255;
        }
        let map = ImageView::from_bytes(5, 5, Gray8, 6, &pixels).unwrap();
        let init = [(1, 1), (3, 1), (3, 3), (1, 3)];
        let result = fit(map, &init, 1., 0.1, 4).unwrap();
        assert_eq!(result, [(0, 0), (4, 0), (4, 4), (0, 4)]);
        assert_eq!(fit(map, &result, 1., 0.1, 1).unwrap(), result);
        assert!(fit(map, &init, -1., 1., 1).is_err());
        assert!(fit(map, &[(0, 0); 3], 1., 1., 1).is_err());
        assert!(fit(map, &[(0, 0), (5, 1), (2, 2)], 1., 1., 1).is_err());
    }
}
