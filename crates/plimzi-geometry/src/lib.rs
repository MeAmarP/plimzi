//! Projective geometry and rectified pinhole stereo.
#![forbid(unsafe_code)]
use plimzi_core::{ImageError, ImageView, PixelFormat, numeric::Matrix};
use plimzi_imgproc::remap_nearest;
pub type Point = [f64; 2];
pub type Homography = [[f64; 3]; 3];

/// Projects a 2D point, rejecting nonfinite results and points at infinity.
pub fn project(h: Homography, [x, y]: Point) -> Option<Point> {
    let [u, v, w] = h.map(|[a, b, c]| a * x + b * y + c);
    let p = [u / w, v / w];
    p.iter().all(|v| v.is_finite()).then_some(p)
}

/// Fits four correspondences in the h33=1 chart. Rejects degenerate systems.
pub fn homography(pairs: [(Point, Point); 4]) -> Option<Homography> {
    let mut rows = [[0.; 8]; 8];
    let mut rhs = [0.; 8];
    for (i, ([x, y], [u, v])) in pairs.into_iter().enumerate() {
        rows[2 * i] = [x, y, 1., 0., 0., 0., -u * x, -u * y];
        rows[2 * i + 1] = [0., 0., 0., x, y, 1., -v * x, -v * y];
        rhs[2 * i] = u;
        rhs[2 * i + 1] = v;
    }
    let [a, b, c, d, e, f, g, h] = Matrix(rows).solve(rhs)?;
    let map = [[a, b, c], [d, e, f], [g, h, 1.]];
    Matrix(map).solve([0.; 3])?;
    for (p, _) in pairs {
        project(map, p)?;
    }
    Some(map)
}

/// Deterministic RANSAC with a fixed trial budget. Returns the best sampled
/// homography and indices within the Euclidean reprojection tolerance.
pub fn robust_homography(
    pairs: &[(Point, Point)],
    tolerance: f64,
    trials: usize,
) -> Option<(Homography, Vec<usize>)> {
    if pairs.len() < 4 || tolerance < 0. || !tolerance.is_finite() {
        return None;
    }
    let mut rng = 0x583a_0553_aac9_4ff5u64;
    let mut indices: Vec<_> = (0..pairs.len()).collect();
    let mut best = Vec::new();
    let mut result = None;
    for _ in 0..trials {
        for i in 0..4 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let j = i + rng as usize % (indices.len() - i);
            indices.swap(i, j);
        }
        let Some(map) = homography(std::array::from_fn(|i| pairs[indices[i]])) else {
            continue;
        };
        let inliers: Vec<_> = pairs
            .iter()
            .enumerate()
            .filter_map(|(i, &(p, [u, v]))| {
                let [x, y] = project(map, p)?;
                ((x - u).hypot(y - v) <= tolerance).then_some(i)
            })
            .collect();
        if inliers.len() >= 4 && inliers.len() > best.len() {
            result = Some(map);
            best = inliers;
            if best.len() == pairs.len() {
                break;
            }
        }
    }
    result.map(|map| (map, best))
}

/// Intrinsics in pixel units, with +Z forward, +X right and +Y down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
}
impl Camera {
    fn valid(self) -> bool {
        self.fx > 0.
            && self.fy > 0.
            && [self.fx, self.fy, self.cx, self.cy]
                .iter()
                .all(|v| v.is_finite())
    }

    /// Fits intrinsics from known camera-space XYZ and observed pixels
    /// using independent least-squares fits on normalized axes.
    pub fn calibrate(points: &[([f64; 3], Point)]) -> Option<Self> {
        let fit = |axis: usize| {
            let (mut a, mut b, mut c, mut d) = (0., 0., 0., 0.);
            for (p, q) in points {
                if p[2] <= 0. || !p[2].is_finite() {
                    return None;
                }
                let x = p[axis] / p[2];
                a += x * x;
                b += x;
                c += x * q[axis];
                d += q[axis];
            }
            Matrix([[a, b], [b, points.len() as f64]]).solve([c, d])
        };
        let [fx, cx] = fit(0)?;
        let [fy, cy] = fit(1)?;
        let camera = Self { fx, fy, cx, cy };
        camera.valid().then_some(camera)
    }
    pub fn project(self, [x, y, z]: [f64; 3]) -> Option<Point> {
        let p = [self.fx * (x / z) + self.cx, self.fy * (y / z) + self.cy];
        (self.valid() && z > 0. && z.is_finite() && p.iter().all(|v| v.is_finite())).then_some(p)
    }
    pub fn unproject(self, [u, v]: Point, z: f64) -> Option<[f64; 3]> {
        let p = [(u - self.cx) / self.fx * z, (v - self.cy) / self.fy * z, z];
        (self.valid() && z > 0. && p.iter().all(|v| v.is_finite())).then_some(p)
    }
    /// Parallel stereo with positive horizontal baseline and left-minus-right disparity.
    pub fn triangulate(self, left: Point, disparity: f64, baseline: f64) -> Option<[f64; 3]> {
        if disparity <= 0. || baseline <= 0. {
            return None;
        }
        self.unproject(left, self.fx * baseline / disparity)
    }
    /// Inverse samples a two-coefficient radial distortion model.
    pub fn undistort(
        self,
        input: ImageView<'_>,
        k1: f64,
        k2: f64,
    ) -> Result<plimzi_core::Image, ImageError> {
        if !self.valid() || !k1.is_finite() || !k2.is_finite() {
            return Err(ImageError::InvalidParameter);
        }
        remap_nearest(input, input.width(), input.height(), |u, v| {
            let (x, y) = (u as f64 - self.cx, v as f64 - self.cy);
            let r2 = (x / self.fx).powi(2) + (y / self.fy).powi(2);
            let scale = 1. + r2 * (k1 + r2 * k2);
            (self.cx + x * scale, self.cy + y * scale)
        })
    }
}

/// Rectified Gray8 block matching by absolute differences. Returns a packed
/// integer disparity map. Incomplete windows are None. Ties prefer smaller shifts.
pub fn stereo(
    left: ImageView<'_>,
    right: ImageView<'_>,
    max_disparity: usize,
    radius: usize,
) -> Result<Vec<Option<usize>>, ImageError> {
    let (w, h) = (left.width(), left.height());
    if (w, h) != (right.width(), right.height()) {
        return Err(ImageError::ShapeMismatch);
    }
    if left.format() != PixelFormat::Gray8 || right.format() != PixelFormat::Gray8 {
        return Err(ImageError::UnsupportedFormat);
    }
    if radius > (w.min(h) - 1) / 2 || max_disparity >= w {
        return Err(ImageError::InvalidParameter);
    }
    let mut out = Vec::new();
    out.try_reserve_exact(w * h)
        .map_err(|_| ImageError::AllocationFailed)?;
    out.resize(w * h, None);
    for y in radius..h - radius {
        for x in radius..w - radius {
            out[y * w + x] = (0..=max_disparity.min(x - radius)).min_by_key(|&d| {
                let mut sum = 0u128;
                for row in y - radius..=y + radius {
                    let a = left.row(row).unwrap();
                    let b = right.row(row).unwrap();
                    for i in x - radius..=x + radius {
                        sum += u128::from(a[i].abs_diff(b[i - d]));
                    }
                }
                sum
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recovers_perspective_despite_an_outlier() {
        let h = [[1., 0.2, 4.], [0., 1., 3.], [0.01, 0., 1.]];
        let mut pairs = Vec::new();
        for x in 0..3 {
            for y in 0..3 {
                let p = [x as f64, y as f64];
                pairs.push((p, project(h, p).unwrap()));
            }
        }
        pairs[0].1 = [500., -90.];
        let (map, inliers) = robust_homography(&pairs, 1e-7, 100).unwrap();
        assert_eq!(inliers, (1..9).collect::<Vec<_>>());
        let [x, y] = project(map, [0., 0.]).unwrap();
        assert!((x - 4.).hypot(y - 3.) < 1e-7);
        assert!(homography([pairs[0]; 4]).is_none());
    }
    #[test]
    fn reconstructs_calibrated_stereo_point() {
        let points = [
            ([-1., -1., 2.], [0., 0.]),
            ([1., 1., 2.], [8., 6.]),
            ([0., 0., 3.], [4., 3.]),
        ];
        let cam = Camera::calibrate(&points).unwrap();
        assert_eq!(cam.project(points[0].0), Some(points[0].1));
        let left = [0, 1, 2, 3, 4, 5].repeat(3);
        let right = [2, 3, 4, 5, 0, 0].repeat(3);
        let l = ImageView::from_bytes(6, 3, PixelFormat::Gray8, 6, &left).unwrap();
        let r = ImageView::from_bytes(6, 3, PixelFormat::Gray8, 6, &right).unwrap();
        let map = stereo(l, r, 3, 1).unwrap();
        assert_eq!(map[0], None);
        assert_eq!(map[10], Some(2));
        assert_eq!(cam.triangulate([4., 3.], 2., 0.5), Some([0., 0., 2.]));
        assert!(cam.triangulate([4., 3.], 0., 0.5).is_none());
        assert_eq!(
            cam.undistort(l, 0., 0.).unwrap().as_bytes(),
            [0, 1, 2, 3, 4, 5].repeat(3)
        );
    }
}

mod pose;
pub use pose::{Pose, planar_pose};

mod reconstruction;
pub use reconstruction::{Observation, OmniCamera, Reconstruction, reconstruct};

mod census;
pub use census::census_stereo;

mod calibration;
pub use calibration::{Calibration, calibrate_planar, calibrate_world, solve_pnp};

mod rectify;
pub use rectify::{Rectification, rectify_stereo};

mod bundle;
pub use bundle::{BundleFit, BundleView, bundle_adjust};
