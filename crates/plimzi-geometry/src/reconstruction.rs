use super::{Camera, Point, Pose};
use plimzi_core::numeric::Matrix;

/// Unified central camera with fixed mirror parameter xi in [0, 1].
/// Input coordinates use the same axes as [Camera]. No lens distortion.
#[derive(Clone, Copy, Debug)]
pub struct OmniCamera {
    pub intrinsics: Camera,
    pub xi: f64,
}
impl OmniCamera {
    fn normalized([x, y, z]: [f64; 3], xi: f64) -> Option<[f64; 3]> {
        let depth = z + xi * x.hypot(y).hypot(z);
        ((0.0..=1.0).contains(&xi) && depth > 0. && depth.is_finite()).then_some([x, y, depth])
    }
    pub fn project(self, p: [f64; 3]) -> Option<Point> {
        self.intrinsics.project(Self::normalized(p, self.xi)?)
    }
    /// Returns a unit camera-space ray.
    pub fn ray(self, pixel: Point) -> Option<[f64; 3]> {
        if !(0.0..=1.0).contains(&self.xi) {
            return None;
        }
        let [x, y, _] = self.intrinsics.unproject(pixel, 1.)?;
        let r2 = x * x + y * y;
        let k = (self.xi + (1. + (1. - self.xi * self.xi) * r2).sqrt()) / (1. + r2);
        let result = [k * x, k * y, k - self.xi];
        (r2.is_finite() && result.iter().all(|v| v.is_finite())).then_some(result)
    }
    /// Calibrates focal lengths and principal point for a supplied xi from
    /// known camera-space points and undistorted pixel observations.
    pub fn calibrate(points: &[([f64; 3], Point)], xi: f64) -> Option<Self> {
        let normalized = points
            .iter()
            .map(|&(p, q)| Some((Self::normalized(p, xi)?, q)))
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            intrinsics: Camera::calibrate(&normalized)?,
            xi,
        })
    }
}

/// One calibrated view of a shared landmark. Pose maps world to camera.
#[derive(Clone, Copy, Debug)]
pub struct Observation {
    pub camera: Camera,
    pub pose: Pose,
    pub pixel: Point,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reconstruction {
    pub position: [f64; 3],
    /// Root mean squared Euclidean pixel reprojection error across views.
    pub rms_pixels: f64,
}

/// Fits a point by minimizing squared perpendicular distances to the measured
/// rays. Returns None for invalid rotations, singular rays, or negative depth.
/// A rotation must be right-handed and orthonormal to within 1e-6.
pub fn reconstruct(views: &[Observation]) -> Option<Reconstruction> {
    if views.len() < 2 {
        return None;
    }
    let mut normal = [[0.; 3]; 3];
    let mut rhs = [0.; 3];
    let mut first_ray: Option<[f64; 3]> = None;
    let mut parallax = false;
    for view in views {
        let r = view.pose.rotation;
        let [a, b, c] = r;
        let det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]);
        if !det.is_finite() || (det - 1.).abs() > 1e-6 {
            return None;
        }
        for (i, row) in r.iter().enumerate() {
            for (j, other) in r.iter().enumerate() {
                let inner = row.iter().zip(other).map(|(x, y)| x * y).sum::<f64>();
                if (inner - f64::from(i == j)).abs() > 1e-6 {
                    return None;
                }
            }
        }
        let rotate_back = |p: [f64; 3]| -> [f64; 3] {
            std::array::from_fn(|j| (0..3).map(|i| r[i][j] * p[i]).sum())
        };
        let center = rotate_back(view.pose.translation.map(|x| -x));
        let d = rotate_back(view.camera.unproject(view.pixel, 1.)?);
        let norm = d[0].hypot(d[1]).hypot(d[2]);
        if !norm.is_finite() || norm == 0. {
            return None;
        }
        let unit = d.map(|x| x / norm);
        let first = first_ray.get_or_insert(unit);
        let cosine = first.iter().zip(unit).map(|(x, y)| x * y).sum::<f64>();
        parallax |= 1.0 - cosine.abs() > 1e-12;
        // I - uu^T removes displacement along the measured ray.
        for i in 0..3 {
            for j in 0..3 {
                let v = f64::from(i == j) - unit[i] * unit[j];
                normal[i][j] += v;
                rhs[i] += v * center[j];
            }
        }
    }
    if !parallax {
        return None;
    }
    let position = Matrix(normal).solve(rhs)?;
    let mut sum = 0.;
    for view in views {
        let [u, v] = view.camera.project(view.pose.transform(position))?;
        sum += (u - view.pixel[0]).powi(2) + (v - view.pixel[1]).powi(2);
    }
    sum.is_finite().then_some(Reconstruction {
        position,
        rms_pixels: (sum / views.len() as f64).sqrt(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    const CAM: Camera = Camera {
        fx: 320.,
        fy: 340.,
        cx: 100.,
        cy: 90.,
    };
    #[test]
    fn recovers_a_point_seen_by_three_cameras() {
        let expected = [0.3, -0.1, 4.];
        let mut views = [0., 0.4, 1.].map(|x| {
            let pose = Pose {
                rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
                translation: [-x, 0., 0.],
            };
            Observation {
                camera: CAM,
                pose,
                pixel: CAM.project(pose.transform(expected)).unwrap(),
            }
        });
        let result = reconstruct(&views).unwrap();
        assert!(result.rms_pixels < 1e-9);
        for (a, b) in result.position.into_iter().zip(expected) {
            assert!((a - b).abs() < 1e-10);
        }
        views[1].pixel[1] += 1.;
        assert!(reconstruct(&views).unwrap().rms_pixels > 0.3);
        views[0].pose.rotation[1][1] = -1.;
        assert!(reconstruct(&views).is_none());
        assert!(reconstruct(&[views[2]; 2]).is_none());
    }
    #[test]
    fn calibrates_omni_camera_and_inverts_rays() {
        let camera = OmniCamera {
            intrinsics: CAM,
            xi: 0.8,
        };
        let points = [[1., 0., 1.], [-1., 0., 2.], [0., 2., 1.], [0., -3., 1.]]
            .map(|p| (p, camera.project(p).unwrap()));
        let estimated = OmniCamera::calibrate(&points, 0.8).unwrap();
        for (p, q) in points {
            let norm = p[0].hypot(p[1]).hypot(p[2]);
            for (a, b) in estimated.ray(q).unwrap().into_iter().zip(p) {
                assert!((a - b / norm).abs() < 1e-10);
            }
        }
        assert!(OmniCamera::calibrate(&points, 1.1).is_none());
        assert!(camera.project([0., 0., -1.]).is_none());
    }
}
