//! Small calibrated rigs with complete tracks and a fixed stereo anchor.
use super::{
    Camera, Point, Pose,
    pose::{cross, dot},
};
use plimzi_core::numeric::{LeastSquares, Matrix};

/// Measurements are ordered by landmark and present in every view.
pub struct BundleView<'a> {
    pub camera: Camera,
    pub pose: Pose,
    pub pixels: &'a [Point],
}

#[derive(Debug)]
pub struct BundleFit {
    pub poses: Vec<Pose>,
    pub landmarks: Vec<[f64; 3]>,
    pub initial_rms: f64,
    pub rms_pixels: f64,
    pub iterations: usize,
}

fn cost(views: &[BundleView<'_>], poses: &[Pose], points: &[[f64; 3]]) -> Option<f64> {
    let mut sum = 0.;
    for (v, &pose) in views.iter().zip(poses) {
        for (&p, &[u, w]) in points.iter().zip(v.pixels) {
            let [x, y] = v.camera.project(pose.transform(p))?;
            sum += (x - u).powi(2) + (y - w).powi(2);
        }
    }
    sum.is_finite().then_some(sum)
}

// Jacobian of pixel coordinates with respect to camera-space XYZ.
fn linearize(cam: Camera, p: [f64; 3], pixel: Point) -> Option<[([f64; 3], f64); 2]> {
    let [u, v] = cam.project(p)?;
    let [x, y, z] = p;
    let (a, b) = (cam.fx / z, cam.fy / z);
    Some([
        ([a, 0., -a * x / z], pixel[0] - u),
        ([0., b, -b * y / z], pixel[1] - v),
    ])
}

// Left-multiply by a Rodrigues increment in camera coordinates.
fn update(pose: Pose, step: [f64; 6], alpha: f64) -> Pose {
    let [x, y, z, tx, ty, tz] = step.map(|v| v * alpha);
    let angle = x.hypot(y).hypot(z);
    let (a, b) = if angle < 1e-8 {
        (1., 0.5)
    } else {
        (angle.sin() / angle, (1. - angle.cos()) / (angle * angle))
    };
    let k = Matrix([[0., -z, y], [z, 0., -x], [-y, x, 0.]]);
    let squared = k.multiply(&k);
    let delta = Matrix(std::array::from_fn(|i| {
        std::array::from_fn(|j| f64::from(i == j) + a * k.0[i][j] + b * squared.0[i][j])
    }));
    Pose {
        rotation: delta.multiply(&Matrix(pose.rotation)).0,
        translation: std::array::from_fn(|i| dot(delta.0[i], pose.translation) + [tx, ty, tz][i]),
    }
}

/// Minimize total squared reprojection error with alternating Gauss–Newton
/// updates and backtracking. Intrinsics and the first two poses are fixed
/// to anchor scale and world coordinates. Supply at least three views,
/// four landmarks, valid initial poses and a positive iteration budget.
/// Reject incomplete tracks, singular updates and nonpositive depths.
/// Local refinement only. No outlier rejection or visibility estimation.
pub fn bundle_adjust(
    views: &[BundleView<'_>],
    initial: &[[f64; 3]],
    max_iterations: usize,
) -> Option<BundleFit> {
    if views.len() < 3
        || initial.len() < 4
        || max_iterations == 0
        || views
            .iter()
            .any(|v| v.pixels.len() != initial.len() || !v.pose.is_rigid())
    {
        return None;
    }
    let a = views[0].pose.inverse()?.translation;
    let b = views[1].pose.inverse()?.translation;
    let baseline = std::array::from_fn(|i| b[i] - a[i]);
    if dot(baseline, baseline) <= 0. {
        return None;
    }
    let mut poses: Vec<_> = views.iter().map(|v| v.pose).collect();
    let mut points = initial.to_vec();
    let mut error = cost(views, &poses, &points)?;
    let rms = |s: f64| (s / views.len() as f64 / initial.len() as f64).sqrt();
    let initial_rms = rms(error);
    let mut iterations = 0;
    for _ in 0..max_iterations {
        let previous = error;
        let mut steps = Vec::with_capacity(points.len());
        for (j, &p) in points.iter().enumerate() {
            let mut qr = LeastSquares::<3>::default();
            for (v, pose) in views.iter().zip(&poses) {
                for (gradient, residual) in linearize(v.camera, pose.transform(p), v.pixels[j])? {
                    let row = Matrix(pose.rotation)
                        .transpose()
                        .0
                        .map(|axis| dot(axis, gradient));
                    qr.push(row, residual);
                }
            }
            steps.push(qr.solve()?);
        }
        for power in 0..12 {
            let alpha = 0.5f64.powi(power);
            let proposed: Vec<_> = points
                .iter()
                .zip(&steps)
                .map(|(p, d)| std::array::from_fn(|j| p[j] + alpha * d[j]))
                .collect();
            if let Some(next) = cost(views, &poses, &proposed).filter(|&s| s < error) {
                points = proposed;
                error = next;
                break;
            }
        }
        let mut corrections = Vec::new();
        for (view, pose) in views.iter().zip(&poses).skip(2) {
            let mut qr = LeastSquares::<6>::default();
            for (&point, &pixel) in points.iter().zip(view.pixels) {
                let p = pose.transform(point);
                for (g, residual) in linearize(view.camera, p, pixel)? {
                    let [a, b, c] = cross(p, g);
                    qr.push([a, b, c, g[0], g[1], g[2]], residual);
                }
            }
            corrections.push(qr.solve()?);
        }
        for power in 0..12 {
            let mut proposed = poses.clone();
            for (pose, &step) in proposed.iter_mut().skip(2).zip(&corrections) {
                *pose = update(*pose, step, 0.5f64.powi(power));
            }
            if let Some(next) = cost(views, &proposed, &points).filter(|&s| s < error) {
                poses = proposed;
                error = next;
                break;
            }
        }
        iterations += 1;
        if previous - error <= 1e-12 * previous.max(1.) {
            break;
        }
    }
    Some(BundleFit {
        poses,
        landmarks: points,
        initial_rms,
        rms_pixels: rms(error),
        iterations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reduces_error_and_keeps_both_anchors_fixed() {
        let camera = Camera {
            fx: 500.,
            fy: 520.,
            cx: 320.,
            cy: 240.,
        };
        let points = [
            [-1., 1., 4.],
            [1., 1., 5.],
            [0., -1., 4.],
            [1., -1., 6.],
            [-1., -1., 5.],
            [0., 0., 6.],
        ];
        let poses = [0., -0.8, -0.4].map(|x| Pose {
            rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            translation: [x, 0., 0.],
        });
        let measurements =
            poses.map(|pose| points.map(|p| camera.project(pose.transform(p)).unwrap()));
        let mut views: Vec<_> = poses
            .iter()
            .zip(&measurements)
            .map(|(&pose, pixels)| BundleView {
                camera,
                pose,
                pixels,
            })
            .collect();
        views[2].pose = update(poses[2], [0.01, -0.02, 0.03, 0., 0.1, 0.02], 1.);
        let guess = points.map(|[x, y, z]| [x + 0.04, y - 0.1, z + 0.2]);
        let fit = bundle_adjust(&views, &guess, 50).unwrap();
        assert!(fit.initial_rms > 5. && fit.rms_pixels < 0.01, "{fit:?}");
        assert_eq!(fit.poses[0].rotation, poses[0].rotation);
        assert_eq!(fit.poses[1].translation, poses[1].translation);
        assert!(fit.poses[2].is_rigid());
        assert!((fit.landmarks[0][2] - 4.).abs() < 0.01);
        assert!(bundle_adjust(&views, &guess[..4], 5).is_none());
        views[1].pose = poses[0];
        assert!(bundle_adjust(&views, &guess, 5).is_none());
    }
}
