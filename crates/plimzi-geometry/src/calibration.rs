use super::{
    Camera, Point, Pose,
    pose::{cross, dot, unit},
};
use plimzi_core::numeric::LeastSquares;

/// Undistorted pinhole fit from world coordinates and observed pixels.
#[derive(Debug, Clone, Copy)]
pub struct Calibration {
    pub camera: Camera,
    pub pose: Pose,
    pub rms_pixels: f64,
}

pub(super) fn error(camera: Camera, pose: Pose, pairs: &[([f64; 3], Point)]) -> Option<f64> {
    let mut sum = 0.;
    for &(world, [u, v]) in pairs {
        let [x, y] = camera.project(pose.transform(world))?;
        sum += (u - x).powi(2) + (v - y).powi(2);
    }
    sum.is_finite().then_some(sum)
}

// Center the world at the sample mean. The third homogeneous coordinate
// there is nonzero when all observations are in front of the camera, so
// we can fix it to one and solve eleven linear unknowns by QR.
fn fit(pairs: &[([f64; 3], Point)], known: Option<Camera>) -> Option<Calibration> {
    if pairs.len() < 6 {
        return None;
    }
    let n = pairs.len() as f64;
    let mean: [f64; 3] = std::array::from_fn(|i| pairs.iter().map(|(p, _)| p[i]).sum::<f64>() / n);
    let spread = (pairs
        .iter()
        .map(|(p, _)| (0..3).map(|i| (p[i] - mean[i]).powi(2)).sum::<f64>())
        .sum::<f64>()
        / n)
        .sqrt();
    if !spread.is_finite() || spread == 0. {
        return None;
    }
    let normalization = known.unwrap_or_else(|| Camera {
        fx: 1.,
        fy: 1.,
        cx: pairs.iter().map(|(_, p)| p[0]).sum::<f64>() / n,
        cy: pairs.iter().map(|(_, p)| p[1]).sum::<f64>() / n,
    });
    let mut system = LeastSquares::default();
    for &(p, q) in pairs {
        let [x, y, z] = std::array::from_fn(|i| (p[i] - mean[i]) / spread);
        let [u, v, _] = normalization.unproject(q, 1.)?;
        system.push([x, y, z, 1., 0., 0., 0., 0., -u * x, -u * y, -u * z], u);
        system.push([0., 0., 0., 0., x, y, z, 1., -v * x, -v * y, -v * z], v);
    }
    let [a, b, c, tx, d, e, f, ty, g, h, i] = system.solve()?;
    let (a, b, z) = ([a, b, c], [d, e, f], [g, h, i]);
    let length = dot(z, z).sqrt();
    let z = unit(z)?;
    let (px, py) = if known.is_some() {
        (0., 0.)
    } else {
        (dot(a, z) / length, dot(b, z) / length)
    };
    let x = unit(cross(b, z))?;
    let y = cross(z, x);
    let rotation = [x, y, z];
    let (fx, fy) = (dot(a, x) / length, dot(b, y) / length);
    if fx <= 0. || fy <= 0. {
        return None;
    }
    let camera = known.unwrap_or(Camera {
        fx,
        fy,
        cx: px + normalization.cx,
        cy: py + normalization.cy,
    });
    let depth = spread / length;
    let center = [
        (tx - px) * depth / if known.is_some() { 1. } else { fx },
        (ty - py) * depth / if known.is_some() { 1. } else { fy },
        depth,
    ];
    let pose = Pose {
        rotation,
        translation: std::array::from_fn(|j| center[j] - dot(rotation[j], mean)),
    };
    if !pose.is_rigid() {
        return None;
    }
    Some(Calibration {
        camera,
        pose,
        rms_pixels: (error(camera, pose, pairs)? / n).sqrt(),
    })
}

/// Estimate zero-skew intrinsics and a world-to-camera pose from at least
/// six noncoplanar 3D landmarks and undistorted 2D observations. Assumes
/// positive depth and no outliers. Rejects rank-deficient configurations.
pub fn calibrate_world(pairs: &[([f64; 3], Point)]) -> Option<Calibration> {
    fit(pairs, None)
}

/// Linear nonplanar PnP from six or more correspondences and known intrinsics.
/// Use [crate::planar_pose] for coplanar targets.
pub fn solve_pnp(camera: Camera, pairs: &[([f64; 3], Point)]) -> Option<Pose> {
    Some(fit(pairs, Some(camera))?.pose)
}

#[cfg(test)]
mod tests {
    use super::*;
    const CAMERA: Camera = Camera {
        fx: 700.,
        fy: 600.,
        cx: 310.,
        cy: 250.,
    };
    const POSE: Pose = Pose {
        rotation: [[0.8, 0., 0.6], [0., 1., 0.], [-0.6, 0., 0.8]],
        translation: [0.2, -0.4, 6.],
    };
    #[test]
    fn fits_a_tilted_scene_and_rejects_degeneracy() {
        let mut pairs = Vec::new();
        for z in [0., 1., 2.] {
            for x in [-1., 0., 1.] {
                for y in [-1., 1.] {
                    let p = [x, y, z];
                    pairs.push((p, CAMERA.project(POSE.transform(p)).unwrap()));
                }
            }
        }
        let fit = calibrate_world(&pairs).unwrap();
        assert!(fit.rms_pixels < 1e-9);
        assert!((fit.camera.fx - CAMERA.fx).abs() < 1e-8);
        assert!((fit.camera.cy - CAMERA.cy).abs() < 1e-8);
        let pose = solve_pnp(CAMERA, &pairs).unwrap();
        assert!(error(CAMERA, pose, &pairs).unwrap() < 1e-15);
        assert!(calibrate_world(&pairs[..6]).is_none());
        assert!(solve_pnp(CAMERA, &pairs[..5]).is_none());
        pairs[1].1[0] += 0.25;
        assert!(calibrate_world(&pairs).unwrap().rms_pixels < 0.5);
        pairs[0].0[0] = f64::NAN;
        assert!(calibrate_world(&pairs).is_none());
    }
}
