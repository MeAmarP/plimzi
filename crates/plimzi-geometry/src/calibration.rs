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

/// Estimate zero-skew intrinsics from at least three distinct tilted views
/// of a planar target. Each view supplies four (plane XY, pixel UV) pairs.
/// Fits the orthogonality and equal-norm constraints on the first two
/// homography columns. Use undistorted pixels. Returns None for insufficient
/// tilt diversity or a nonphysical solution.
pub fn calibrate_planar(views: &[[(Point, Point); 4]]) -> Option<Camera> {
    if views.len() < 3 {
        return None;
    }
    // Express K^-T K^-1 in the chart with bottom-right entry fixed to 1.
    // Normalize pixel coordinate units to improve the conditioning of QR.
    let magnitude = views
        .iter()
        .flatten()
        .flat_map(|(_, p)| p)
        .map(|v| v.abs())
        .fold(1f64, f64::max);
    let mut qr = LeastSquares::<4>::default();
    let terms = |[x, y, z]: [f64; 3], [u, v, w]: [f64; 3]| {
        [x * u, y * v, x * w + z * u, y * w + z * v, z * w]
    };
    for &pairs in views {
        let h = super::homography(pairs.map(|(p, q)| (p, q.map(|a| a / magnitude))))?;
        let [a, b] = [0, 1].map(|k| h.map(|row| row[k]));
        let aa = terms(a, a);
        let bb = terms(b, b);
        for [p, q, r, s, t] in [terms(a, b), std::array::from_fn(|i| aa[i] - bb[i])] {
            qr.push([p, q, r, s], -t);
        }
    }
    let [a, b, c, d] = qr.solve()?;
    let scale = 1. - c * c / a - d * d / b;
    if scale <= 0. || a <= 0. || b <= 0. {
        return None;
    }
    let camera = Camera {
        fx: magnitude * (scale / a).sqrt(),
        fy: magnitude * (scale / b).sqrt(),
        cx: -magnitude * c / a,
        cy: -magnitude * d / b,
    };
    camera.valid().then_some(camera)
}

#[test]
fn calibrates_multiple_tilts_and_rejects_repeated_views() {
    let camera = Camera {
        fx: 440.,
        fy: 520.,
        cx: 320.,
        cy: 210.,
    };
    let views = [
        [[1., 0., 0.], [0., 0.8, -0.6], [0., 0.6, 0.8]],
        [[0.8, 0., 0.6], [0., 1., 0.], [-0.6, 0., 0.8]],
        [[0.8, 0.36, 0.48], [0., 0.8, -0.6], [-0.6, 0.48, 0.64]],
    ]
    .map(|rotation| {
        let pose = Pose {
            rotation,
            translation: [0.25, -0.3, 5.],
        };
        [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]]
            .map(|[x, y]| ([x, y], camera.project(pose.transform([x, y, 0.])).unwrap()))
    });
    let fit = calibrate_planar(&views).unwrap();
    for (a, b) in fit
        .matrix()
        .0
        .iter()
        .flatten()
        .zip(camera.matrix().0.iter().flatten())
    {
        assert!((a - b).abs() < 1e-8);
    }
    assert!(calibrate_planar(&[views[0]; 3]).is_none());
    assert!(calibrate_planar(&views[..2]).is_none());
}
