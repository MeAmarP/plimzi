//! Small-cloud rigid registration and calibrated RGB-D motion.
use super::{Point, finite};
use plimzi_core::numeric::Matrix;
use plimzi_geometry::{Camera, Pose};
use std::array::from_fn;

fn delta(a: Point, b: Point) -> Point {
    from_fn(|i| a[i] - b[i])
}
fn distance(a: Point, b: Point) -> f64 {
    let [x, y, z] = delta(a, b);
    x.hypot(y).hypot(z)
}

// Symmetric Jacobi diagonalization. A repeated largest eigenvalue
// leaves the optimal rotation ambiguous (e.g. collinear correspondences).
fn dominant(mut a: [[f64; 4]; 4]) -> Option<[f64; 4]> {
    let mut v: [[f64; 4]; 4] = from_fn(|i| from_fn(|j| f64::from(i == j)));
    let scale = a.iter().flatten().map(|x| x.abs()).fold(0., f64::max);
    if scale == 0. || !a.iter().flatten().all(|x| x.is_finite()) {
        return None;
    }
    for row in &mut a {
        for x in row {
            *x /= scale;
        }
    }
    for _ in 0..16 {
        for p in 0..3 {
            for q in p + 1..4 {
                if a[p][q].abs() < 1e-15 {
                    continue;
                }
                let (s, c) = (0.5 * (2. * a[p][q]).atan2(a[q][q] - a[p][p])).sin_cos();
                let rotate = |x: f64, y: f64| (c * x - s * y, s * x + c * y);
                for r in a.iter_mut().chain(&mut v) {
                    (r[p], r[q]) = rotate(r[p], r[q]);
                }
                for j in 0..4 {
                    (a[p][j], a[q][j]) = rotate(a[p][j], a[q][j]);
                }
            }
        }
    }
    let mut order = [0, 1, 2, 3];
    order.sort_by(|&i, &j| a[j][j].total_cmp(&a[i][i]));
    let [i, j, ..] = order;
    (a[i][i] - a[j][j] > 1e-10).then(|| v.map(|r| r[i]))
}

/// Horn's unit-quaternion least-squares fit from source to target.
/// Requires at least three noncollinear pairs with a unique rotation.
pub fn rigid(source: &[Point], target: &[Point]) -> Option<Pose> {
    if source.len() != target.len() || source.len() < 3 {
        return None;
    }
    let center = |points: &[Point]| -> Point {
        from_fn(|i| points.iter().map(|p| p[i]).sum::<f64>() / points.len() as f64)
    };
    let (a, b) = (center(source), center(target));
    let mut cov = [[0.; 3]; 3];
    for (&p, &q) in source.iter().zip(target) {
        for (row, x) in cov.iter_mut().zip(delta(p, a)) {
            for (entry, y) in row.iter_mut().zip(delta(q, b)) {
                *entry += x * y;
            }
        }
    }
    let [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = cov;
    let [w, x, y, z] = dominant([
        [xx + yy + zz, yz - zy, zx - xz, xy - yx],
        [yz - zy, xx - yy - zz, xy + yx, zx + xz],
        [zx - xz, xy + yx, yy - xx - zz, yz + zy],
        [xy - yx, zx + xz, yz + zy, zz - xx - yy],
    ])?;
    let mut pose = Pose {
        rotation: [
            [
                1. - 2. * (y * y + z * z),
                2. * (x * y - w * z),
                2. * (x * z + w * y),
            ],
            [
                2. * (x * y + w * z),
                1. - 2. * (x * x + z * z),
                2. * (y * z - w * x),
            ],
            [
                2. * (x * z - w * y),
                2. * (y * z + w * x),
                1. - 2. * (x * x + y * y),
            ],
        ],
        translation: [0.; 3],
    };
    pose.translation = delta(b, pose.transform(a));
    pose.is_rigid().then_some(pose)
}

/// Registration statistics over the last iteration's accepted pairs.
#[derive(Debug, Clone, Copy)]
pub struct Alignment {
    pub pose: Pose,
    pub rms: f64,
    pub pairs: usize,
    pub iterations: usize,
}

/// Point-to-point ICP with exhaustive nearest neighbors and a distance gate.
/// Supply a close source-to-target estimate. Downsample large clouds first.
/// Stops at a relative motion of 1e-8 times the gate or the iteration limit.
/// Returns None for invalid parameters, nonfinite points or ambiguous fits.
pub fn icp(
    source: &[Point],
    target: &[Point],
    initial: Pose,
    gate: f64,
    iterations: usize,
) -> Option<Alignment> {
    if !initial.is_rigid()
        || !gate.is_finite()
        || gate <= 0.
        || !(1..=256).contains(&iterations)
        || target.len() < 3
        || !source.iter().chain(target).copied().all(finite)
    {
        return None;
    }
    let mut pose = initial;
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for iteration in 1..=iterations {
        a.clear();
        b.clear();
        for &p in source {
            let current = pose.transform(p);
            let (d, q) = target
                .iter()
                .map(|&q| (distance(current, q), q))
                .min_by(|a, b| a.0.total_cmp(&b.0))?;
            if d <= gate {
                a.push(p);
                b.push(q);
            }
        }
        let next = rigid(&a, &b)?;
        let motion = a
            .iter()
            .map(|&p| distance(pose.transform(p), next.transform(p)))
            .fold(0., f64::max);
        pose = next;
        if motion <= gate * 1e-8 || iteration == iterations {
            let rms = a
                .iter()
                .zip(&b)
                .map(|(&p, &q)| distance(pose.transform(p), q))
                .fold(0., f64::hypot)
                / (a.len() as f64).sqrt();
            return rms.is_finite().then_some(Alignment {
                pose,
                rms,
                pairs: a.len(),
                iterations: iteration,
            });
        }
    }
    None
}

/// Matched undistorted pixel and positive depth in each of two frames.
#[derive(Debug, Clone, Copy)]
pub struct Track {
    pub previous: ([f64; 2], f64),
    pub current: ([f64; 2], f64),
}

/// Estimate the new world-to-camera pose from inlier RGB-D tracks.
/// Depth and translation share units. Reject bad tracks before calling.
pub fn odometry(camera: Camera, previous: Pose, tracks: &[Track]) -> Option<Pose> {
    if !previous.is_rigid() {
        return None;
    }
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for t in tracks {
        a.push(camera.unproject(t.previous.0, t.previous.1)?);
        b.push(camera.unproject(t.current.0, t.current.1)?);
    }
    let movement = rigid(&a, &b)?;
    let pose = Pose {
        rotation: Matrix(movement.rotation)
            .multiply(&Matrix(previous.rotation))
            .0,
        translation: movement.transform(previous.translation),
    };
    pose.is_rigid().then_some(pose)
}

#[cfg(test)]
mod tests {
    use super::*;
    const ID: Pose = Pose {
        rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        translation: [0.; 3],
    };
    #[test]
    fn recovers_rotation_and_translation_with_gated_outlier() {
        let points = [
            [0., 0., 0.],
            [1., 0., 0.],
            [0., 2., 0.],
            [0., 0., 3.],
            [99.; 3],
        ];
        let (s, c) = 0.12f64.sin_cos();
        let goal = Pose {
            rotation: [[c, -s, 0.], [s, c, 0.], [0., 0., 1.]],
            translation: [0.1, -0.05, 0.01],
        };
        let target = points.map(|p| goal.transform(p));
        let fit = icp(&points, &target[..4], ID, 0.5, 8).unwrap();
        assert_eq!((fit.pairs, fit.iterations), (4, 2));
        assert!(fit.rms < 1e-12);
        assert!(distance(fit.pose.transform(points[4]), target[4]) < 1e-10);
        assert!(icp(&points, &target, ID, 0.001, 8).is_none());
        assert!(icp(&points, &target, ID, f64::NAN, 8).is_none());
        assert!(rigid(&[[1.; 3]; 3], &target[..3]).is_none());
        assert!(rigid(&[[0.; 3], [1.; 3], [2.; 3]], &target[..3]).is_none());
    }
}
