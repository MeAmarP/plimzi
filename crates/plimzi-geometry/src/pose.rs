use super::{Camera, Point, homography};

/// Rigid world-to-camera transform, with rotation stored by rows.
#[derive(Debug, Clone, Copy)]
pub struct Pose {
    pub rotation: [[f64; 3]; 3],
    pub translation: [f64; 3],
}

impl Pose {
    pub fn transform(self, p: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|i| dot(self.rotation[i], p) + self.translation[i])
    }
}

pub(super) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}
pub(super) fn unit(v: [f64; 3]) -> Option<[f64; 3]> {
    let n = dot(v, v).sqrt();
    (n > 0. && n.is_finite()).then(|| v.map(|x| x / n))
}

/// Four-point planar PnP for known intrinsics and undistorted measurements.
/// World points lie on Z=0. Decomposes the normalized homography, chooses
/// the front-facing depth solution and orthogonalizes the rotation columns.
/// The world origin and all samples must be in front of the camera.
pub fn planar_pose(camera: Camera, pairs: [(Point, Point); 4]) -> Option<Pose> {
    let mut normalized = pairs;
    for (_, pixel) in &mut normalized {
        let [x, y, _] = camera.unproject(*pixel, 1.)?;
        *pixel = [x, y];
    }
    let h = homography(normalized)?;
    let [a, b, c] = [0, 1, 2].map(|j| h.map(|row| row[j]));
    let scale = 2. / (dot(a, a).sqrt() + dot(b, b).sqrt());
    let u = unit(a)?;
    let projection = dot(u, b);
    let v = unit(std::array::from_fn(|i| b[i] - u[i] * projection))?;
    let w = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let pose = Pose {
        rotation: std::array::from_fn(|i| [u[i], v[i], w[i]]),
        translation: c.map(|x| x * scale),
    };
    for ([x, y], _) in pairs {
        camera.project(pose.transform([x, y, 0.]))?;
    }
    Some(pose)
}

#[test]
fn recovers_tilted_square_in_camera_space() {
    let camera = Camera {
        fx: 600.,
        fy: 620.,
        cx: 320.,
        cy: 240.,
    };
    let expected = Pose {
        rotation: [[1., 0., 0.], [0., 0.8, -0.6], [0., 0.6, 0.8]],
        translation: [0.2, 0.1, 5.],
    };
    let pairs = [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]].map(|[x, y]| {
        (
            [x, y],
            camera.project(expected.transform([x, y, 0.])).unwrap(),
        )
    });
    let pose = planar_pose(camera, pairs).unwrap();
    for ([x, y], [u, v]) in pairs {
        let [a, b] = camera.project(pose.transform([x, y, 0.])).unwrap();
        assert!((a - u).hypot(b - v) < 1e-8);
    }
    for (x, y) in pose
        .transform([0., 0., 1.])
        .into_iter()
        .zip(expected.transform([0., 0., 1.]))
    {
        assert!((x - y).abs() < 1e-10);
    }
    assert!(planar_pose(camera, [pairs[0]; 4]).is_none());
}

pub(super) fn cross([a, b, c]: [f64; 3], [x, y, z]: [f64; 3]) -> [f64; 3] {
    [b * z - c * y, c * x - a * z, a * y - b * x]
}

impl Pose {
    /// Check right-handed orthonormal axes to within 1e-6 and finite translation.
    pub fn is_rigid(self) -> bool {
        let [x, y, z] = self.rotation;
        self.translation.iter().all(|v| v.is_finite())
            && (dot(cross(x, y), z) - 1.).abs() <= 1e-6
            && self.rotation.iter().enumerate().all(|(i, &a)| {
                self.rotation
                    .iter()
                    .enumerate()
                    .all(|(j, &b)| (dot(a, b) - f64::from(i == j)).abs() <= 1e-6)
            })
    }

    /// Invert a rigid transform. Its inverse translation is the camera center.
    pub fn inverse(self) -> Option<Self> {
        if !self.is_rigid() {
            return None;
        }
        let rotation = plimzi_core::numeric::Matrix(self.rotation).transpose().0;
        let translation = rotation.map(|r| -dot(r, self.translation));
        translation.iter().all(|v| v.is_finite()).then_some(Self {
            rotation,
            translation,
        })
    }
}
