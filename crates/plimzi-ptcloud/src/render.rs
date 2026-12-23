//! Headless pinhole rendering. Integer coordinates denote pixel centers.
use super::{Point, finite};
use plimzi_core::{Image, ImageError, ImageView, PixelFormat};
use plimzi_geometry::{Camera, Pose};

/// A camera-facing Gaussian with a world-space standard deviation.
#[derive(Clone, Copy, Debug)]
pub struct Splat {
    pub center: Point,
    pub rgb: [u8; 3],
    pub sigma: f64,
    /// Peak opacity in the inclusive range zero to one.
    pub opacity: f64,
}

/// An RGB overlay with a shared camera-space depth buffer. Earlier samples
/// win ties. Supply a world-to-camera pose for each object.
pub struct Scene {
    camera: Camera,
    color: Image,
    depth: Vec<f64>,
}

impl Scene {
    /// Copy an RGB background. Background depth is positive infinity.
    pub fn new(camera: Camera, background: ImageView<'_>) -> Result<Self, ImageError> {
        if background.format() != PixelFormat::Rgb8 {
            return Err(ImageError::UnsupportedFormat);
        }
        if camera.project([0., 0., 1.]).is_none() {
            return Err(ImageError::InvalidParameter);
        }
        let (w, h) = (background.width(), background.height());
        let mut color = Image::zeros(w, h, PixelFormat::Rgb8)?;
        color.view_mut().copy_from(background)?;
        let mut depth = Vec::new();
        depth
            .try_reserve_exact(w * h)
            .map_err(|_| ImageError::AllocationFailed)?;
        depth.resize(w * h, f64::INFINITY);
        Ok(Self {
            camera,
            color,
            depth,
        })
    }

    pub fn image(&self) -> ImageView<'_> {
        self.color.view()
    }

    /// Row-major Z values, in the same units as the transformed points.
    pub fn depth(&self) -> &[f64] {
        &self.depth
    }

    fn sample(&mut self, x: usize, y: usize, z: f64, rgb: [u8; 3]) {
        let i = y * self.image().width() + x;
        if z > 0. && z < self.depth[i] {
            self.depth[i] = z;
            self.color.as_bytes_mut()[3 * i..3 * i + 3].copy_from_slice(&rgb);
        }
    }

    /// Project a colored point cloud with nearest-pixel sampling. Skip
    /// nonfinite points, points outside the image and nonpositive depths.
    pub fn points(&mut self, pose: Pose, cloud: &[(Point, [u8; 3])]) {
        for &(p, rgb) in cloud {
            let q = pose.transform(p);
            if let Some([u, v]) = self.camera.project(q) {
                let (x, y) = (u.round(), v.round());
                if x >= 0.
                    && y >= 0.
                    && x < self.image().width() as f64
                    && y < self.image().height() as f64
                {
                    self.sample(x as usize, y as usize, q[2], rgb);
                }
            }
        }
    }

    /// Composite one batch of Gaussian splats after all opaque geometry.
    /// Sort back to front, truncate at three standard deviations and blend
    /// in RGB byte space. The opaque depth buffer occludes splats and stays
    /// unchanged. Submit all translucent points together for correct ordering.
    pub fn splats(&mut self, pose: Pose, points: &[Splat]) -> Result<(), ImageError> {
        if !pose.is_rigid() {
            return Err(ImageError::InvalidParameter);
        }
        let mut projected = Vec::new();
        projected
            .try_reserve_exact(points.len())
            .map_err(|_| ImageError::AllocationFailed)?;
        for p in points {
            if !finite(p.center)
                || !p.sigma.is_finite()
                || p.sigma <= 0.
                || !(0.0..=1.).contains(&p.opacity)
            {
                return Err(ImageError::InvalidParameter);
            }
            let q = pose.transform(p.center);
            let Some(center) = self.camera.project(q) else {
                continue;
            };
            let scale = p.sigma / q[2];
            let radii = [self.camera.fx * scale, self.camera.fy * scale];
            if radii.iter().any(|&r| r <= 0. || !(3. * r).is_finite()) {
                return Err(ImageError::InvalidParameter);
            }
            projected.push((q[2], center, radii, p));
        }
        projected.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (w, h) = (self.image().width(), self.image().height());
        for (z, [u, v], [sx, sy], p) in projected {
            let bounds = |c: f64, s: f64, size: usize| {
                let start = (c - 3. * s).ceil() as usize;
                let end = ((c + 3. * s).floor() + 1.) as usize;
                start..end.min(size)
            };
            for y in bounds(v, sy, h) {
                for x in bounds(u, sx, w) {
                    let i = y * w + x;
                    let r2 = ((x as f64 - u) / sx).powi(2) + ((y as f64 - v) / sy).powi(2);
                    if z >= self.depth[i] || r2 > 9. {
                        continue;
                    }
                    let alpha = p.opacity * (-0.5 * r2).exp();
                    let pixel = &mut self.color.as_bytes_mut()[3 * i..3 * i + 3];
                    for (dst, src) in pixel.iter_mut().zip(p.rgb) {
                        *dst =
                            ((1. - alpha) * f64::from(*dst) + alpha * f64::from(src)).round() as u8;
                    }
                }
            }
        }
        Ok(())
    }

    /// Draw a two-sided flat-color triangle with perspective-correct depth.
    /// Skip degenerate triangles and triangles with any vertex on or behind
    /// the camera. Clip the raster bounds to the viewport.
    pub fn triangle(&mut self, pose: Pose, vertices: [Point; 3], rgb: [u8; 3]) {
        let q = vertices.map(|p| pose.transform(p));
        let [Some(a), Some(b), Some(c)] = q.map(|p| self.camera.project(p)) else {
            return;
        };
        let edge = |u: [f64; 2], v: [f64; 2], p: [f64; 2]| {
            (v[0] - u[0]) * (p[1] - u[1]) - (v[1] - u[1]) * (p[0] - u[0])
        };
        let area = edge(a, b, c);
        if area == 0. || !area.is_finite() {
            return;
        }
        let bounds = |i: usize, size: usize| {
            let lo = a[i].min(b[i]).min(c[i]).ceil().max(0.);
            let hi = a[i].max(b[i]).max(c[i]).floor().min((size - 1) as f64);
            (lo <= hi).then_some(lo as usize..=hi as usize)
        };
        let Some(xs) = bounds(0, self.image().width()) else {
            return;
        };
        let Some(ys) = bounds(1, self.image().height()) else {
            return;
        };
        for y in ys {
            for x in xs.clone() {
                let p = [x as f64, y as f64];
                let w = [edge(b, c, p), edge(c, a, p), edge(a, b, p)].map(|v| v / area);
                if finite(w) && w.iter().all(|&v| v >= 0.) {
                    let inverse_z = w[0] / q[0][2] + w[1] / q[1][2] + w[2] / q[2][2];
                    self.sample(x, y, inverse_z.recip(), rgb);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const CAMERA: Camera = Camera {
        fx: 1.,
        fy: 1.,
        cx: 0.,
        cy: 0.,
    };
    const POSE: Pose = Pose {
        rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        translation: [0.; 3],
    };

    #[test]
    fn splats_blend_back_to_front_and_respect_opaque_depth() {
        let bg = Image::zeros(4, 1, PixelFormat::Rgb8).unwrap();
        let near = Splat {
            center: [0., 0., 1.],
            rgb: [200, 0, 0],
            opacity: 0.5,
            sigma: 1.,
        };
        let far = Splat {
            center: [0., 0., 2.],
            rgb: [0, 0, 200],
            sigma: 2.,
            ..near
        };
        for batch in [[near, far], [far, near]] {
            let mut scene = Scene::new(CAMERA, bg.view()).unwrap();
            scene.points(POSE, &[([0.5, 0., 0.5], [9; 3])]);
            assert!(
                scene
                    .splats(POSE, &[near, Splat { sigma: 0., ..far }])
                    .is_err()
            );
            assert_eq!(scene.image().row(0).unwrap()[0], 0);
            scene.splats(POSE, &batch).unwrap();
            assert_eq!(
                scene.image().row(0).unwrap(),
                &[100, 0, 50, 9, 9, 9, 14, 0, 13, 1, 0, 1]
            );
            assert!(scene.depth()[0].is_infinite());
            assert_eq!(scene.depth()[1], 0.5);
        }
    }

    #[test]
    fn overlays_padded_background_and_keeps_closest_positive_depth() {
        let bg = ImageView::from_bytes(2, 2, PixelFormat::Rgb8, 8, &[7; 14]).unwrap();
        let mut scene = Scene::new(CAMERA, bg).unwrap();
        scene.points(
            Pose {
                translation: [1., 0., 0.],
                ..POSE
            },
            &[
                ([0., 0., 1.], [1; 3]),
                ([1., 0., 2.], [2; 3]),
                ([0., 0., 1.], [3; 3]),
                ([0., 0., -1.], [4; 3]),
                ([f64::NAN; 3], [5; 3]),
                ([-2., 0., 1.], [6; 3]),
            ],
        );
        assert_eq!(scene.image().row(0).unwrap(), &[7, 7, 7, 1, 1, 1]);
        assert_eq!(scene.image().row(1).unwrap(), &[7; 6]);
        assert_eq!(scene.depth()[1], 1.);
    }

    #[test]
    fn interpolates_inverse_depth_and_clips_bounds_for_both_windings() {
        let bg = Image::zeros(3, 3, PixelFormat::Rgb8).unwrap();
        let [a, b, c] = [[0., 0., 1.], [8., 0., 2.], [0., 8., 2.]];
        for triangle in [[a, b, c], [c, b, a]] {
            let mut scene = Scene::new(CAMERA, bg.view()).unwrap();
            scene.triangle(POSE, [a, a, a], [1; 3]);
            scene.triangle(POSE, [a, b, [0., 0., -1.]], [1; 3]);
            assert!(scene.depth().iter().all(|v| v.is_infinite()));
            scene.triangle(POSE, triangle, [2; 3]);
            scene.points(POSE, &[([1.4; 3], [3; 3])]);
            assert!((scene.depth()[4] - 4. / 3.).abs() < 1e-12);
            assert_eq!(scene.image().row(1).unwrap(), &[2; 9]);
        }
        assert!(matches!(
            Scene::new(Camera { fx: 0., ..CAMERA }, bg.view()),
            Err(ImageError::InvalidParameter)
        ));
    }
}
