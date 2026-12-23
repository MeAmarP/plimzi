use super::{
    Camera, Homography, Pose,
    pose::{cross, dot, unit},
};
use plimzi_core::{Image, ImageError, ImageView, numeric::Matrix};
use plimzi_imgproc::warp_bilinear;

#[derive(Clone, Copy, Debug)]
pub struct Rectification {
    /// Forward maps from undistorted input pixels to rectified pixel centers.
    pub left: Homography,
    pub right: Homography,
    pub baseline: f64,
    pub camera: Camera,
}

impl Camera {
    /// Zero-skew intrinsic matrix in pixel units.
    pub fn matrix(self) -> Matrix<3, 3> {
        Matrix([[self.fx, 0., self.cx], [0., self.fy, self.cy], [0., 0., 1.]])
    }
}

/// Align the rectified X axis to the left-to-right baseline and project
/// the mean optical direction perpendicular to that baseline. Inputs use
/// world-to-camera poses. Both output views use the supplied intrinsics.
/// Reject coincident centers, opposite views and forward-only baselines.
pub fn rectify_stereo(
    left: (Camera, Pose),
    right: (Camera, Pose),
    output: Camera,
) -> Option<Rectification> {
    if !left.0.valid() || !right.0.valid() || !output.valid() {
        return None;
    }
    let a = left.1.inverse()?;
    let b = right.1.inverse()?;
    let delta = std::array::from_fn(|i| b.translation[i] - a.translation[i]);
    let baseline = dot(delta, delta).sqrt();
    let x = unit(delta)?;
    let forward = std::array::from_fn(|i| left.1.rotation[2][i] + right.1.rotation[2][i]);
    let y = unit(cross(forward, x))?;
    let z = cross(x, y);
    if dot(z, left.1.rotation[2]) <= 1e-8 || dot(z, right.1.rotation[2]) <= 1e-8 {
        return None;
    }
    let common = output.matrix().multiply(&Matrix([x, y, z]));
    let map = |cam: Camera, inverse: Pose| {
        let h = common
            .multiply(&Matrix(inverse.rotation))
            .multiply(&cam.matrix().inverse()?);
        h.inverse()?;
        Some(h.0)
    };
    Some(Rectification {
        left: map(left.0, a)?,
        right: map(right.0, b)?,
        baseline,
        camera: output,
    })
}

impl Rectification {
    /// Inverse warp both views to a common canvas. Areas outside each
    /// source have zero intensity. Images must share a pixel format.
    pub fn apply(
        self,
        left: ImageView<'_>,
        right: ImageView<'_>,
        width: usize,
        height: usize,
    ) -> Result<(Image, Image), ImageError> {
        if left.format() != right.format() {
            return Err(ImageError::ShapeMismatch);
        }
        let warp = |image, h| {
            warp_bilinear(
                image,
                width,
                height,
                Matrix(h).inverse().ok_or(ImageError::InvalidParameter)?.0,
            )
        };
        Ok((warp(left, self.left)?, warp(right, self.right)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project;
    use plimzi_core::PixelFormat;
    const K: Camera = Camera {
        fx: 400.,
        fy: 420.,
        cx: 300.,
        cy: 180.,
    };
    const LEFT: Pose = Pose {
        rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        translation: [0.; 3],
    };
    #[test]
    fn corrects_camera_roll_and_recovers_metric_depth() {
        let right = Pose {
            rotation: [[0.8, -0.6, 0.], [0.6, 0.8, 0.], [0., 0., 1.]],
            translation: [-0.4, -0.3, 0.],
        };
        let k = Camera {
            fx: 600.,
            cy: 170.,
            ..K
        };
        let rect = rectify_stereo((K, LEFT), (k, right), K).unwrap();
        for p in [[1., 0.2, 4.], [-0.1, 0.3, 7.]] {
            let a = project(rect.left, K.project(p).unwrap()).unwrap();
            let b = project(rect.right, k.project(right.transform(p)).unwrap()).unwrap();
            assert!((a[1] - b[1]).abs() < 1e-10);
            let q = K.triangulate(a, a[0] - b[0], rect.baseline).unwrap();
            assert!((q[2] - p[2]).abs() < 1e-10);
        }
        assert!(rectify_stereo((K, LEFT), (K, LEFT), K).is_none());
    }
    #[test]
    fn leaves_parallel_rasters_unchanged() {
        let right = Pose {
            translation: [-1., 0., 0.],
            ..LEFT
        };
        let rect = rectify_stereo((K, LEFT), (K, right), K).unwrap();
        let view = ImageView::from_bytes(2, 2, PixelFormat::Gray8, 3, &[0, 1, 77, 2, 3]).unwrap();
        let (a, b) = rect.apply(view, view, 2, 2).unwrap();
        assert_eq!(a.as_bytes(), [0, 1, 2, 3]);
        assert_eq!(a, b);
    }
}
