use super::{Point, finite, rgbd};
use plimzi_core::{ImageError, ImageView};
use plimzi_geometry::{Camera, Pose};
use std::collections::BTreeMap;

#[derive(Default, Clone, Copy)]
struct Cell {
    point: Point,
    color: [f64; 3],
    count: u64,
}

/// Sparse world-space centroid and mean RGB per voxel, with equal weight per
/// observation. Capacity bounds persistent cells. Each call stages one frame.
pub struct VoxelMap {
    size: f64,
    capacity: usize,
    cells: BTreeMap<[i64; 3], Cell>,
}

impl VoxelMap {
    pub fn new(size: f64, capacity: usize) -> Result<Self, ImageError> {
        if !size.is_finite() || size <= 0. || capacity == 0 {
            return Err(ImageError::InvalidParameter);
        }
        Ok(Self {
            size,
            capacity,
            cells: BTreeMap::new(),
        })
    }
    /// Integrate registered RGB-D in camera units. Returns the number of
    /// valid samples. Invalid poses and capacity errors leave the map intact.
    pub fn integrate(
        &mut self,
        camera: Camera,
        world_to_camera: Pose,
        rgb: ImageView<'_>,
        depth: &[f64],
    ) -> Result<usize, ImageError> {
        let inverse = world_to_camera
            .inverse()
            .ok_or(ImageError::InvalidParameter)?;
        let points = rgbd(camera, rgb, depth)?;
        let mut updates = BTreeMap::new();
        let mut remaining = self.capacity - self.cells.len();
        for &(p, color) in &points {
            let p = inverse.transform(p);
            let key = p.map(|x| (x / self.size).floor());
            if key
                .iter()
                .any(|x| !x.is_finite() || x.abs() >= i64::MAX as f64)
            {
                return Err(ImageError::InvalidParameter);
            }
            let key = key.map(|x| x as i64);
            if !updates.contains_key(&key) && !self.cells.contains_key(&key) {
                remaining = remaining
                    .checked_sub(1)
                    .ok_or(ImageError::AllocationFailed)?;
            }
            let cell = updates
                .entry(key)
                .or_insert_with(|| self.cells.get(&key).copied().unwrap_or_default());
            cell.count = cell
                .count
                .checked_add(1)
                .ok_or(ImageError::InvalidParameter)?;
            for i in 0..3 {
                cell.point[i] += (p[i] - cell.point[i]) / cell.count as f64;
                cell.color[i] += (f64::from(color[i]) - cell.color[i]) / cell.count as f64;
            }
            if !finite(cell.point) {
                return Err(ImageError::InvalidParameter);
            }
        }
        self.cells.extend(updates);
        Ok(points.len())
    }

    /// World coordinates, rounded RGB and sample counts in voxel key order.
    pub fn samples(&self) -> impl ExactSizeIterator<Item = (Point, [u8; 3], u64)> + '_ {
        self.cells
            .values()
            .map(|c| (c.point, c.color.map(|v| v.round() as u8), c.count))
    }
}

#[test]
fn fuses_tracked_frames_and_rejects_overflow_atomically() {
    use crate::registration::{Track, odometry};
    use plimzi_core::{Image, PixelFormat};
    let camera = Camera {
        fx: 2.,
        fy: 2.,
        cx: 0.,
        cy: 0.,
    };
    let previous = Pose {
        rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        translation: [0.5, 0., 0.],
    };
    let mut tracks = [[0., 0.], [0., 1.], [1., 0.], [1., 1.]].map(|[x, y]| Track {
        previous: ([x, y], 2.),
        current: ([x + 1., y], 2.),
    });
    let next = odometry(camera, previous, &tracks).unwrap();
    assert_eq!(next.translation, [1.5, 0., 0.]);
    tracks[1].current.1 = 0.;
    assert!(odometry(camera, previous, &tracks).is_none());
    let image = Image::from_vec(2, 1, PixelFormat::Rgb8, vec![10, 100, 1, 50, 40, 2]).unwrap();
    let mut map = VoxelMap::new(0.2, 1).unwrap();
    map.integrate(camera, previous, image.view(), &[2., 0.])
        .unwrap();
    map.integrate(camera, next, image.view(), &[f64::NAN, 2.])
        .unwrap();
    assert!(
        map.integrate(camera, previous, image.view(), &[2., 2.])
            .is_err()
    );
    assert_eq!(
        map.samples().collect::<Vec<_>>(),
        vec![([-0.5, 0., 2.], [30, 70, 2], 2)]
    );
}
