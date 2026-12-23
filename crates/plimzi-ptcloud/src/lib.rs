//! Point clouds, RGB-D projection and triangular meshes.
#![forbid(unsafe_code)]
mod fusion;
pub use fusion::VoxelMap;
pub mod registration;
use plimzi_core::{ImageError, ImageView, PixelFormat};
use plimzi_geometry::Camera;
use std::io::{self, Write};

pub type Point = [f64; 3];

fn finite(p: Point) -> bool {
    p.iter().all(|v| v.is_finite())
}

/// Back-projects registered RGB and depth using pixel centers. Depth is in
/// camera units. Missing (zero, negative or nonfinite) depths are skipped.
pub fn rgbd(
    camera: Camera,
    rgb: ImageView<'_>,
    depth: &[f64],
) -> Result<Vec<(Point, [u8; 3])>, ImageError> {
    if rgb.format() != PixelFormat::Rgb8 {
        return Err(ImageError::UnsupportedFormat);
    }
    if depth.len() != rgb.width() * rgb.height() {
        return Err(ImageError::ShapeMismatch);
    }
    if camera.unproject([0., 0.], 1.).is_none() {
        return Err(ImageError::InvalidParameter);
    }
    let mut points = Vec::new();
    for (i, &z) in depth.iter().enumerate() {
        if !z.is_finite() || z <= 0. {
            continue;
        }
        let (x, y) = (i % rgb.width(), i / rgb.width());
        let p = camera
            .unproject([x as f64, y as f64], z)
            .ok_or(ImageError::InvalidParameter)?;
        let row = rgb.row(y).unwrap();
        points
            .try_reserve(1)
            .map_err(|_| ImageError::AllocationFailed)?;
        points.push((p, [row[3 * x], row[3 * x + 1], row[3 * x + 2]]));
    }
    Ok(points)
}

/// Unit normal using counterclockwise winding. Degenerate faces return None.
pub fn normal(a: Point, b: Point, c: Point) -> Option<Point> {
    let [x, y, z]: Point = std::array::from_fn(|i| b[i] - a[i]);
    let [u, v, w]: Point = std::array::from_fn(|i| c[i] - a[i]);
    let n = [y * w - z * v, z * u - x * w, x * v - y * u];
    let length = n[0].hypot(n[1]).hypot(n[2]);
    (length > 0. && length.is_finite()).then(|| n.map(|a| a / length))
}

/// Least-squares translation for corresponding finite points, without rotation.
pub fn translation(source: &[Point], target: &[Point]) -> Option<Point> {
    if source.len() != target.len() || source.is_empty() {
        return None;
    }
    let mut sum = [0.; 3];
    for (a, b) in source.iter().zip(target) {
        for i in 0..3 {
            sum[i] += b[i] - a[i];
        }
    }
    finite(sum).then(|| sum.map(|v| v / source.len() as f64))
}

/// Reduces each occupied axis-aligned voxel to its centroid in lexicographic order.
pub fn voxel_filter(points: &[Point], size: f64) -> Result<Vec<Point>, ImageError> {
    if size <= 0. || !size.is_finite() {
        return Err(ImageError::InvalidParameter);
    }
    let mut cells = std::collections::BTreeMap::new();
    for &p in points {
        let key = p.map(|x| (x / size).floor());
        if key
            .iter()
            .any(|v| !v.is_finite() || v.abs() >= i64::MAX as f64)
        {
            return Err(ImageError::InvalidParameter);
        }
        let (mean, count) = cells
            .entry(key.map(|x| x as i64))
            .or_insert(([0.; 3], 0usize));
        *count += 1;
        for i in 0..3 {
            mean[i] += (p[i] - mean[i]) / *count as f64;
        }
        if !finite(*mean) {
            return Err(ImageError::InvalidParameter);
        }
    }
    Ok(cells.into_values().map(|(p, _)| p).collect())
}

/// Parses whitespace-separated XYZ rows, ignoring blank lines and whole-line
/// comments beginning with #. Rejects nonfinite points and excess records.
pub fn read_xyz(text: &str, limit: usize) -> io::Result<Vec<Point>> {
    let mut points = Vec::new();
    for line in text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
    {
        if points.len() >= limit {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "too many points",
            ));
        }
        let mut fields = line.split_ascii_whitespace();
        let mut point = [0.; 3];
        for v in &mut point {
            *v = fields
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid coordinate",
                ))?;
        }
        if !finite(point) || fields.next().is_some() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid point"));
        }
        points.push(point);
    }
    Ok(points)
}

/// Writes ASCII PLY. Pass no triangles for a point cloud. Validates before writing.
pub fn write_ply(
    mut writer: impl Write,
    points: &[Point],
    triangles: &[[u32; 3]],
) -> io::Result<()> {
    if points.iter().any(|&p| !finite(p))
        || triangles
            .iter()
            .flatten()
            .any(|&i| i as usize >= points.len())
    {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid mesh"));
    }
    writeln!(
        writer,
        "ply\nformat ascii 1.0\nelement vertex {}\nproperty double x\nproperty double y\nproperty double z\nelement face {}\nproperty list uchar uint vertex_indices\nend_header",
        points.len(),
        triangles.len()
    )?;
    for [x, y, z] in points {
        writeln!(writer, "{x} {y} {z}")?;
    }
    for [i, j, k] in triangles {
        writeln!(writer, "3 {i} {j} {k}")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projects_filters_and_registers() {
        let rgb = ImageView::from_bytes(3, 1, PixelFormat::Rgb8, 9, &[1, 2, 3, 0, 0, 0, 4, 5, 6])
            .unwrap();
        let cloud = rgbd(
            Camera {
                fx: 2.,
                fy: 2.,
                cx: 1.,
                cy: 0.,
            },
            rgb,
            &[1., 0., 1.],
        )
        .unwrap();
        assert_eq!(
            cloud,
            [([-0.5, 0., 1.], [1, 2, 3]), ([0.5, 0., 1.], [4, 5, 6])]
        );
        let points = read_xyz("# samples\n-0.5 0 1\n0.25 0 1\n0.75 0 1", 3).unwrap();
        let reduced = voxel_filter(&points, 1.).unwrap();
        assert_eq!(reduced, [cloud[0].0, cloud[1].0]);
        assert_eq!(
            translation(&reduced[..1], &reduced[1..]),
            Some([1., 0., 0.])
        );
        assert!(read_xyz("NaN 0 0", 1).is_err());
        assert!(read_xyz("1 2 3", 0).is_err());
    }
    #[test]
    fn writes_validated_triangles() {
        let pts = [[0.; 3], [1., 0., 0.], [0., 1., 0.]];
        assert_eq!(normal(pts[0], pts[1], pts[2]), Some([0., 0., 1.]));
        let mut bytes = Vec::new();
        assert!(write_ply(&mut bytes, &pts, &[[0, 1, 3]]).is_err());
        assert!(bytes.is_empty());
        write_ply(&mut bytes, &pts, &[[0, 1, 2]]).unwrap();
        assert!(bytes.ends_with(b"3 0 1 2\n"));
    }
}

mod render;
pub use render::{Scene, Splat};
