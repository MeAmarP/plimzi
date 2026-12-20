use plimzi_core::{ImageError, ImageView};
use plimzi_imgproc::sobel;

/// Symmetric maximum nearest-point distance in the coordinate units of
/// the two point sets. Both sets must be nonempty and finite.
pub fn hausdorff(a: &[[f64; 2]], b: &[[f64; 2]]) -> Result<f64, ImageError> {
    if a.is_empty() || b.is_empty() || !a.iter().chain(b).flatten().all(|v| v.is_finite()) {
        return Err(ImageError::InvalidParameter);
    }
    let directed = |src: &[[f64; 2]], dst: &[[f64; 2]]| {
        src.iter()
            .map(|p| {
                dst.iter()
                    .map(|q| (p[0] - q[0]).hypot(p[1] - q[1]))
                    .fold(f64::INFINITY, f64::min)
            })
            .fold(0f64, f64::max)
    };
    let d = directed(a, b).max(directed(b, a));
    if d.is_finite() {
        Ok(d)
    } else {
        Err(ImageError::InvalidParameter)
    }
}

/// Histogram of oriented gradients with nine unsigned bins and bilinear
/// angular voting. Uses Sobel derivatives, hard spatial cells, overlapping
/// 2×2-cell blocks, unit cell stride and L2-Hys normalization. The result
/// is ordered by block, cell and bin. Dimensions must be exact cell multiples.
pub fn hog(input: ImageView<'_>, cell: usize) -> Result<Vec<f32>, ImageError> {
    let (w, h) = (input.width(), input.height());
    if cell == 0 || w % cell != 0 || h % cell != 0 || w / cell < 2 || h / cell < 2 {
        return Err(ImageError::InvalidParameter);
    }
    let (nx, ny) = (w / cell, h / cell);
    let gradients = sobel(input)?;
    let mut hist = Vec::new();
    hist.try_reserve_exact(nx * ny)
        .map_err(|_| ImageError::AllocationFailed)?;
    hist.resize(nx * ny, [0f32; 9]);
    for (i, (dx, dy)) in gradients.into_iter().enumerate() {
        let (x, y) = (f32::from(dx), f32::from(dy));
        let angle = (y.atan2(x) * 9. / std::f32::consts::PI).rem_euclid(9.);
        let bin = angle.floor() as usize % 9;
        let t = angle.fract();
        let index = i / w / cell * nx + i % w / cell;
        let norm = x.hypot(y);
        hist[index][bin] += norm * (1. - t);
        hist[index][(bin + 1) % 9] += norm * t;
    }
    let mut out = Vec::new();
    let count = ((nx - 1) * (ny - 1))
        .checked_mul(36)
        .ok_or(ImageError::LayoutOverflow)?;
    out.try_reserve_exact(count)
        .map_err(|_| ImageError::AllocationFailed)?;
    let norm = |a: &[f32]| (a.iter().map(|v| v * v).sum::<f32>() + 1e-10).sqrt();
    for y in 0..ny - 1 {
        for x in 0..nx - 1 {
            let i = y * nx + x;
            let start = out.len();
            for j in [i, i + 1, i + nx, i + nx + 1] {
                out.extend_from_slice(&hist[j]);
            }
            let block = &mut out[start..];
            let scale = norm(block);
            for v in block.iter_mut() {
                *v = (*v / scale).min(0.2);
            }
            let scale = norm(block);
            for v in block {
                *v /= scale;
            }
        }
    }
    Ok(out)
}

#[test]
fn measures_both_directions() {
    let a = [[0., 0.], [3., 4.]];
    assert_eq!(hausdorff(&a[..1], &a), Ok(5.));
    assert_eq!(hausdorff(&a, &a[..1]), Ok(5.));
    assert!(hausdorff(&a, &[]).is_err());
}

#[test]
fn horizontal_ramp_votes_in_first_bin() {
    use plimzi_core::PixelFormat;
    let data = [0, 1, 2, 3, 255].repeat(4);
    let view = ImageView::from_bytes(4, 4, PixelFormat::Gray8, 5, &data).unwrap();
    let desc = hog(view, 2).unwrap();
    assert_eq!(desc.len(), 36);
    for bins in desc.chunks_exact(9) {
        assert!((bins[0] - 0.5).abs() < 1e-6);
        assert_eq!(bins[1..], [0.; 8]);
    }
    assert!(hog(view, 0).is_err());
}
