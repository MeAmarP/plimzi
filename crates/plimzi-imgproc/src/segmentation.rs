use super::{filled, require_gray};
use plimzi_core::{Image, ImageError, ImageView, ImageViewMut, PixelFormat};

/// Counts active Gray8 pixels, including intensities 0 and 255.
pub fn histogram(input: ImageView<'_>) -> Result<[usize; 256], ImageError> {
    require_gray(input)?;
    let mut bins = [0; 256];
    for y in 0..input.height() {
        for &v in input.row(y).unwrap() {
            bins[v as usize] += 1;
        }
    }
    Ok(bins)
}

/// Maximizes between-class variance, preferring the first maximum.
/// Returns zero when the histogram has only one populated bin.
pub fn otsu_threshold(input: ImageView<'_>) -> Result<u8, ImageError> {
    let bins = histogram(input)?;
    let total = (input.width() * input.height()) as f64;
    let sum: f64 = bins
        .iter()
        .enumerate()
        .map(|(v, &n)| v as f64 * n as f64)
        .sum();
    let (mut count, mut partial, mut best, mut cutoff) = (0., 0., 0., 0);
    for (v, n) in bins.into_iter().enumerate() {
        if n == 0 {
            continue;
        }
        count += n as f64;
        if count >= total {
            break;
        }
        partial += v as f64 * n as f64;
        let variance = (total * partial - count * sum).powi(2) / (count * (total - count));
        if variance > best {
            best = variance;
            cutoff = v as u8;
        }
    }
    Ok(cutoff)
}

/// Maps Gray8 pixels strictly above the cutoff to 255 and all others to zero.
pub fn threshold(input: ImageView<'_>, cutoff: u8) -> Result<Image, ImageError> {
    require_gray(input)?;
    let mut out = Image::zeros(input.width(), input.height(), PixelFormat::Gray8)?;
    threshold_into(input, cutoff, out.view_mut())?;
    Ok(out)
}

/// Writes a binary mask into a matching Gray8 destination without allocating.
pub fn threshold_into(
    input: ImageView<'_>,
    cutoff: u8,
    mut output: ImageViewMut<'_>,
) -> Result<(), ImageError> {
    require_gray(input)?;
    let dst = output.view();
    require_gray(dst)?;
    if (dst.width(), dst.height()) != (input.width(), input.height()) {
        return Err(ImageError::ShapeMismatch);
    }
    for y in 0..input.height() {
        for (dst, &v) in output
            .row_mut(y)
            .unwrap()
            .iter_mut()
            .zip(input.row(y).unwrap())
        {
            *dst = if v > cutoff { 255 } else { 0 };
        }
    }
    Ok(())
}

/// Minimum in a 3×3 Gray8 square with replicated borders.
pub fn erode_3x3(input: ImageView<'_>) -> Result<Image, ImageError> {
    morphology(input, 255, u8::min)
}
/// Maximum in a 3×3 Gray8 square with replicated borders.
pub fn dilate_3x3(input: ImageView<'_>) -> Result<Image, ImageError> {
    morphology(input, 0, u8::max)
}

fn morphology(input: ImageView<'_>, init: u8, op: fn(u8, u8) -> u8) -> Result<Image, ImageError> {
    require_gray(input)?;
    let (w, h) = (input.width(), input.height());
    let mut out = Image::zeros(w, h, input.format())?;
    for (y, line) in out.as_bytes_mut().chunks_exact_mut(w).enumerate() {
        for (x, dst) in line.iter_mut().enumerate() {
            let mut v = init;
            for row in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                let pixels = input.row(row).unwrap();
                v = pixels[x.saturating_sub(1)..=(x + 1).min(w - 1)]
                    .iter()
                    .copied()
                    .fold(v, op);
            }
            *dst = v;
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Connectivity {
    Four,
    Eight,
}

/// Bounds are half-open. Pixel centers have integer coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct Component {
    pub label: usize,
    pub area: usize,
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
    pub centroid: (f64, f64),
}

#[derive(Debug)]
pub struct Components {
    /// Packed row-major labels. Background is zero.
    pub labels: Vec<usize>,
    /// Foreground measurements in first encounter order.
    pub regions: Vec<Component>,
}

/// Flood fills nonzero Gray8 pixels, assigning labels from one in raster order.
pub fn connected_components(
    input: ImageView<'_>,
    connectivity: Connectivity,
) -> Result<Components, ImageError> {
    components(input, connectivity, false)
}

/// Label connected runs of equal, nonzero class IDs in a Gray8 map.
/// Adjacent pixels of different classes always belong to distinct regions.
/// As in [connected_components], the output labels are unique region IDs.
pub fn class_components(
    input: ImageView<'_>,
    connectivity: Connectivity,
) -> Result<Components, ImageError> {
    components(input, connectivity, true)
}

fn components(
    input: ImageView<'_>,
    connectivity: Connectivity,
    by_class: bool,
) -> Result<Components, ImageError> {
    require_gray(input)?;
    let (w, h) = (input.width(), input.height());
    let mut labels = filled(w * h, 0)?;
    let mut regions = Vec::new();
    let mut stack = Vec::new();
    for start in 0..labels.len() {
        let (sx, sy) = (start % w, start / w);
        let class = input.row(sy).unwrap()[sx];
        if labels[start] != 0 || class == 0 {
            continue;
        }
        let label = regions.len() + 1;
        let (mut x0, mut y0, mut x1, mut y1) = (sx, sy, sx, sy);
        let (mut sum_x, mut sum_y, mut area) = (0u128, 0u128, 0usize);
        labels[start] = label;
        stack
            .try_reserve(1)
            .map_err(|_| ImageError::AllocationFailed)?;
        stack.push(start);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
            area += 1;
            sum_x += x as u128;
            sum_y += y as u128;
            for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                let row = input.row(ny).unwrap();
                for (nx, &value) in row.iter().enumerate().take(x + 2).skip(x.saturating_sub(1)) {
                    if connectivity == Connectivity::Four && nx != x && ny != y {
                        continue;
                    }
                    let next = ny * w + nx;
                    if labels[next] == 0 && value != 0 && (!by_class || class == value) {
                        labels[next] = label;
                        stack
                            .try_reserve(1)
                            .map_err(|_| ImageError::AllocationFailed)?;
                        stack.push(next);
                    }
                }
            }
        }
        regions
            .try_reserve(1)
            .map_err(|_| ImageError::AllocationFailed)?;
        regions.push(Component {
            label,
            area,
            x: x0,
            y: y0,
            width: x1 - x0 + 1,
            height: y1 - y0 + 1,
            centroid: (sum_x as f64 / area as f64, sum_y as f64 / area as f64),
        });
    }
    Ok(Components { labels, regions })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn segment_padded_region_and_measure_diagonals() {
        let src = ImageView::from_bytes(
            3,
            2,
            PixelFormat::Gray8,
            4,
            &[200, 200, 10, 255, 10, 10, 200],
        )
        .unwrap();
        let bins = histogram(src).unwrap();
        assert_eq!((bins[10], bins[200], bins[255]), (3, 3, 0));
        assert_eq!(otsu_threshold(src), Ok(10));
        let mut data = [42; 8];
        let dst = ImageViewMut::from_bytes(3, 2, PixelFormat::Gray8, 4, &mut data).unwrap();
        threshold_into(src, 10, dst).unwrap();
        assert_eq!(data, [255, 255, 0, 42, 0, 0, 255, 42]);
        let mask = threshold(src, 10).unwrap();
        let four = connected_components(mask.view(), Connectivity::Four).unwrap();
        assert_eq!(four.labels, [1, 1, 0, 0, 0, 2]);
        assert_eq!(four.regions[0].centroid, (0.5, 0.));
        let eight = connected_components(mask.view(), Connectivity::Eight).unwrap();
        assert_eq!(eight.regions.len(), 1);
        let c = &eight.regions[0];
        assert_eq!(
            (c.area, c.width, c.height, c.centroid),
            (3, 3, 2, (1., 1. / 3.))
        );
    }
    #[test]
    fn morphology_clamps_at_edges() {
        let input = Image::from_vec(3, 1, PixelFormat::Gray8, vec![90, 0, 50]).unwrap();
        assert_eq!(dilate_3x3(input.view()).unwrap().as_bytes(), [90, 90, 50]);
        let empty = erode_3x3(input.view()).unwrap();
        assert_eq!(otsu_threshold(empty.view()), Ok(0));
        assert!(
            connected_components(empty.view(), Connectivity::Four)
                .unwrap()
                .regions
                .is_empty()
        );
        let rgb = Image::zeros(1, 1, PixelFormat::Rgb8).unwrap();
        assert_eq!(histogram(rgb.view()), Err(ImageError::UnsupportedFormat));
        assert_eq!(
            threshold_into(
                input.view(),
                0,
                Image::zeros(1, 1, PixelFormat::Gray8).unwrap().view_mut()
            ),
            Err(ImageError::ShapeMismatch)
        );
    }
}

#[test]
fn preserves_boundaries_between_touching_classes() {
    let labels =
        ImageView::from_bytes(3, 2, PixelFormat::Gray8, 4, &[1, 2, 2, 42, 0, 1, 2]).unwrap();
    assert_eq!(
        connected_components(labels, Connectivity::Four)
            .unwrap()
            .regions
            .len(),
        1
    );
    assert_eq!(
        class_components(labels, Connectivity::Four).unwrap().labels,
        [1, 2, 2, 0, 3, 2]
    );
    assert_eq!(
        class_components(labels, Connectivity::Eight)
            .unwrap()
            .labels,
        [1, 2, 2, 0, 1, 2]
    );
}
