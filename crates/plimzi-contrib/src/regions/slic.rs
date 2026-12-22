use super::{Partition, gray};
use plimzi_core::{ImageError, ImageView};

fn buffer<T: Clone>(len: usize, value: T) -> Result<Vec<T>, ImageError> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| ImageError::AllocationFailed)?;
    data.resize(len, value);
    Ok(data)
}

/// Gray8 SLIC-style superpixels with local k-means and four-connected labels.
/// Each cell searches its own seed and the eight adjacent seeds. Compactness
/// is the intensity difference equivalent to one grid step. Larger values
/// give squarer regions. Use 1–100 iterations. Labels start at zero and
/// disconnected islands split into separate regions.
pub fn superpixels(
    input: ImageView<'_>,
    step: usize,
    compactness: f64,
    iterations: usize,
) -> Result<Partition, ImageError> {
    gray(input)?;
    let (w, h) = (input.width(), input.height());
    if step == 0
        || step > w.max(h)
        || !(1..=100).contains(&iterations)
        || !compactness.is_finite()
        || compactness <= 0.
    {
        return Err(ImageError::InvalidParameter);
    }
    let (cols, rows) = (w.div_ceil(step), h.div_ceil(step));
    let center = |i: usize, extent: usize| i * step + (extent - i * step).min(step) / 2;
    let mut seeds = buffer(cols * rows, [0.; 3])?;
    for (i, seed) in seeds.iter_mut().enumerate() {
        let (x, y) = (center(i % cols, w), center(i / cols, h));
        *seed = [x as f64, y as f64, f64::from(input.row(y).unwrap()[x])];
    }
    // Normalize both terms to keep the squared cost finite.
    let scale = compactness.max(1.);
    let weight = (compactness / scale / step as f64).powi(2);
    let mut labels = buffer(w * h, usize::MAX)?;
    let mut sums = buffer(seeds.len(), [0.; 4])?;
    for _ in 0..iterations {
        sums.fill([0.; 4]);
        let mut changed = false;
        for (y, line) in labels.chunks_exact_mut(w).enumerate() {
            let gy = y / step;
            for (x, (label, &v)) in line.iter_mut().zip(input.row(y).unwrap()).enumerate() {
                let gx = x / step;
                let intensity = f64::from(v);
                let mut best = (f64::INFINITY, 0);
                for r in gy.saturating_sub(1)..=(gy + 1).min(rows - 1) {
                    for c in gx.saturating_sub(1)..=(gx + 1).min(cols - 1) {
                        let k = r * cols + c;
                        let [u, v, mean] = seeds[k];
                        let spatial = (x as f64 - u).powi(2) + (y as f64 - v).powi(2);
                        let cost = ((intensity - mean) / scale).powi(2) + weight * spatial;
                        if cost < best.0 {
                            best = (cost, k);
                        }
                    }
                }
                changed |= *label != best.1;
                *label = best.1;
                let s = &mut sums[best.1];
                s[0] += x as f64;
                s[1] += y as f64;
                s[2] += intensity;
                s[3] += 1.;
            }
        }
        if !changed {
            break;
        }
        for (seed, &[x, y, v, count]) in seeds.iter_mut().zip(&sums) {
            if count > 0. {
                *seed = [x / count, y / count, v / count];
            }
        }
    }
    connected(&labels, w)
}

// Flood in raster order so the final numbering depends only on membership.
fn connected(clusters: &[usize], width: usize) -> Result<Partition, ImageError> {
    let mut labels = buffer(clusters.len(), usize::MAX)?;
    let mut stack = Vec::new();
    let mut count = 0;
    for i in 0..clusters.len() {
        if labels[i] != usize::MAX {
            continue;
        }
        labels[i] = count;
        stack
            .try_reserve(1)
            .map_err(|_| ImageError::AllocationFailed)?;
        stack.push(i);
        while let Some(k) = stack.pop() {
            let x = k % width;
            let neighbors = [
                (x > 0).then(|| k - 1),
                (x + 1 < width).then_some(k + 1),
                k.checked_sub(width),
                (k + width < clusters.len()).then_some(k + width),
            ];
            for j in neighbors.into_iter().flatten() {
                if clusters[j] == clusters[i] && labels[j] == usize::MAX {
                    labels[j] = count;
                    stack
                        .try_reserve(1)
                        .map_err(|_| ImageError::AllocationFailed)?;
                    stack.push(j);
                }
            }
        }
        count += 1;
    }
    Ok(Partition { labels, count })
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::PixelFormat;

    #[test]
    fn follows_a_step_offset_from_the_initial_grid() {
        let row = [0, 0, 0, 255, 255, 255, 255, 255, 99];
        let pixels = row.repeat(4);
        let view = ImageView::from_bytes(8, 4, PixelFormat::Gray8, 9, &pixels).unwrap();
        let parts = superpixels(view, 4, 10., 5).unwrap();
        assert_eq!(parts.count, 2);
        assert_eq!(parts.labels, [0, 0, 0, 1, 1, 1, 1, 1].repeat(4));
        assert_eq!(superpixels(view, 1, 5., 2).unwrap().count, 32);
        assert!(superpixels(view, 0, 1., 1).is_err());
        assert!(superpixels(view, 4, 0., 1).is_err());
        assert!(superpixels(view, 4, 1., 101).is_err());
    }

    #[test]
    fn splits_diagonals_and_handles_partial_cells() {
        assert_eq!(connected(&[1, 2, 2, 1], 2).unwrap().labels, [0, 1, 2, 3]);
        let view = ImageView::from_bytes(1, 5, PixelFormat::Gray8, 1, &[30; 5]).unwrap();
        let parts = superpixels(view, 3, 10., 10).unwrap();
        assert_eq!(parts.labels, [0, 0, 0, 1, 1]);
    }
}
