//! Hierarchical segmentation by merging neighboring pixels in order of contrast.
mod slic;
use super::gray;
use plimzi_core::{ImageError, ImageView};
pub use slic::superpixels;

/// Packed row-major labels numbered from zero in first encounter order.
#[derive(Debug, PartialEq, Eq)]
pub struct Partition {
    pub labels: Vec<usize>,
    pub count: usize,
}

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

/// Produces nested Gray8 partitions at strictly increasing contrast cutoffs.
/// An edge connects four-neighbors whose absolute difference is at most
/// the cutoff. A gradual ramp can connect endpoints of very different intensity.
/// Storage grows with pixel count times the number of requested levels.
pub fn hierarchy(input: ImageView<'_>, levels: &[u8]) -> Result<Vec<Partition>, ImageError> {
    gray(input)?;
    if levels.is_empty() || levels.windows(2).any(|p| p[0] >= p[1]) {
        return Err(ImageError::InvalidParameter);
    }
    let (w, h) = (input.width(), input.height());
    let n = w * h;
    let mut edges = Vec::new();
    edges
        .try_reserve_exact(2 * n - w - h)
        .map_err(|_| ImageError::AllocationFailed)?;
    for y in 0..h {
        let row = input.row(y).unwrap();
        for x in 0..w {
            let i = y * w + x;
            if x > 0 {
                edges.push((row[x].abs_diff(row[x - 1]), i, i - 1));
            }
            if let Some(next) = input.row(y + 1) {
                edges.push((row[x].abs_diff(next[x]), i, i + w));
            }
        }
    }
    edges.sort_unstable();
    let mut parent: Vec<_> = (0..n).collect();
    let mut sizes = vec![1; n];
    let mut offset = 0;
    let mut partitions = Vec::with_capacity(levels.len());
    for &level in levels {
        while let Some(&(delta, i, j)) = edges.get(offset) {
            if delta > level {
                break;
            }
            offset += 1;
            let (mut a, mut b) = (root(&mut parent, i), root(&mut parent, j));
            if a != b {
                if sizes[a] < sizes[b] {
                    std::mem::swap(&mut a, &mut b);
                }
                parent[b] = a;
                sizes[a] += sizes[b];
            }
        }
        let mut ids = vec![usize::MAX; n];
        let mut count = 0;
        let mut labels = Vec::new();
        labels
            .try_reserve_exact(n)
            .map_err(|_| ImageError::AllocationFailed)?;
        for i in 0..n {
            let id = &mut ids[root(&mut parent, i)];
            if *id == usize::MAX {
                *id = count;
                count += 1;
            }
            labels.push(*id);
        }
        partitions.push(Partition { labels, count });
    }
    Ok(partitions)
}

#[test]
fn merges_without_crossing_padding_or_diagonals() {
    let image = ImageView::from_bytes(
        3,
        2,
        plimzi_core::PixelFormat::Gray8,
        4,
        &[0, 1, 100, 50, 99, 100, 0],
    )
    .unwrap();
    let p = hierarchy(image, &[0, 1, 98, 100]).unwrap();
    assert_eq!(p[0].count, 6);
    assert_eq!(p[1].labels, [0, 0, 1, 2, 2, 3]);
    assert_eq!(p[2], p[1]);
    assert_eq!(p[3].count, 1);
    assert!(hierarchy(image, &[4, 4]).is_err());
}
