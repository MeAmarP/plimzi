//! Maximally stable extremal regions on four-connected Gray8 pixels.
use plimzi_core::{ImageError, ImageView, PixelFormat};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Polarity {
    Dark,
    Bright,
}

/// Recover the exact region by flooding from seed through pixels <= threshold
/// for dark regions, or >= threshold for bright regions.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtremalRegion {
    pub polarity: Polarity,
    pub threshold: u8,
    pub seed: [usize; 2],
    /// Inclusive minimum and maximum pixel coordinates.
    pub bounds: [[usize; 2]; 2],
    pub area: usize,
    pub variation: f64,
}

#[derive(Clone)]
struct Node {
    parent: usize,
    area: usize,
    dominant: Option<usize>,
    bounds: [[usize; 2]; 2],
    variation: f64,
    threshold: usize,
}

fn root(links: &mut [usize], mut i: usize) -> usize {
    while links[i] != i {
        links[i] = links[links[i]];
        i = links[i];
    }
    i
}

fn tree(order: &[usize], levels: &[u8], width: usize) -> Vec<Node> {
    let mut links = vec![usize::MAX; levels.len()];
    let mut nodes: Vec<_> = (0..levels.len())
        .map(|i| Node {
            parent: i,
            area: 1,
            dominant: None,
            bounds: [[i % width, i / width]; 2],
            variation: f64::INFINITY,
            threshold: 0,
        })
        .collect();
    for &i in order {
        links[i] = i;
        for j in [i.wrapping_sub(width), i + width, i.wrapping_sub(1), i + 1] {
            if j >= levels.len()
                || links[j] == usize::MAX
                || (j / width).abs_diff(i / width) + (j % width).abs_diff(i % width) != 1
            {
                continue;
            }
            let neighbor = root(&mut links, j);
            if neighbor != i {
                links[neighbor] = i;
                nodes[neighbor].parent = i;
            }
        }
    }
    // Collapse all same-level merges before computing region statistics.
    for &i in order.iter().rev() {
        let p = nodes[i].parent;
        if levels[p] == levels[nodes[p].parent] {
            nodes[i].parent = nodes[p].parent;
        }
    }
    for &i in order {
        let p = nodes[i].parent;
        if p == i {
            continue;
        }
        nodes[p].area += nodes[i].area;
        for k in 0..2 {
            nodes[p].bounds[0][k] = nodes[p].bounds[0][k].min(nodes[i].bounds[0][k]);
            nodes[p].bounds[1][k] = nodes[p].bounds[1][k].max(nodes[i].bounds[1][k]);
        }
        if levels[i] != levels[p]
            && nodes[p]
                .dominant
                .is_none_or(|j| nodes[j].area < nodes[i].area)
        {
            nodes[p].dominant = Some(i);
        }
    }
    nodes
}

// As a threshold rises, variation can decrease only when the lower
// endpoint reaches a new component. Follow the largest child at splits.
fn stability(nodes: &[Node], levels: &[u8], i: usize, delta: usize) -> (f64, usize) {
    let level = |j: usize| usize::from(levels[j]);
    let start = level(i);
    let end = level(nodes[i].parent);
    let mut best = (f64::INFINITY, start);
    let mut low = Some(i);
    while let Some(j) = low {
        let t = start.max(level(j) + delta);
        if t < end {
            let mut high = i;
            while nodes[high].parent != high && level(nodes[high].parent) <= t + delta {
                high = nodes[high].parent;
            }
            let growth = nodes[high].area - nodes[j].area;
            let v = growth as f64 / nodes[i].area as f64;
            if v < best.0 {
                best = (v, t);
            }
        }
        if t == start {
            break;
        }
        low = nodes[j].dominant;
    }
    best
}

/// Build min and max component trees. Keep local minima of relative area
/// growth over a symmetric intensity radius delta. At equal stability the
/// smaller component wins. Skip the whole image. Bounds are inclusive.
pub fn mser(
    input: ImageView<'_>,
    delta: u8,
    min_area: usize,
    max_area: usize,
    max_variation: f64,
) -> Result<Vec<ExtremalRegion>, ImageError> {
    if input.format() != PixelFormat::Gray8 {
        return Err(ImageError::UnsupportedFormat);
    }
    if delta == 0
        || min_area == 0
        || max_area < min_area
        || max_variation < 0.
        || !max_variation.is_finite()
    {
        return Err(ImageError::InvalidParameter);
    }
    let w = input.width();
    let mut levels: Vec<u8> = (0..input.height())
        .flat_map(|y| input.row(y).unwrap().iter().copied())
        .collect();
    let mut order: Vec<_> = (0..levels.len()).collect();
    order.sort_by_key(|&i| levels[i]);
    let mut result = Vec::new();
    for polarity in [Polarity::Dark, Polarity::Bright] {
        if polarity == Polarity::Bright {
            levels.iter_mut().for_each(|v| *v = 255 - *v);
            order.reverse();
        }
        let mut nodes = tree(&order, &levels, w);
        for &i in &order {
            if levels[i] == levels[nodes[i].parent] {
                continue;
            }
            let (v, t) = stability(&nodes, &levels, i, usize::from(delta));
            nodes[i].variation = v;
            nodes[i].threshold = t;
        }
        let mut keep = vec![true; levels.len()];
        for &i in &order {
            let p = nodes[i].parent;
            if levels[i] == levels[p] {
                continue;
            }
            if nodes[i].variation <= nodes[p].variation {
                keep[p] = false;
            } else {
                keep[i] = false;
            }
        }
        for (i, node) in nodes.iter().enumerate() {
            if !keep[i]
                || node.variation > max_variation
                || !(min_area..=max_area).contains(&node.area)
            {
                continue;
            }
            let t = node.threshold as u8;
            result.push(ExtremalRegion {
                polarity,
                threshold: if polarity == Polarity::Dark {
                    t
                } else {
                    255 - t
                },
                seed: [i % w, i / w],
                bounds: node.bounds,
                area: node.area,
                variation: node.variation,
            });
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reports_both_polarities_and_excludes_padding() {
        let mut pixels = [128; 12 * 7];
        for y in 2..5 {
            pixels[y * 12 + 1..y * 12 + 4].fill(0);
            pixels[y * 12 + 6..y * 12 + 8].fill(255);
        }
        let input = ImageView::from_bytes(9, 7, PixelFormat::Gray8, 12, &pixels).unwrap();
        let r = mser(input, 5, 5, 12, 0.).unwrap();
        assert_eq!(r.len(), 2);
        assert_eq!(
            (r[0].area, r[0].bounds, r[0].polarity),
            (9, [[1, 2], [3, 4]], Polarity::Dark)
        );
        assert_eq!((r[1].area, r[1].polarity), (6, Polarity::Bright));
        assert!(mser(input, 0, 1, 20, 1.).is_err());
        assert!(mser(input, 100, 1, 20, 0.).unwrap().is_empty());
    }

    #[test]
    fn every_reported_seed_reconstructs_its_area() {
        let pixels: Vec<_> = (0..19 * 23)
            .map(|i| ((i * i + 71 * i + 123) % 17 * 15) as u8)
            .collect();
        let input = ImageView::from_bytes(19, 23, PixelFormat::Gray8, 19, &pixels).unwrap();
        let regions = mser(input, 10, 2, 300, 0.8).unwrap();
        assert!(!regions.is_empty());
        for region in regions {
            let [x, y] = region.seed;
            let mut stack = vec![y * 19 + x];
            let mut seen = vec![false; pixels.len()];
            while let Some(i) = stack.pop() {
                if seen[i] {
                    continue;
                }
                let active = match region.polarity {
                    Polarity::Dark => pixels[i] <= region.threshold,
                    Polarity::Bright => pixels[i] >= region.threshold,
                };
                if !active {
                    continue;
                }
                seen[i] = true;
                if i % 19 > 0 {
                    stack.push(i - 1);
                }
                if i % 19 < 18 {
                    stack.push(i + 1);
                }
                if i >= 19 {
                    stack.push(i - 19);
                }
                if i + 19 < pixels.len() {
                    stack.push(i + 19);
                }
            }
            assert_eq!(seen.iter().filter(|&&v| v).count(), region.area);
        }
    }
}
