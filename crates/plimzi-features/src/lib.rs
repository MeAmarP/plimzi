//! Grayscale corners and binary descriptor matching.
#![forbid(unsafe_code)]

use plimzi_core::{ImageError, ImageView, PixelFormat};
use plimzi_imgproc::sobel;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Corner {
    pub x: usize,
    pub y: usize,
    pub score: f64,
}

/// Shi–Tomasi minimum eigenvalue or Harris response over a 3×3 Sobel window.
#[derive(Clone, Copy, Debug)]
pub enum Detector {
    ShiTomasi,
    Harris {
        k: f64,
    },
    /// Nine adjacent samples on a radius-three circle, strictly brighter or darker.
    Fast9 {
        threshold: u8,
    },
}

impl Detector {
    /// Extracts positive 3×3 local maxima in descending response order.
    /// Quality is a fraction of the strongest response in `[0, 1]`.
    /// Equal peaks retain the first raster position in each neighborhood.
    pub fn detect(
        self,
        input: ImageView<'_>,
        quality: f64,
        limit: usize,
    ) -> Result<Vec<Corner>, ImageError> {
        if input.format() != PixelFormat::Gray8 {
            return Err(ImageError::UnsupportedFormat);
        }
        if !(0.0..=1.0).contains(&quality)
            || matches!(self,Self::Harris{k} if !(0.0..0.25).contains(&k))
        {
            return Err(ImageError::InvalidParameter);
        }
        let (w, h) = (input.width(), input.height());
        let margin = if matches!(self, Self::Fast9 { .. }) {
            3
        } else {
            2
        };
        if limit == 0 || w <= 2 * margin || h <= 2 * margin {
            return Ok(Vec::new());
        }
        let gradient = if margin == 2 {
            sobel(input)?
        } else {
            Vec::new()
        };
        let mut scores = Vec::new();
        scores
            .try_reserve_exact(w * h)
            .map_err(|_| ImageError::AllocationFailed)?;
        scores.resize(w * h, 0.);
        let mut maximum = 0f64;
        for y in margin..h - margin {
            for x in margin..w - margin {
                let score = match self {
                    Self::Fast9 { threshold } => fast(input, x, y, threshold),
                    _ => {
                        let (mut a, mut b, mut c) = (0., 0., 0.);
                        for v in y - 1..=y + 1 {
                            for u in x - 1..=x + 1 {
                                let (dx, dy) = gradient[v * w + u];
                                let (dx, dy) = (f64::from(dx), f64::from(dy));
                                a += dx * dx;
                                b += dx * dy;
                                c += dy * dy;
                            }
                        }
                        if let Self::Harris { k } = self {
                            a * c - b * b - k * (a + c).powi(2)
                        } else {
                            0.5 * (a + c - (a - c).hypot(2. * b))
                        }
                    }
                };
                scores[y * w + x] = score;
                maximum = maximum.max(score);
            }
        }
        let mut peaks = Vec::new();
        for (i, &score) in scores.iter().enumerate() {
            if score <= 0. || score < quality * maximum {
                continue;
            }
            let (x, y) = (i % w, i / w);
            let stronger = (y - 1..=y + 1).any(|v| {
                (x - 1..=x + 1).any(|u| {
                    let j = v * w + u;
                    scores[j] > score || (scores[j] == score && j < i)
                })
            });
            if !stronger {
                peaks
                    .try_reserve(1)
                    .map_err(|_| ImageError::AllocationFailed)?;
                peaks.push(Corner { x, y, score });
            }
        }
        peaks.sort_unstable_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then(a.y.cmp(&b.y))
                .then(a.x.cmp(&b.x))
        });
        peaks.truncate(limit);
        Ok(peaks)
    }
}

fn fast(input: ImageView<'_>, x: usize, y: usize, threshold: u8) -> f64 {
    const CIRCLE: [(isize, isize); 16] = [
        (0, -3),
        (1, -3),
        (2, -2),
        (3, -1),
        (3, 0),
        (3, 1),
        (2, 2),
        (1, 3),
        (0, 3),
        (-1, 3),
        (-2, 2),
        (-3, 1),
        (-3, 0),
        (-3, -1),
        (-2, -2),
        (-1, -3),
    ];
    let center = i16::from(input.row(y).unwrap()[x]);
    let diffs = CIRCLE.map(|(u, v)| {
        i16::from(input.row(y.wrapping_add_signed(v)).unwrap()[x.wrapping_add_signed(u)]) - center
    });
    let mut score = 0;
    for start in 0..16 {
        for sign in [-1, 1] {
            let contrast = (0..9)
                .map(|k| sign * diffs[(start + k) % 16])
                .min()
                .unwrap();
            score = score.max(contrast);
        }
    }
    if score > i16::from(threshold) {
        f64::from(score)
    } else {
        0.
    }
}

pub type Descriptor = [u8; 32];

/// Unoriented BRIEF-style descriptor using 256 deterministic comparisons in
/// a 15×15 patch. The sampling pattern is specific to Plimzi.
pub fn brief(input: ImageView<'_>, x: usize, y: usize) -> Result<Descriptor, ImageError> {
    if input.format() != PixelFormat::Gray8 {
        return Err(ImageError::UnsupportedFormat);
    }
    if x < 7 || y < 7 {
        return Err(ImageError::OutOfBounds);
    }
    let patch = input.crop(x - 7, y - 7, 15, 15)?;
    let mut state = 0x912a54c3u32;
    let mut sample = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let index = (state % 225) as usize;
        patch.row(index / 15).unwrap()[index % 15]
    };
    let mut desc = [0; 32];
    for byte in &mut desc {
        for bit in 0..8 {
            *byte |= u8::from(sample() < sample()) << bit;
        }
    }
    Ok(desc)
}

/// Exact Hamming nearest neighbor with lowest-index tie breaking.
pub fn nearest(query: &Descriptor, train: &[Descriptor]) -> Option<(usize, u32)> {
    train
        .iter()
        .enumerate()
        .map(|(i, d)| (i, distance(query, d)))
        .min_by_key(|&(_, d)| d)
}

fn distance(a: &Descriptor, b: &Descriptor) -> u32 {
    a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum()
}

/// Exact metric index for binary descriptors, using a Burkhard–Keller tree.
#[derive(Default)]
pub struct Index {
    nodes: Vec<(Descriptor, std::collections::BTreeMap<u32, usize>)>,
}

impl Index {
    /// Returns a stable index. Duplicate descriptors share the first index.
    pub fn insert(&mut self, value: Descriptor) -> usize {
        let id = self.nodes.len();
        let mut i = 0;
        while let Some((current, children)) = self.nodes.get_mut(i) {
            let d = distance(current, &value);
            if d == 0 {
                return i;
            }
            i = *children.entry(d).or_insert(id);
        }
        self.nodes.push((value, Default::default()));
        id
    }

    pub fn nearest(&self, query: &Descriptor) -> Option<(usize, u32)> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut stack = vec![0];
        let mut best = (u32::MAX, 0);
        while let Some(i) = stack.pop() {
            let (value, children) = &self.nodes[i];
            let d = distance(query, value);
            best = best.min((d, i));
            stack.extend(
                children
                    .range(d.saturating_sub(best.0)..=d + best.0)
                    .map(|(_, i)| *i),
            );
        }
        Some((best.1, best.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::Image;
    use plimzi_imgproc::warp_perspective;
    #[test]
    fn detects_translated_corners_and_recovers_descriptors() {
        let mut img = Image::zeros(35, 35, PixelFormat::Gray8).unwrap();
        for y in 10..23 {
            img.view_mut().row_mut(y).unwrap()[10..23].fill(255);
        }
        let moved = warp_perspective(
            img.view(),
            35,
            35,
            [[1., 0., -2.], [0., 1., -1.], [0., 0., 1.]],
        )
        .unwrap();
        for detector in [
            Detector::ShiTomasi,
            Detector::Harris { k: 0.04 },
            Detector::Fast9 { threshold: 50 },
        ] {
            let src = detector.detect(img.view(), 0.1, 10).unwrap();
            let dst = detector.detect(moved.view(), 0.1, 10).unwrap();
            assert_eq!(src.len(), 4);
            assert_eq!(dst.len(), 4);
            let train: Vec<_> = dst
                .iter()
                .map(|p| brief(moved.view(), p.x, p.y).unwrap())
                .collect();
            for p in src {
                let d = brief(img.view(), p.x, p.y).unwrap();
                let (i, dist) = nearest(&d, &train).unwrap();
                assert_eq!((dst[i].x, dst[i].y, dist), (p.x + 2, p.y + 1, 0));
            }
        }
        assert_eq!(brief(img.view(), 0, 0), Err(ImageError::OutOfBounds));
    }
    #[test]
    fn indexed_search_agrees_with_brute_force() {
        let mut index = Index::default();
        assert_eq!(index.nearest(&[0; 32]), None);
        let train: Vec<_> = (0..100).map(|i| [i; 32]).collect();
        for &d in &train {
            index.insert(d);
        }
        for i in 0..=255 {
            assert_eq!(index.nearest(&[i; 32]), nearest(&[i; 32], &train));
        }
    }
}

mod line;
pub use line::line_descriptor;

/// A feature in original image coordinates. Angles are clockwise radians
/// from +X with Y pointing down. Response scales are detector-specific.
#[derive(Clone, Debug)]
pub struct Keypoint<D> {
    pub position: [f64; 2],
    pub angle: f64,
    pub scale: f64,
    pub response: f64,
    pub descriptor: D,
}

mod orb;
pub use orb::orb;

mod sift;
pub use sift::{SiftDescriptor, nearest_sift, sift};

mod mser;
pub use mser::{ExtremalRegion, Polarity, mser};
