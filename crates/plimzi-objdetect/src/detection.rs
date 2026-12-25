//! Variable-size detections from dense segmentation or decoded detector rows.
use plimzi_core::{ImageError, ImageView};
use plimzi_imgproc::{Connectivity, class_components};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detection {
    /// Half-open pixel boundaries in left, top, right, bottom order.
    pub bounds: [f32; 4],
    pub class: usize,
    pub score: f32,
}

impl Detection {
    pub(crate) fn valid(self) -> bool {
        let [x, y, r, b] = self.bounds;
        self.bounds.iter().all(|v| v.is_finite()) && x < r && y < b && self.score.is_finite()
    }

    /// Intersection over union for finite, nonempty rectangles.
    pub fn iou(self, other: Self) -> f64 {
        let [x, y, r, b] = self.bounds.map(f64::from);
        let [u, v, s, t] = other.bounds.map(f64::from);
        let overlap = (r.min(s) - x.max(u)).max(0.) * (b.min(t) - y.max(v)).max(0.);
        overlap / ((r - x) * (b - y) + (s - u) * (t - v) - overlap)
    }
}

/// Convert equal-class connected components into boxes, in raster encounter
/// order. Label zero is background. Each score is the average of the packed
/// row-major pixel scores belonging to the region, excluding holes.
pub fn from_labels(
    labels: ImageView<'_>,
    scores: &[f32],
    connectivity: Connectivity,
    min_area: usize,
) -> Result<Vec<Detection>, ImageError> {
    if scores.len() != labels.width() * labels.height() {
        return Err(ImageError::ShapeMismatch);
    }
    if min_area == 0 || !scores.iter().all(|s| s.is_finite()) {
        return Err(ImageError::InvalidParameter);
    }
    let components = class_components(labels, connectivity)?;
    let mut stats = vec![(0u8, 0f64); components.regions.len() + 1];
    for (i, &label) in components.labels.iter().enumerate() {
        if label != 0 {
            let stat = &mut stats[label];
            stat.0 = labels.row(i / labels.width()).unwrap()[i % labels.width()];
            stat.1 += f64::from(scores[i]);
        }
    }
    Ok(components
        .regions
        .iter()
        .filter(|r| r.area >= min_area)
        .map(|r| {
            let (class, sum) = stats[r.label];
            Detection {
                bounds: [r.x, r.y, r.x + r.width, r.y + r.height].map(|n| n as f32),
                class: usize::from(class),
                score: (sum / r.area as f64) as f32,
            }
        })
        .collect())
}

pub(crate) const MAX_CANDIDATES: usize = 4096;

/// Greedy class-wise non-maximum suppression in descending score order.
/// Ties preserve input order. IoU equal to the threshold is retained.
/// At most 4096 candidates are accepted before quadratic comparison.
pub fn suppress(boxes: Vec<Detection>, max_iou: f64) -> Result<Vec<Detection>, ImageError> {
    suppress_by(boxes, max_iou, |b| *b)
}

pub(crate) fn suppress_by<T>(
    mut boxes: Vec<T>,
    max_iou: f64,
    get: impl Fn(&T) -> Detection,
) -> Result<Vec<T>, ImageError> {
    if !(0.0..=1.0).contains(&max_iou)
        || boxes.len() > MAX_CANDIDATES
        || !boxes.iter().all(|b| get(b).valid())
    {
        return Err(ImageError::InvalidParameter);
    }
    boxes.sort_by(|a, b| get(b).score.total_cmp(&get(a).score));
    let mut kept = Vec::new();
    for b in boxes {
        if !kept
            .iter()
            .any(|a| get(a).class == get(&b).class && get(a).iou(get(&b)) > max_iou)
        {
            kept.push(b);
        }
    }
    Ok(kept)
}

/// Decode packed rows `[cx, cy, width, height, objectness, p1, ..., pN]`
/// with pixel coordinates and probabilities in [0, 1]. Choose the highest
/// probability class (IDs begin at 1), multiply by objectness, clip to
/// `[width, height]`, discard empty or low-scoring boxes, then [suppress].
/// Accepts already decoded coordinates, without anchor or stride transforms.
pub fn decode_boxes(
    rows: &[f32],
    classes: usize,
    [width, height]: [usize; 2],
    min_score: f32,
    max_iou: f64,
) -> Result<Vec<Detection>, ImageError> {
    let invalid = ImageError::InvalidParameter;
    let cols = classes.checked_add(5).ok_or(invalid)?;
    if classes == 0
        || width == 0
        || height == 0
        || rows.len() % cols != 0
        || !(0.0..=1.0).contains(&min_score)
    {
        return Err(invalid);
    }
    let mut boxes = Vec::new();
    for row in rows.chunks_exact(cols) {
        if !row[..4].iter().all(|v| v.is_finite())
            || !row[4..].iter().all(|v| (0.0..=1.0).contains(v))
            || row[2] < 0.
            || row[3] < 0.
        {
            return Err(invalid);
        }
        let mut best = 5;
        for i in 6..cols {
            if row[i] > row[best] {
                best = i;
            }
        }
        let score = row[4] * row[best];
        if score < min_score {
            continue;
        }
        let (x, y, w, h) = (row[0], row[1], row[2] * 0.5, row[3] * 0.5);
        let b = Detection {
            bounds: [
                (x - w).max(0.),
                (y - h).max(0.),
                (x + w).min(width as f32),
                (y + h).min(height as f32),
            ],
            class: best - 4,
            score,
        };
        if b.valid() {
            if boxes.len() == MAX_CANDIDATES {
                return Err(invalid);
            }
            boxes.push(b);
        }
    }
    suppress(boxes, max_iou)
}

pub(crate) fn split_predictions(
    data: &[f32],
    count: usize,
    classes: usize,
) -> Result<(&[f32], &[f32]), ImageError> {
    let invalid = ImageError::InvalidParameter;
    let len = classes
        .checked_add(4)
        .and_then(|stride| count.checked_mul(stride))
        .ok_or(invalid)?;
    if data.len() != len || count == 0 || classes == 0 {
        return Err(invalid);
    }
    Ok(data.split_at(count * 4))
}

pub(crate) fn predictions<'a>(
    boxes: &'a [f32],
    scores: &'a [f32],
    image: [usize; 2],
    classes: usize,
    min_score: f32,
) -> Result<impl Iterator<Item = (&'a [f32], &'a [f32])>, ImageError> {
    if image.contains(&0)
        || classes == 0
        || boxes.is_empty()
        || boxes.len() % 4 != 0
        || (boxes.len() / 4).checked_mul(classes) != Some(scores.len())
        || !(0.0..=1.).contains(&min_score)
        || !scores.iter().all(|p| (0.0..=1.).contains(p))
    {
        return Err(ImageError::InvalidParameter);
    }
    Ok(boxes.chunks_exact(4).zip(scores.chunks_exact(classes)))
}

pub(crate) fn normalized_bounds(
    row: &[f32],
    image: [usize; 2],
) -> Result<Option<[f32; 4]>, ImageError> {
    if !row.iter().all(|v| (0.0..=1.).contains(v)) {
        return Err(ImageError::InvalidParameter);
    }
    let [w, h] = image.map(|d| d as f32);
    clipped_bounds([row[0] * w, row[1] * h, row[2] * w, row[3] * h], image)
}

pub(crate) fn clipped_bounds(
    [x, y, w, h]: [f32; 4],
    image: [usize; 2],
) -> Result<Option<[f32; 4]>, ImageError> {
    if ![x, y, w, h].iter().all(|v| v.is_finite()) {
        return Err(ImageError::InvalidParameter);
    }
    let bounds = [
        (x - w * 0.5).max(0.),
        (y - h * 0.5).max(0.),
        (x + w * 0.5).min(image[0] as f32),
        (y + h * 0.5).min(image[1] as f32),
    ];
    Ok((bounds[0] < bounds[2] && bounds[1] < bounds[3]).then_some(bounds))
}

// Keep the first class on ties. Callers pass only foreground probabilities.
pub(crate) fn push_best(
    out: &mut Vec<Detection>,
    bounds: [f32; 4],
    scores: &[f32],
    min_score: f32,
) -> Result<(), ImageError> {
    let mut best = 0;
    for i in 1..scores.len() {
        if scores[i] > scores[best] {
            best = i;
        }
    }
    if scores[best] >= min_score {
        if out.len() == MAX_CANDIDATES {
            return Err(ImageError::InvalidParameter);
        }
        out.push(Detection {
            bounds,
            class: best + 1,
            score: scores[best],
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::PixelFormat;

    #[test]
    fn extracts_scored_regions_without_merging_touching_classes() {
        let mask =
            ImageView::from_bytes(3, 2, PixelFormat::Gray8, 4, &[1, 1, 2, 42, 0, 1, 2]).unwrap();
        let scores = [0.5, 0.75, 1., 0., 1., 0.5];
        let boxes = from_labels(mask, &scores, Connectivity::Four, 2).unwrap();
        assert_eq!(
            boxes,
            [
                Detection {
                    bounds: [0., 0., 2., 2.],
                    class: 1,
                    score: 0.75
                },
                Detection {
                    bounds: [2., 0., 3., 2.],
                    class: 2,
                    score: 0.75
                },
            ]
        );
        assert_eq!(
            from_labels(mask, &scores, Connectivity::Four, 3).unwrap(),
            boxes[..1]
        );
        assert_eq!(
            from_labels(mask, &scores[..5], Connectivity::Four, 1),
            Err(ImageError::ShapeMismatch)
        );
    }

    #[test]
    fn clips_boxes_and_suppresses_only_same_class_overlaps() {
        let rows = [
            [1., 1., 4., 4., 0.75, 1., 0.],
            [1., 1., 3., 3., 1., 0.8, 0.],
            [1., 1., 4., 4., 1., 0., 0.75],
            [7., 7., 2., 2., 1., 1., 0.],
            [3., 3., 2., 2., 0.5, 0.5, 0.5],
        ]
        .concat();
        let boxes = decode_boxes(&rows, 2, [4, 4], 0.75, 0.5).unwrap();
        assert_eq!(
            boxes,
            [
                Detection {
                    bounds: [0., 0., 2.5, 2.5],
                    class: 1,
                    score: 0.8
                },
                Detection {
                    bounds: [0., 0., 3., 3.],
                    class: 2,
                    score: 0.75
                },
            ]
        );
        let same = vec![boxes[0], boxes[0]];
        assert_eq!(suppress(same, 1.).unwrap().len(), 2);
    }

    #[test]
    fn rejects_incomplete_or_invalid_detector_rows_and_unbounded_suppression() {
        for row in [
            &[0.; 5][..],
            &[0., 0., 1., 1., 1., f32::NAN],
            &[0., 0., -1., 1., 1., 1.],
        ] {
            assert!(decode_boxes(row, 1, [3, 3], 0., 0.).is_err());
        }
        assert!(decode_boxes(&[], usize::MAX, [3, 3], 0., 0.).is_err());
        assert!(decode_boxes(&[], 1, [3, 3], 0., f64::NAN).is_err());
        let b = Detection {
            bounds: [0., 0., 1., 1.],
            class: 1,
            score: 1.,
        };
        assert!(suppress(vec![b; 4097], 0.5).is_err());
    }
}
