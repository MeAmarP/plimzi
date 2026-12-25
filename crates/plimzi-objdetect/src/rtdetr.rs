//! RT-DETR postprocessing for normalized center-size boxes and sigmoid probabilities.
//! Apply sigmoid to logits before decoding. Class IDs start at one, without a background column.
use crate::{
    Detection,
    detection::{
        MAX_CANDIDATES, normalized_bounds, predictions, push_best, split_predictions, suppress,
    },
};
use plimzi_core::ImageError;

/// Decode the best class per query and run class-wise greedy NMS.
/// Pass boxes in `[N, 4]` order (cx, cy, width, height), scores in `[N, classes]`
/// order and the original image size as `[width, height]`. Use [top_k] for
/// independent class predictions without suppression.
pub fn decode(
    boxes: &[f32],
    scores: &[f32],
    image: [usize; 2],
    classes: usize,
    min_score: f32,
    max_iou: f64,
) -> Result<Vec<Detection>, ImageError> {
    let mut out = Vec::new();
    for (row, probs) in predictions(boxes, scores, image, classes, min_score)? {
        if let Some(bounds) = normalized_bounds(row, image)? {
            push_best(&mut out, bounds, probs, min_score)?;
        }
    }
    suppress(out, max_iou)
}

/// Rank query/class pairs without NMS. Multiple classes can share a box.
/// Return up to `k` nonempty detections in descending score order, breaking
/// ties by query then class. The limit is 1 to 4096. Inputs follow [decode].
pub fn top_k(
    boxes: &[f32],
    scores: &[f32],
    image: [usize; 2],
    classes: usize,
    min_score: f32,
    k: usize,
) -> Result<Vec<Detection>, ImageError> {
    if !(1..=MAX_CANDIDATES).contains(&k) {
        return Err(ImageError::InvalidParameter);
    }
    let mut out = Vec::new();
    let rank = |a: &Detection, b: &Detection| b.score.total_cmp(&a.score);
    for (row, probs) in predictions(boxes, scores, image, classes, min_score)? {
        let Some(bounds) = normalized_bounds(row, image)? else {
            continue;
        };
        for (j, &score) in probs.iter().enumerate() {
            if score >= min_score {
                out.push(Detection {
                    bounds,
                    class: j + 1,
                    score,
                });
                // Bound temporary storage even for dense, low-threshold exports.
                if out.len() == 2 * k {
                    out.sort_by(rank);
                    out.truncate(k);
                }
            }
        }
    }
    out.sort_by(rank);
    out.truncate(k);
    Ok(out)
}

/// Decode one exact concatenation of all boxes followed by all scores using [decode].
pub fn from_combined(
    data: &[f32],
    image: [usize; 2],
    num_queries: usize,
    classes: usize,
    min_score: f32,
    max_iou: f64,
) -> Result<Vec<Detection>, ImageError> {
    let (boxes, scores) = split_predictions(data, num_queries, classes)?;
    decode(boxes, scores, image, classes, min_score, max_iou)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_single_query_to_centered_box() {
        let data = [0.5, 0.5, 0.4, 0.4, 0.8, 0.3];
        let det = from_combined(&data, [100; 2], 1, 2, 0.5, 0.5).unwrap();
        assert_eq!(
            det,
            [Detection {
                bounds: [30., 30., 70., 70.],
                class: 1,
                score: 0.8
            }]
        );
    }

    #[test]
    fn keeps_scores_local_and_clips_rectangular_images() {
        let boxes = [0.1, 0.1, 0.5, 0.5, 0.8, 0.8, 0.5, 0.5];
        let scores = [0.1, 0.2, 0.9, 0.1];
        let det = decode(&boxes, &scores, [200, 100], 2, 0.5, 0.5).unwrap();
        assert_eq!(
            det,
            [Detection {
                bounds: [110., 55., 200., 100.],
                class: 1,
                score: 0.9
            }]
        );
        let det = decode(&boxes, &scores, [200, 100], 2, 0.2, 0.5).unwrap();
        assert_eq!(det[1].bounds, [0., 0., 70., 35.]);
        assert_eq!(det[1].class, 2);
    }

    #[test]
    fn suppresses_only_overlapping_boxes_of_the_same_class() {
        let boxes = [0.5; 12];
        let scores = [0.9, 0.1, 0.7, 0.3, 0.1, 0.8];
        let det = decode(&boxes, &scores, [200; 2], 2, 0.5, 0.5).unwrap();
        assert_eq!(
            det.iter().map(|b| (b.class, b.score)).collect::<Vec<_>>(),
            [(1, 0.9), (2, 0.8)]
        );
    }

    #[test]
    fn ranks_pairs_without_nms_and_preserves_ties() {
        let boxes = [0.5; 12];
        let scores = [0.7, 0.7, 0.7, 0.7, 0.8, 0.9];
        let det = top_k(&boxes, &scores, [100; 2], 2, 0., 3).unwrap();
        assert_eq!(
            det.iter().map(|b| (b.class, b.score)).collect::<Vec<_>>(),
            [(2, 0.9), (1, 0.8), (1, 0.7)]
        );
        assert!(top_k(&boxes, &scores, [100; 2], 2, 0., 0).is_err());
        assert!(top_k(&boxes, &scores, [100; 2], 2, 0., MAX_CANDIDATES + 1).is_err());
    }

    #[test]
    fn rejects_invalid_inputs_and_combined_lengths() {
        for bad in [f32::NAN, f32::INFINITY, -0.1, 1.1] {
            assert!(decode(&[0.5; 4], &[bad, 0.9], [100; 2], 2, 0., 0.).is_err());
            assert!(decode(&[bad; 4], &[0.5], [100; 2], 1, 0., 0.).is_err());
            assert!(decode(&[0.5; 4], &[0.5], [100; 2], 1, bad, 0.).is_err());
        }
        for (n, c) in [
            (0, 2),
            (1, 0),
            (1, 1),
            (1, 3),
            (usize::MAX, 2),
            (2, usize::MAX),
        ] {
            assert!(from_combined(&[0.; 6], [100; 2], n, c, 0., 0.).is_err());
        }
        assert!(decode(&[0.; 8], &[0.5], [100; 2], usize::MAX, 0., 0.).is_err());
        assert!(decode(&[0.; 4], &[0.5], [0, 1], 1, 0., 0.).is_err());
        assert!(decode(&[0.; 4], &[0.5], [1, 1], 1, 0., f64::NAN).is_err());
    }

    #[test]
    fn counts_only_nonempty_candidates_toward_limit() {
        let mut boxes = vec![0.5; 4 * (MAX_CANDIDATES + 1)];
        let scores = vec![1.; MAX_CANDIDATES + 1];
        assert!(decode(&boxes, &scores, [1; 2], 1, 0., 0.).is_err());
        boxes[2] = 0.;
        assert_eq!(decode(&boxes, &scores, [1; 2], 1, 0., 0.).unwrap().len(), 1);
    }
}
