//! Per-class evaluation of labeled masks.
use crate::require_gray;
use plimzi_core::{ImageError, ImageView};

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Counts {
    pub true_positive: usize,
    pub false_positive: usize,
    pub false_negative: usize,
}

impl Counts {
    /// Intersection over union. Absent classes have no score.
    pub fn iou(self) -> Option<f64> {
        let tp = self.true_positive as f64;
        let union = tp + self.false_positive as f64 + self.false_negative as f64;
        (union > 0.).then_some(tp / union)
    }
    /// Sørensen–Dice coefficient, equivalent to pixel F1.
    pub fn dice(self) -> Option<f64> {
        let twice = 2. * self.true_positive as f64;
        let total = twice + self.false_positive as f64 + self.false_negative as f64;
        (total > 0.).then_some(twice / total)
    }
}

/// Compare Gray8 class IDs, including background. Optionally skip pixels
/// carrying a void label in the ground truth. Predictions at other pixels
/// always count, even when the predicted ID equals the void label.
pub fn evaluate(
    prediction: ImageView<'_>,
    truth: ImageView<'_>,
    ignore: Option<u8>,
) -> Result<[Counts; 256], ImageError> {
    require_gray(prediction)?;
    require_gray(truth)?;
    if (prediction.width(), prediction.height()) != (truth.width(), truth.height()) {
        return Err(ImageError::ShapeMismatch);
    }
    let mut scores = [Counts::default(); 256];
    for y in 0..truth.height() {
        for (&p, &t) in prediction.row(y).unwrap().iter().zip(truth.row(y).unwrap()) {
            if Some(t) == ignore {
                continue;
            }
            if p == t {
                scores[p as usize].true_positive += 1;
            } else {
                scores[p as usize].false_positive += 1;
                scores[t as usize].false_negative += 1;
            }
        }
    }
    Ok(scores)
}

#[test]
fn excludes_void_pixels_and_absent_classes() {
    use plimzi_core::PixelFormat::Gray8;
    let a = ImageView::from_bytes(3, 2, Gray8, 4, &[1, 2, 0, 99, 1, 0, 255]).unwrap();
    let b = ImageView::from_bytes(3, 2, Gray8, 3, &[1, 1, 255, 0, 0, 2]).unwrap();
    let s = evaluate(a, b, Some(255)).unwrap();
    assert_eq!(s[1].iou(), Some(1. / 3.));
    assert_eq!(s[1].dice(), Some(0.5));
    assert_eq!(s[2].dice(), Some(0.));
    assert_eq!(s[99].iou(), None);
    assert_eq!(s[255].false_positive, 1);
    let tiny = ImageView::from_bytes(1, 1, Gray8, 1, &[0]).unwrap();
    assert!(evaluate(a, tiny, None).is_err());
}
