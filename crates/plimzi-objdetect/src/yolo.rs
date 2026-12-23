//! CPU preparation and postprocessing for YOLO detectors.
mod export;
mod masks;
pub use masks::{Instance, Instances};
#[cfg(not(target_arch = "wasm32"))]
pub mod runtime;
pub use export::Export;
mod tiny;
use crate::{
    Detection,
    detection::{MAX_CANDIDATES, suppress_by},
};
use plimzi_core::{ImageError, ImageView};
use plimzi_imgproc::resize_bilinear;
pub use tiny::{Tiny, TinyV3};

/// One RGB input, channel-first in [0, 1], with a centered letterbox.
/// The transform remembers the rounded resize and the exact left/top padding.
pub struct Input {
    data: Vec<f32>,
    size: [usize; 2],
    source: [usize; 2],
    resized: [usize; 2],
    offset: [usize; 2],
}

/// Single-image, decoded center-size predictions in model pixels.
/// Scores must be probabilities. Class IDs in the results start at one.
#[derive(Clone, Copy)]
pub enum Layout {
    /// N rows of (cx, cy, width, height, objectness, class probabilities).
    RowsWithObjectness,
    /// (4 + classes) planes of N values, without objectness.
    Channels,
}

impl Input {
    /// Resize preserving aspect ratio, repeating gray and ignoring alpha.
    /// Supply the network width and height and a gray padding value.
    pub fn new(view: ImageView<'_>, [w, h]: [usize; 2], pad: u8) -> Result<Self, ImageError> {
        if w == 0 || h == 0 || w > 4096 || h > 4096 {
            return Err(ImageError::InvalidParameter);
        }
        let source = [view.width(), view.height()];
        let scale = (w as f64 / source[0] as f64).min(h as f64 / source[1] as f64);
        let resized = source.map(|v| ((v as f64 * scale).round() as usize).max(1));
        let [rw, rh] = resized;
        let offset = [(w - rw) / 2, (h - rh) / 2];
        let image = resize_bilinear(view, rw, rh)?;
        let channels = view.format().channels();
        let mut data = Vec::new();
        data.try_reserve_exact(3 * w * h)
            .map_err(|_| ImageError::AllocationFailed)?;
        data.resize(3 * w * h, f32::from(pad) / 255.);
        for y in 0..rh {
            let row = image.view().row(y).unwrap();
            for (x, p) in row.chunks_exact(channels).enumerate() {
                let i = (y + offset[1]) * w + x + offset[0];
                for c in 0..3 {
                    data[c * w * h + i] = f32::from(p[c.min(channels - 1)]) / 255.;
                }
            }
        }
        Ok(Self {
            data,
            size: [w, h],
            source,
            resized,
            offset,
        })
    }

    pub fn samples(&self) -> &[f32] {
        &self.data
    }
    pub fn size(&self) -> [usize; 2] {
        self.size
    }

    /// Map a decoded batch of one back to the original view. Keep the best
    /// class per candidate, discard padding, clip, then apply class-wise NMS.
    /// Reject more than 4096 surviving candidates before suppression.
    pub fn decode(
        &self,
        output: &[f32],
        classes: usize,
        layout: Layout,
        min_score: f32,
        max_iou: f64,
    ) -> Result<Vec<Detection>, ImageError> {
        Ok(self
            .indexed(output, classes, layout, min_score, max_iou)?
            .into_iter()
            .map(|(_, b)| b)
            .collect())
    }

    fn indexed(
        &self,
        output: &[f32],
        classes: usize,
        layout: Layout,
        min_score: f32,
        max_iou: f64,
    ) -> Result<Vec<(usize, Detection)>, ImageError> {
        let invalid = ImageError::InvalidParameter;
        let obj = matches!(layout, Layout::RowsWithObjectness);
        let first = 4 + usize::from(obj);
        let cols = classes.checked_add(first).ok_or(invalid)?;
        if classes == 0
            || output.len() % cols != 0
            || !(0.0..=1.0).contains(&min_score)
            || !(0.0..=1.0).contains(&max_iou)
        {
            return Err(invalid);
        }
        let n = output.len() / cols;
        let mut boxes = Vec::new();
        for i in 0..n {
            let at = |j: usize| output[if obj { i * cols + j } else { j * n + i }];
            let [x, y, w, h] = [at(0), at(1), at(2), at(3)];
            if ![x, y, w, h].iter().all(|v| v.is_finite()) || w < 0. || h < 0. {
                return Err(invalid);
            }
            let confidence = if obj { at(4) } else { 1. };
            if !(0.0..=1.0).contains(&confidence) {
                return Err(invalid);
            }
            let mut best = first;
            for j in first..cols {
                if !(0.0..=1.0).contains(&at(j)) {
                    return Err(invalid);
                }
                if at(j) > at(best) {
                    best = j;
                }
            }
            let score = confidence * at(best);
            if score < min_score {
                continue;
            }
            let map = |v: f32, axis: usize| {
                ((v - self.offset[axis] as f32) / self.resized[axis] as f32).clamp(0., 1.)
                    * self.source[axis] as f32
            };
            let b = Detection {
                bounds: [
                    map(x - w / 2., 0),
                    map(y - h / 2., 1),
                    map(x + w / 2., 0),
                    map(y + h / 2., 1),
                ],
                score,
                class: best - first + 1,
            };
            if b.valid() {
                if boxes.len() == MAX_CANDIDATES {
                    return Err(invalid);
                }
                boxes.push((i, b));
            }
        }
        suppress_by(boxes, max_iou, |(_, b)| *b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::PixelFormat::*;
    #[test]
    fn respects_strides_channels_padding_and_rounded_resize() {
        let v = ImageView::from_bytes(
            2,
            2,
            Rgba8,
            9,
            &[
                255, 0, 0, 0, 0, 255, 0, 0, 90, 0, 0, 255, 0, 255, 255, 255, 0,
            ],
        )
        .unwrap();
        let i = Input::new(v, [2, 5], 0).unwrap();
        assert_eq!(
            &i.samples()[..10],
            &[0., 0., 1., 0., 0., 1., 0., 0., 0., 0.]
        );
        assert_eq!(i.samples()[14], 0.);
        assert_eq!(i.samples()[24], 1.);
        let v = ImageView::from_bytes(3, 2, Gray8, 3, &[1; 6]).unwrap();
        let i = Input::new(v, [5, 6], 114).unwrap();
        let b = i
            .decode(&[2.5, 2.5, 5., 3., 1.], 1, Layout::Channels, 0.5, 0.4)
            .unwrap();
        assert_eq!(b[0].bounds, [0., 0., 3., 2.]);
    }
    #[test]
    fn layouts_agree_and_clip_before_classwise_suppression() {
        let v = ImageView::from_bytes(4, 2, Gray8, 4, &[0; 8]).unwrap();
        let i = Input::new(v, [8, 8], 114).unwrap();
        let rows = [
            4., 4., 10., 6., 0.9, 1., 0., 4., 4., 8., 4., 1., 0.8, 0., 4., 4., 8., 4., 1., 0., 0.7,
            4., 1., 4., 2., 1., 1., 0.,
        ];
        let a = i
            .decode(&rows, 2, Layout::RowsWithObjectness, 0.7, 0.5)
            .unwrap();
        let planes = [
            4., 4., 4., 4., 4., 4., 4., 1., 10., 8., 8., 4., 6., 4., 4., 2., 0.9, 0.8, 0., 1., 0.,
            0., 0.7, 0.,
        ];
        assert_eq!(a, i.decode(&planes, 2, Layout::Channels, 0.7, 0.5).unwrap());
        assert_eq!(a.len(), 2);
        assert_eq!(a[0].bounds, [0., 0., 4., 2.]);
        assert_eq!(a[1].class, 2);
        for bad in [
            &[0.; 3][..],
            &[0., 0., 2., 2., f32::NAN],
            &[0., 0., -1., 1., 1.],
        ] {
            assert!(i.decode(bad, 1, Layout::Channels, 0., 0.).is_err());
        }
        assert!(Input::new(v, [usize::MAX, 8], 114).is_err());
    }
}
