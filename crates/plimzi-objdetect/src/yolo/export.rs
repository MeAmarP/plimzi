//! Decoding contracts for exported, batch-one float32 detectors.
use super::{Input, Layout};
use crate::Detection;
use plimzi_core::ImageError;

/// Select by the exported output layout, independent of the training framework.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Export {
    /// Darknet YOLOv1 VOC vector: 49×20 class probabilities, 49×2
    /// confidences, then 98 center offsets and square-root sizes.
    /// Scores from the linear output layer are clamped to [0, 1].
    VocGrid,
    /// Pre-NMS rows of center, size, objectness and class probabilities.
    /// Common in YOLOv5, YOLOv6 and YOLOv7 exports.
    Rows { classes: usize },
    /// Decoded [batch, coordinate and class channels, candidates] without objectness.
    Channels { classes: usize },
    /// YOLOv8 segmentation head with 32 quarter-resolution prototypes.
    Segmentation { classes: usize },
    /// Three raw COCO YOLOv5 NHWC logit maps, packed in stride 8/16/32 order.
    V5Maps,
}

impl Input {
    /// Decode one batch. All coordinates are mapped back through this
    /// input's letterbox. Returns one-based class IDs in model order.
    pub fn decode_export(
        &self,
        values: &[f32],
        format: Export,
        min_score: f32,
        max_iou: f64,
    ) -> Result<Vec<Detection>, ImageError> {
        let rows;
        let (values, classes) = match format {
            Export::Segmentation { classes } => {
                let (boxes, _, _) = self.split_masks(values, classes)?;
                return self.decode(boxes, classes, Layout::Channels, min_score, max_iou);
            }
            Export::Channels { classes } => {
                return self.decode(values, classes, Layout::Channels, min_score, max_iou);
            }
            Export::Rows { classes } => (values, classes),
            Export::VocGrid => {
                rows = self.voc_rows(values)?;
                (rows.as_slice(), 20)
            }
            Export::V5Maps => {
                rows = self.v5_rows(values)?;
                (rows.as_slice(), 80)
            }
        };
        self.decode(
            values,
            classes,
            Layout::RowsWithObjectness,
            min_score,
            max_iou,
        )
    }

    fn voc_rows(&self, values: &[f32]) -> Result<Vec<f32>, ImageError> {
        if values.len() != 1470 {
            return Err(ImageError::InvalidBufferLength);
        }
        let [w, h] = self.size.map(|v| v as f32);
        // YOLOv1's final connected layer is linear, so confidences and class
        // scores slightly overshoot [0, 1]. NaN survives `clamp` and is rejected.
        let score = |v: f32| v.clamp(0., 1.);
        let mut rows = Vec::with_capacity(98 * 25);
        for (i, b) in values[1078..].chunks_exact(4).enumerate() {
            let cell = i / 2;
            rows.extend([
                (b[0] + (cell % 7) as f32) * w / 7.,
                (b[1] + (cell / 7) as f32) * h / 7.,
                b[2].powi(2) * w,
                b[3].powi(2) * h,
                score(values[980 + i]),
            ]);
            rows.extend(values[cell * 20..cell * 20 + 20].iter().map(|&v| score(v)));
        }
        Ok(rows)
    }

    fn v5_rows(&self, mut values: &[f32]) -> Result<Vec<f32>, ImageError> {
        let [w, h] = self.size;
        if w % 32 != 0 || h % 32 != 0 || values.len() != w / 32 * (h / 32) * 21 * 255 {
            return Err(ImageError::InvalidBufferLength);
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(ImageError::InvalidParameter);
        }
        let mut rows = Vec::new();
        rows.try_reserve_exact(values.len())
            .map_err(|_| ImageError::AllocationFailed)?;
        for (stride, anchors) in [
            (8, [[10., 13.], [16., 30.], [33., 23.]]),
            (16, [[30., 61.], [62., 45.], [59., 119.]]),
            (32, [[116., 90.], [156., 198.], [373., 326.]]),
        ] {
            let cols = w / stride;
            let (map, rest) = values.split_at(cols * (h / stride) * 255);
            values = rest;
            for (i, v) in map.chunks_exact(85).enumerate() {
                let sigmoid = |j: usize| 1. / (1. + (-v[j]).exp());
                let [aw, ah] = anchors[i % 3];
                let cell = i / 3;
                rows.extend([
                    (sigmoid(0) * 2. - 0.5 + (cell % cols) as f32) * stride as f32,
                    (sigmoid(1) * 2. - 0.5 + (cell / cols) as f32) * stride as f32,
                    (sigmoid(2) * 2.).powi(2) * aw,
                    (sigmoid(3) * 2.).powi(2) * ah,
                ]);
                rows.extend((4..85).map(sigmoid));
            }
        }
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::{ImageView, PixelFormat::Gray8};
    fn input() -> Input {
        Input::new(
            ImageView::from_bytes(32, 32, Gray8, 32, &[0; 1024]).unwrap(),
            [32, 32],
            114,
        )
        .unwrap()
    }
    #[test]
    fn voc_second_box_uses_shared_class_and_cell_offsets() {
        let mut v = [0.; 1470];
        let cell = 24;
        let index = 2 * cell + 1;
        v[cell * 20 + 3] = 0.75;
        v[980 + index] = 0.8;
        v[1078 + index * 4..1082 + index * 4].fill(0.5);
        let b = input()
            .decode_export(&v, Export::VocGrid, 0.5, 0.4)
            .unwrap();
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].bounds, [12., 12., 20., 20.]);
        assert_eq!(b[0].class, 4);
        assert_eq!(b[0].score, 0.6);
        assert!(
            input()
                .decode_export(&v[1..], Export::VocGrid, 0., 0.)
                .is_err()
        );
    }
    #[test]
    fn voc_clamps_linear_scores_and_rejects_nan() {
        let mut v = [-0.03; 1470];
        let cell = 10;
        let index = 2 * cell;
        v[cell * 20 + 7] = 1.2;
        v[980 + index] = 0.9;
        v[1078 + index * 4..1082 + index * 4].fill(0.5);
        let b = input()
            .decode_export(&v, Export::VocGrid, 0.5, 0.4)
            .unwrap();
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].class, 8);
        assert_eq!(b[0].score, 0.9);
        v[980] = f32::NAN;
        assert!(input().decode_export(&v, Export::VocGrid, 0., 0.).is_err());
    }
    #[test]
    fn decodes_channel_first_boxes_without_objectness() {
        let i = input();
        let out = i
            .decode_export(
                &[16., 8., 12., 6., 0.1, 0.8],
                Export::Channels { classes: 2 },
                0.7,
                0.5,
            )
            .unwrap();
        assert_eq!(out[0].class, 2);
        assert_eq!(out[0].bounds, [10., 5., 22., 11.]);
        assert_eq!(out[0].score, 0.8);
    }
    #[test]
    fn raw_anchor_and_predecoded_row_agree() {
        let mut v = vec![0.; 21 * 255];
        let start = 5 * 255;
        v[start + 4] = 9.;
        v[start + 5] = 9.;
        let i = input();
        let a = i.decode_export(&v, Export::V5Maps, 0.5, 0.45).unwrap();
        let p = 1. / (1. + (-9f32).exp());
        let b = i
            .decode_export(
                &[12., 12., 10., 13., p, p],
                Export::Rows { classes: 1 },
                0.5,
                0.45,
            )
            .unwrap();
        assert_eq!(a, b);
        assert_eq!(a[0].bounds, [7., 5.5, 17., 18.5]);
        v[0] = f32::NAN;
        assert!(i.decode_export(&v, Export::V5Maps, 0., 0.).is_err());
    }
}
