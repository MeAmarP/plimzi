//! Compose YOLOv8 instance masks and semantic labels in source coordinates.
use super::{Input, Layout};
use crate::Detection;
use plimzi_core::{Image, ImageError, PixelFormat};

pub struct Instance {
    pub detection: Detection,
    /// Gray8 mask with foreground 255, in the original image grid.
    pub mask: Image,
}

pub struct Instances {
    size: [usize; 2],
    objects: Vec<Instance>,
}

impl Instances {
    /// Instances sorted by descending detection confidence.
    pub fn objects(&self) -> &[Instance] {
        &self.objects
    }

    /// Merge into a one-based semantic map. The highest scoring instance
    /// wins overlaps. Background is zero, including for an empty result.
    pub fn semantic(&self) -> Result<Image, ImageError> {
        let mut output = Image::zeros(self.size[0], self.size[1], PixelFormat::Gray8)?;
        for object in &self.objects {
            for (p, &m) in output.as_bytes_mut().iter_mut().zip(object.mask.as_bytes()) {
                if *p == 0 && m != 0 {
                    *p = object.detection.class as u8;
                }
            }
        }
        Ok(output)
    }
}

type Parts<'a> = (&'a [f32], &'a [f32], &'a [f32]);

impl Input {
    pub(super) fn split_masks<'a>(
        &self,
        data: &'a [f32],
        classes: usize,
    ) -> Result<Parts<'a>, ImageError> {
        let [w, h] = self.size;
        if !(1..=255).contains(&classes) || w % 4 != 0 || h % 4 != 0 {
            return Err(ImageError::InvalidParameter);
        }
        let count = data
            .len()
            .checked_sub(32 * (w / 4) * (h / 4))
            .ok_or(ImageError::InvalidBufferLength)?;
        if count % (36 + classes) != 0 {
            return Err(ImageError::InvalidBufferLength);
        }
        if !data.iter().all(|v| v.is_finite()) {
            return Err(ImageError::InvalidParameter);
        }
        let (head, prototypes) = data.split_at(count);
        let (boxes, coefficients) = head.split_at(count / (36 + classes) * (4 + classes));
        Ok((boxes, coefficients, prototypes))
    }

    /// Decode concatenated float32 tensors [1, 4+C+32, N] and [1, 32, H/4, W/4].
    /// Retain coefficients through class-wise NMS. Interpolate mask logits
    /// at source pixel centers inside each box and threshold strictly above
    /// zero (probability 0.5). Reject excess raster bytes before allocation.
    pub fn instances(
        &self,
        data: &[f32],
        classes: usize,
        min_score: f32,
        max_iou: f64,
        max_bytes: usize,
    ) -> Result<Instances, ImageError> {
        let (boxes, coeff, proto) = self.split_masks(data, classes)?;
        let selected = self.indexed(boxes, classes, Layout::Channels, min_score, max_iou)?;
        let [w, h] = self.source;
        if selected.len() > max_bytes / (w * h) {
            return Err(ImageError::AllocationFailed);
        }
        let [pw, ph] = self.size.map(|v| v / 4);
        let n = coeff.len() / 32;
        let axis = |p: usize, k: usize| {
            let pos = ((p as f64 + 0.5) * self.resized[k] as f64 / self.source[k] as f64
                + self.offset[k] as f64)
                / 4.
                - 0.5;
            let max = self.size[k] / 4 - 1;
            let t = pos.clamp(0., max as f64);
            (t as usize, (t as usize + 1).min(max), t.fract() as f32)
        };
        let mut objects = Vec::with_capacity(selected.len());
        let mut logits = vec![0f32; pw * ph];
        for (index, detection) in selected {
            logits.fill(0.);
            for (c, plane) in proto.chunks_exact(pw * ph).enumerate() {
                let weight = coeff[c * n + index];
                for (dst, &v) in logits.iter_mut().zip(plane) {
                    *dst += weight * v;
                }
            }
            if !logits.iter().all(|v| v.is_finite()) {
                return Err(ImageError::InvalidParameter);
            }
            let mut mask = Image::zeros(w, h, PixelFormat::Gray8)?;
            let [l, t, r, b] = detection.bounds.map(|v| (v - 0.5).ceil() as usize);
            for y in t..b.min(h) {
                let (y0, y1, fy) = axis(y, 1);
                for x in l..r.min(w) {
                    let (x0, x1, fx) = axis(x, 0);
                    let row = |j: usize| logits[j * pw + x0] * (1. - fx) + logits[j * pw + x1] * fx;
                    if row(y0) * (1. - fy) + row(y1) * fy > 0. {
                        mask.as_bytes_mut()[y * w + x] = 255;
                    }
                }
            }
            objects.push(Instance { detection, mask });
        }
        Ok(Instances {
            size: self.source,
            objects,
        })
    }
}

#[test]
fn keeps_coefficients_aligned_after_suppression_and_respects_budget() {
    use plimzi_core::ImageView;
    let view = ImageView::from_bytes(4, 2, PixelFormat::Gray8, 4, &[0; 8]).unwrap();
    let input = Input::new(view, [8, 8], 114).unwrap();
    let mut data = vec![0.; 38 * 3 + 32 * 4];
    data[..18].copy_from_slice(&[
        4., 4., 4., 4., 4., 4., 8., 8., 8., 4., 4., 4., 0.6, 0.9, 0., 0., 0., 0.8,
    ]);
    data[18..21].copy_from_slice(&[-1., 1., -1.]);
    data[114..118].copy_from_slice(&[1., -1., 1., -1.]);
    let result = input.instances(&data, 2, 0.5, 0.5, 16).unwrap();
    assert_eq!(result.objects().len(), 2);
    assert_eq!(
        result.semantic().unwrap().as_bytes(),
        [1, 1, 2, 2, 1, 1, 2, 2]
    );
    assert!(input.instances(&data, 2, 0.5, 0.5, 15).is_err());
    assert!(input.instances(&data[1..], 2, 0.5, 0.5, 16).is_err());
    assert_eq!(
        input
            .instances(&data, 2, 1., 0.5, 0)
            .unwrap()
            .semantic()
            .unwrap()
            .as_bytes(),
        [0; 8]
    );
}
