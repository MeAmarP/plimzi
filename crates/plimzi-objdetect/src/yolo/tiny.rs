//! Fixed Darknet YOLOv3-tiny COCO graph. All planes use CHW layout.
use super::{Input, Layout};
use crate::Detection;
use plimzi_core::{ImageError, ImageView};

const SIDE: usize = 416;
const FIELDS: usize = 85;
const HEAD: usize = 3 * FIELDS;
// Input channels, output channels, kernel side in Darknet serialization order.
const GRAPH: [(usize, usize, usize); 13] = [
    (3, 16, 3),
    (16, 32, 3),
    (32, 64, 3),
    (64, 128, 3),
    (128, 256, 3),
    (256, 512, 3),
    (512, 1024, 3),
    (1024, 256, 1),
    (256, 512, 3),
    (512, HEAD, 1),
    (256, 128, 1),
    (384, 256, 3),
    (256, HEAD, 1),
];

struct Conv {
    weights: Vec<f32>,
    bias: Vec<f32>,
    kernel: usize,
}

impl Conv {
    fn load(values: &mut &[f32], (ic, oc, k): (usize, usize, usize)) -> Result<Self, ImageError> {
        let mut take = |n| {
            let (head, rest) = values
                .split_at_checked(n)
                .ok_or(ImageError::InvalidBufferLength)?;
            *values = rest;
            Ok::<_, ImageError>(head)
        };
        let mut bias = take(oc)?.to_vec();
        let norm = if oc == HEAD {
            None
        } else {
            Some((take(oc)?, take(oc)?, take(oc)?))
        };
        let taps = ic * k * k;
        let mut weights = take(taps * oc)?.to_vec();
        if let Some((gamma, mean, var)) = norm {
            for c in 0..oc {
                if var[c] < 0. {
                    return Err(ImageError::InvalidParameter);
                }
                let scale = gamma[c] / (var[c] + 1e-6).sqrt();
                bias[c] -= mean[c] * scale;
                for w in &mut weights[c * taps..(c + 1) * taps] {
                    *w *= scale;
                }
            }
        }
        if !bias.iter().chain(&weights).all(|x| x.is_finite()) {
            return Err(ImageError::InvalidParameter);
        }
        Ok(Self {
            weights,
            bias,
            kernel: k,
        })
    }

    fn run(&self, input: &[f32], side: usize) -> Vec<f32> {
        let area = side * side;
        let k = self.kernel;
        let taps = k * k * (input.len() / area);
        // Pack each shifted input plane once. Inner products then stream
        // through contiguous slices, including zeroes at the boundary.
        let mut shifted = Vec::new();
        let planes = if k == 1 {
            input
        } else {
            shifted.resize(taps * area, 0.);
            for (src, block) in input
                .chunks_exact(area)
                .zip(shifted.chunks_exact_mut(9 * area))
            {
                for (t, dst) in block.chunks_exact_mut(area).enumerate() {
                    let (dx, dy) = (t % 3, t / 3);
                    let (x, y) = (1usize.saturating_sub(dx), 1usize.saturating_sub(dy));
                    let width = side - dx.abs_diff(1);
                    for row in y..side - dy.saturating_sub(1) {
                        let a = row * side + x;
                        let b = (row + dy - 1) * side + (x + dx - 1);
                        dst[a..a + width].copy_from_slice(&src[b..b + width]);
                    }
                }
            }
            &shifted
        };
        let mut out = vec![0.; self.bias.len() * area];
        for ((dst, filter), &bias) in out
            .chunks_exact_mut(area)
            .zip(self.weights.chunks_exact(taps))
            .zip(&self.bias)
        {
            dst.fill(bias);
            for (src, &w) in planes.chunks_exact(area).zip(filter) {
                if w == 0. {
                    continue;
                }
                for (v, &x) in dst.iter_mut().zip(src) {
                    *v += x * w;
                }
            }
            if self.bias.len() != HEAD {
                for v in dst {
                    if *v < 0. {
                        *v *= 0.1;
                    }
                }
            }
        }
        out
    }
}

// Darknet's final pool keeps the resolution and pads right and bottom.
fn pool(data: &[f32], side: usize, stride: usize) -> Vec<f32> {
    let n = side / stride;
    let mut out = Vec::with_capacity(data.len() / stride / stride);
    for plane in data.chunks_exact(side * side) {
        for y in 0..n {
            let a = y * stride * side;
            let b = (y * stride + 1).min(side - 1) * side;
            for x in 0..n {
                let l = x * stride;
                let r = (l + 1).min(side - 1);
                out.push(
                    plane[a + l]
                        .max(plane[a + r])
                        .max(plane[b + l])
                        .max(plane[b + r]),
                );
            }
        }
    }
    out
}

fn upsample(data: &[f32], side: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for row in data.chunks_exact(side) {
        for _ in 0..2 {
            for &v in row {
                out.extend([v, v]);
            }
        }
    }
    out
}

fn head(
    data: &[f32],
    side: usize,
    anchors: [[f32; 2]; 3],
    rows: &mut Vec<f32>,
) -> Result<(), ImageError> {
    if !data.iter().all(|v| v.is_finite()) {
        return Err(ImageError::InvalidParameter);
    }
    let sigmoid = |x: f32| 1. / (1. + (-x).exp());
    let stride = (SIDE / side) as f32;
    let area = side * side;
    for i in 0..area {
        for (a, [w, h]) in anchors.iter().copied().enumerate() {
            let at = |j: usize| data[(a * FIELDS + j) * area + i];
            rows.extend([
                (sigmoid(at(0)) + (i % side) as f32) * stride,
                (sigmoid(at(1)) + (i / side) as f32) * stride,
                at(2).exp() * w,
                at(3).exp() * h,
            ]);
            rows.extend((4..FIELDS).map(|j| sigmoid(at(j))));
        }
    }
    Ok(())
}

/// Fixed 416×416 YOLOv3-tiny detector with the standard 80 COCO classes.
/// Load once and reuse across frames. No external runtime or model download.
pub struct TinyV3 {
    layers: Vec<Conv>,
}

impl TinyV3 {
    /// Display name for a one-based COCO class ID.
    pub fn class_name(id: usize) -> Option<&'static str> {
        const NAMES: [&str; 80] = [
            "person",
            "bicycle",
            "car",
            "motorbike",
            "aeroplane",
            "bus",
            "train",
            "truck",
            "boat",
            "traffic light",
            "fire hydrant",
            "stop sign",
            "parking meter",
            "bench",
            "bird",
            "cat",
            "dog",
            "horse",
            "sheep",
            "cow",
            "elephant",
            "bear",
            "zebra",
            "giraffe",
            "backpack",
            "umbrella",
            "handbag",
            "tie",
            "suitcase",
            "frisbee",
            "skis",
            "snowboard",
            "sports ball",
            "kite",
            "baseball bat",
            "baseball glove",
            "skateboard",
            "surfboard",
            "tennis racket",
            "bottle",
            "wine glass",
            "cup",
            "fork",
            "knife",
            "spoon",
            "bowl",
            "banana",
            "apple",
            "sandwich",
            "orange",
            "broccoli",
            "carrot",
            "hot dog",
            "pizza",
            "donut",
            "cake",
            "chair",
            "sofa",
            "pottedplant",
            "bed",
            "diningtable",
            "toilet",
            "tvmonitor",
            "laptop",
            "mouse",
            "remote",
            "keyboard",
            "cell phone",
            "microwave",
            "oven",
            "toaster",
            "sink",
            "refrigerator",
            "book",
            "clock",
            "vase",
            "scissors",
            "teddy bear",
            "hair drier",
            "toothbrush",
        ];
        NAMES.get(id.checked_sub(1)?).copied()
    }

    /// Length of the supported little-endian Darknet weights file.
    pub const WEIGHT_BYTES: usize = 35_434_956;

    /// Accept a Darknet 0.2.0 header and the exact standard tiny graph.
    /// Architecture and class semantics are implicit in the weights format.
    pub fn from_darknet(bytes: &[u8]) -> Result<Self, ImageError> {
        if bytes.len() != Self::WEIGHT_BYTES {
            return Err(ImageError::InvalidBufferLength);
        }
        if bytes[..12] != [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0] {
            return Err(ImageError::InvalidParameter);
        }
        let data: Vec<_> = bytes[20..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let mut values = &data[..];
        let mut layers = Vec::with_capacity(GRAPH.len());
        for spec in GRAPH {
            layers.push(Conv::load(&mut values, spec)?);
        }
        if !values.is_empty() {
            return Err(ImageError::InvalidBufferLength);
        }
        Ok(Self { layers })
    }

    /// Run both scales on CPU. Scores are objectness times the best class
    /// probability. Return clipped source-space boxes with one-based IDs.
    pub fn detect(
        &self,
        image: ImageView<'_>,
        min_score: f32,
        max_iou: f64,
    ) -> Result<Vec<Detection>, ImageError> {
        if !(0.0..=1.0).contains(&min_score) || !(0.0..=1.0).contains(&max_iou) {
            return Err(ImageError::InvalidParameter);
        }
        let input = Input::new(image, [SIDE, SIDE], 128)?;
        let l = &self.layers;
        let mut side = SIDE;
        let mut x = input.samples().to_vec();
        for layer in &l[..4] {
            x = pool(&layer.run(&x, side), side, 2);
            side /= 2;
        }
        let fine = l[4].run(&x, 26);
        let deep = pool(&l[5].run(&pool(&fine, 26, 2), 13), 13, 1);
        let route = l[7].run(&l[6].run(&deep, 13), 13);
        let mut rows = Vec::with_capacity((13 * 13 + 26 * 26) * HEAD);
        head(
            &l[9].run(&l[8].run(&route, 13), 13),
            13,
            [[81., 82.], [135., 169.], [344., 319.]],
            &mut rows,
        )?;
        let mut joined = upsample(&l[10].run(&route, 13), 13);
        joined.extend(fine);
        head(
            &l[12].run(&l[11].run(&joined, 26), 26),
            26,
            [[10., 14.], [23., 27.], [37., 58.]],
            &mut rows,
        )?;
        input.decode(&rows, 80, Layout::RowsWithObjectness, min_score, max_iou)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn verifies_serialization_and_rejects_invalid_layers() {
        let count: usize = GRAPH
            .iter()
            .map(|&(i, o, k)| o * (i * k * k + if o == HEAD { 1 } else { 4 }))
            .sum();
        assert_eq!(20 + 4 * count, TinyV3::WEIGHT_BYTES);
        assert!(TinyV3::from_darknet(&[0; 20]).is_err());
        assert!(Conv::load(&mut &[0., 1., 0., -1., 2.][..], (1, 1, 1)).is_err());
        let c = Conv::load(&mut &[1., 2., 3., 4., 2.][..], (1, 1, 1)).unwrap();
        let v = c.run(&[0., 1., 2., 3.], 2);
        assert!((v[0] + 0.2).abs() < 1e-5 && (v[3] - 4.).abs() < 1e-5);
    }
    #[test]
    fn respects_darknet_borders_and_head_order() {
        let c = Conv {
            weights: vec![1.; 9],
            bias: vec![0.],
            kernel: 3,
        };
        assert_eq!(c.run(&[1.; 9], 3), [4., 6., 4., 6., 9., 6., 4., 6., 4.]);
        assert_eq!(pool(&[1., -2., -3., -4.], 2, 1), [1., -2., -3., -4.]);
        assert_eq!(
            upsample(&[1., 2., 3., 4.], 2)[..8],
            [1., 1., 2., 2., 1., 1., 2., 2.]
        );
        let mut rows = Vec::new();
        head(&[0.; HEAD * 4], 2, [[2., 4.]; 3], &mut rows).unwrap();
        assert_eq!(&rows[HEAD..HEAD + 6], &[312., 104., 2., 4., 0.5, 0.5]);
    }

    #[test]
    fn synthetic_weights_run_both_scales_on_cpu() {
        use plimzi_core::PixelFormat;
        let mut bytes = vec![0u8; TinyV3::WEIGHT_BYTES];
        assert!(TinyV3::from_darknet(&bytes).is_err());
        bytes[4] = 2;
        // Only the first anchor at each scale is confident. Each grid cell
        // gets a distinct center, and an IoU threshold of one retains all.
        let mut offset = 20;
        for (ic, oc, k) in GRAPH {
            if oc == HEAD {
                for field in [4, 7] {
                    let start = offset + field * 4;
                    bytes[start..start + 4].copy_from_slice(&8f32.to_le_bytes());
                }
            }
            offset += 4 * oc * (ic * k * k + if oc == HEAD { 1 } else { 4 });
        }
        let net = TinyV3::from_darknet(&bytes).unwrap();
        drop(bytes);
        let view = ImageView::from_bytes(1, 1, PixelFormat::Gray8, 1, &[42]).unwrap();
        let boxes = net.detect(view, 0.9, 1.).unwrap();
        assert_eq!(boxes.len(), 13 * 13 + 26 * 26);
        assert!(
            boxes
                .iter()
                .all(|b| TinyV3::class_name(b.class) == Some("car"))
        );
        assert_eq!(TinyV3::class_name(0), None);
        assert_eq!(TinyV3::class_name(81), None);
    }
}
