//! SSD postprocessing. Supply softmax probabilities including background at
//! column zero. Each prior contributes its highest scoring foreground class.
use crate::{
    Detection,
    detection::{
        clipped_bounds, normalized_bounds, predictions, push_best, split_predictions, suppress,
    },
};
use plimzi_core::ImageError;

const INVALID: ImageError = ImageError::InvalidParameter;
/// Maximum total priors per image, before score filtering.
pub const MAX_PRIORS: usize = 1 << 20;

/// One feature map. Scales are fractions of the image dimensions.
#[derive(Clone, Debug)]
pub struct AnchorConfig {
    /// Grid width and height.
    pub feature: [usize; 2],
    /// Base scale for the requested ratios.
    pub min_scale: f32,
    /// Next scale for the geometric-mean square prior.
    pub max_scale: f32,
    /// Explicit width/height ratios, e.g. `[1., 2., 0.5]`.
    /// Each unit ratio adds a second square immediately after the first.
    pub ratios: Vec<f32>,
}

fn count(cfg: &AnchorConfig) -> Result<usize, ImageError> {
    if cfg.feature.contains(&0)
        || cfg.ratios.is_empty()
        || cfg.ratios.len() > MAX_PRIORS
        || !cfg.min_scale.is_finite()
        || cfg.min_scale <= 0.
        || !cfg.max_scale.is_finite()
        || cfg.max_scale < cfg.min_scale
        || !cfg.ratios.iter().all(|r| r.is_finite() && *r > 0.)
    {
        return Err(INVALID);
    }
    let sizes = cfg.ratios.len() + cfg.ratios.iter().filter(|&&r| r == 1.).count();
    cfg.feature[0]
        .checked_mul(cfg.feature[1])
        .and_then(|n| n.checked_mul(sizes))
        .filter(|&n| n <= MAX_PRIORS)
        .ok_or(INVALID)
}

/// Pixel-space priors. Each grid center uses every size in order.
#[derive(Clone, Debug)]
pub struct Anchors {
    /// Interleaved width and height pairs for a single grid cell.
    pub sizes: Vec<f32>,
    /// Interleaved x and y pairs in raster order.
    pub centers: Vec<f32>,
    /// Number of priors across the grid.
    pub count: usize,
}

impl Anchors {
    /// Place centers halfway across each grid cell.
    pub fn from_config(image: [usize; 2], cfg: AnchorConfig) -> Result<Self, ImageError> {
        Self::build(image, &cfg, None)
    }

    fn build(image: [usize; 2], cfg: &AnchorConfig, step: Option<f32>) -> Result<Self, ImageError> {
        let count = count(cfg)?;
        if image.contains(&0) {
            return Err(INVALID);
        }
        let [iw, ih] = image.map(|v| v as f32);
        let [fw, fh] = cfg.feature;
        let sx = step.unwrap_or(iw / fw as f32);
        let sy = step.unwrap_or(ih / fh as f32);
        let mut sizes = Vec::new();
        for &ratio in &cfg.ratios {
            let root = ratio.sqrt();
            let w = cfg.min_scale * root;
            let h = cfg.min_scale / root;
            sizes.extend([w.min(1.) * iw, h.min(1.) * ih]);
            if ratio == 1. {
                let extra = (f64::from(cfg.min_scale) * f64::from(cfg.max_scale))
                    .sqrt()
                    .min(1.) as f32;
                sizes.extend([extra * iw, extra * ih]);
            }
        }
        if sizes.iter().any(|&v| v <= 0. || !v.is_finite()) {
            return Err(INVALID);
        }
        let mut centers = Vec::with_capacity(2 * fw * fh);
        for y in 0..fh {
            for x in 0..fw {
                centers.extend([(x as f32 + 0.5) * sx, (y as f32 + 0.5) * sy]);
            }
        }
        Ok(Self {
            sizes,
            centers,
            count,
        })
    }
}

/// Priors ordered by level, row, column, then size. Widths and heights
/// are capped at the corresponding image dimension.
#[derive(Clone, Debug)]
pub struct AnchorSet {
    image: [usize; 2],
    levels: Vec<Anchors>,
    total: usize,
}

impl AnchorSet {
    /// Use evenly spaced feature grids. Reject more than [MAX_PRIORS] priors.
    pub fn from_configs(image: [usize; 2], levels: &[AnchorConfig]) -> Result<Self, ImageError> {
        Self::build(image, levels, None)
    }

    /// TorchVision SSD300 VGG16 default boxes in 300 × 300 network pixels.
    /// The six fixed pixel strides differ from evenly dividing the grid.
    pub fn ssd300() -> Result<Self, ImageError> {
        let scales = [0.07, 0.15, 0.33, 0.51, 0.69, 0.87, 1.05];
        let configs: Vec<_> = [38, 19, 10, 5, 3, 1]
            .into_iter()
            .enumerate()
            .map(|(i, n)| AnchorConfig {
                feature: [n, n],
                min_scale: scales[i],
                max_scale: scales[i + 1],
                ratios: if (1..=3).contains(&i) {
                    vec![1., 2., 0.5, 3., 1. / 3.]
                } else {
                    vec![1., 2., 0.5]
                },
            })
            .collect();
        Self::build([300; 2], &configs, Some(&[8., 16., 32., 64., 100., 300.]))
    }

    fn build(
        image: [usize; 2],
        levels: &[AnchorConfig],
        steps: Option<&[f32]>,
    ) -> Result<Self, ImageError> {
        if levels.is_empty() || image.contains(&0) {
            return Err(INVALID);
        }
        let mut total = 0;
        for cfg in levels {
            total += count(cfg)?;
            if total > MAX_PRIORS {
                return Err(INVALID);
            }
        }
        let levels = levels
            .iter()
            .enumerate()
            .map(|(i, cfg)| Anchors::build(image, cfg, steps.map(|s| s[i])))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            image,
            levels,
            total,
        })
    }

    /// Number of box and score rows required by [decode].
    pub fn total(&self) -> usize {
        self.total
    }

    fn priors(&self) -> impl Iterator<Item = [f32; 4]> + '_ {
        self.levels.iter().flat_map(|level| {
            level.centers.chunks_exact(2).flat_map(move |c| {
                level
                    .sizes
                    .chunks_exact(2)
                    .map(move |s| [c[0], c[1], s[0], s[1]])
            })
        })
    }
}

/// Decode `[dx, dy, dw, dh]` per prior with positive center and log-size
/// variances (usually `[0.1, 0.2]`). Supply one row of `classes` probabilities
/// per prior, including background. Results use clipped network-image pixels.
/// Class-wise NMS accepts at most 4096 nonempty candidates above or at the cutoff.
pub fn decode(
    boxes: &[f32],
    scores: &[f32],
    anchors: &AnchorSet,
    classes: usize,
    variances: [f32; 2],
    min_score: f32,
    max_iou: f64,
) -> Result<Vec<Detection>, ImageError> {
    if classes < 2
        || boxes.len() != anchors.total() * 4
        || !variances.iter().all(|v| v.is_finite() && *v > 0.)
    {
        return Err(INVALID);
    }
    let mut out = Vec::new();
    for ((row, probs), [cx, cy, w, h]) in
        predictions(boxes, scores, anchors.image, classes, min_score)?.zip(anchors.priors())
    {
        let coords = [
            cx + row[0] * variances[0] * w,
            cy + row[1] * variances[0] * h,
            w * (row[2] * variances[1]).exp(),
            h * (row[3] * variances[1]).exp(),
        ];
        if !row.iter().all(|v| v.is_finite()) {
            return Err(INVALID);
        }
        if let Some(bounds) = clipped_bounds(coords, anchors.image)? {
            push_best(&mut out, bounds, &probs[1..], min_score)?;
        }
    }
    suppress(out, max_iou)
}

/// Decode one exact concatenation of all deltas followed by all probabilities.
pub fn from_combined(
    data: &[f32],
    anchors: &AnchorSet,
    classes: usize,
    variances: [f32; 2],
    min_score: f32,
    max_iou: f64,
) -> Result<Vec<Detection>, ImageError> {
    let (boxes, scores) = split_predictions(data, anchors.total(), classes)?;
    decode(
        boxes, scores, anchors, classes, variances, min_score, max_iou,
    )
}

/// Decode normalized `[cx, cy, width, height]` rows directly, without anchors.
/// Scores include background at index zero. Return original image pixels.
pub fn decode_normalized(
    boxes: &[f32],
    scores: &[f32],
    image: [usize; 2],
    classes: usize,
    min_score: f32,
    max_iou: f64,
) -> Result<Vec<Detection>, ImageError> {
    if classes < 2 {
        return Err(INVALID);
    }
    let mut out = Vec::new();
    for (row, probs) in predictions(boxes, scores, image, classes, min_score)? {
        if let Some(bounds) = normalized_bounds(row, image)? {
            push_best(&mut out, bounds, &probs[1..], min_score)?;
        }
    }
    suppress(out, max_iou)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> AnchorConfig {
        AnchorConfig {
            feature: [1, 1],
            min_scale: 0.1,
            max_scale: 0.4,
            ratios: vec![1., 4., 0.25],
        }
    }

    fn close(actual: [f32; 4], expected: [f32; 4]) {
        for (a, e) in actual.into_iter().zip(expected) {
            assert!((a - e).abs() < 1e-4, "{a} differs from {e}");
        }
    }

    #[test]
    fn builds_anchors_for_single_level() {
        let cfg = AnchorConfig {
            feature: [38; 2],
            ..config()
        };
        let anchors = Anchors::from_config([300; 2], cfg).unwrap();
        assert_eq!(anchors.count, 38 * 38 * 4);
        assert_eq!(anchors.centers.len(), 38 * 38 * 2);
        assert!((anchors.centers[0] - 150. / 38.).abs() < 1e-5);
        let set = AnchorSet::ssd300().unwrap();
        assert_eq!(set.total(), 8732);
        assert_eq!(set.priors().count(), 8732);
        close(set.priors().next().unwrap(), [4., 4., 21., 21.]);
    }

    #[test]
    fn zero_deltas_preserve_size_order_and_ignore_background() {
        let set = AnchorSet::from_configs([300, 200], &[config()]).unwrap();
        let scores = [0., 0.8, 0.2, 0.99, 0., 0.01, 0., 0.1, 0.9, 0., 0.7, 0.3];
        let det = decode(&[0.; 16], &scores, &set, 3, [0.1, 0.2], 0.5, 1.).unwrap();
        assert_eq!(
            det.iter().map(|b| (b.class, b.score)).collect::<Vec<_>>(),
            [(2, 0.9), (1, 0.8), (1, 0.7)]
        );
        close(det[0].bounds, [120., 95., 180., 105.]);
        close(det[1].bounds, [135., 90., 165., 110.]);
        close(det[2].bounds, [142.5, 80., 157.5, 120.]);
        close(set.priors().nth(1).unwrap(), [150., 100., 60., 40.]);
    }

    #[test]
    fn applies_variances_and_clips_to_image() {
        let set = AnchorSet::from_configs([100; 2], &[config()]).unwrap();
        let mut data = [0.; 24];
        data[..4].copy_from_slice(&[48., -48., 2f32.ln() / 0.2, 0.]);
        data[17] = 1.;
        let det = from_combined(&data, &set, 2, [0.1, 0.2], 0.5, 0.5).unwrap();
        close(det[0].bounds, [88., 0., 100., 7.]);
        for len in [23, 25] {
            assert!(from_combined(&vec![0.; len], &set, 2, [0.1, 0.2], 0., 0.).is_err());
        }
        assert!(from_combined(&[], &set, usize::MAX, [0.1, 0.2], 0., 0.).is_err());
    }

    #[test]
    fn rejects_invalid_configs() {
        for ratios in [
            vec![],
            vec![0.],
            vec![-1.],
            vec![f32::NAN],
            vec![f32::INFINITY],
        ] {
            assert!(Anchors::from_config([300; 2], AnchorConfig { ratios, ..config() }).is_err());
        }
        for feature in [[0, 1], [usize::MAX, 2], [MAX_PRIORS, 1]] {
            assert!(
                Anchors::from_config(
                    [300; 2],
                    AnchorConfig {
                        feature,
                        ..config()
                    }
                )
                .is_err()
            );
        }
        for min_scale in [0., 1., f32::NAN, f32::INFINITY] {
            assert!(
                Anchors::from_config(
                    [300; 2],
                    AnchorConfig {
                        min_scale,
                        ..config()
                    }
                )
                .is_err()
            );
        }
        assert!(AnchorSet::from_configs([300; 2], &[]).is_err());
        assert!(AnchorSet::from_configs([0; 2], &[config()]).is_err());
    }

    #[test]
    fn decodes_normalized_boxes_and_scores() {
        let det = decode_normalized(
            &[0.5, 0.5, 0.4, 0.4],
            &[0.1, 0.7, 0.2],
            [100; 2],
            3,
            0.5,
            0.5,
        )
        .unwrap();
        assert_eq!(det.len(), 1);
        assert_eq!((det[0].class, det[0].score), (1, 0.7));
        close(det[0].bounds, [30., 30., 70., 70.]);
    }

    #[test]
    fn rejects_mismatched_and_invalid_inputs() {
        let set = AnchorSet::from_configs([100; 2], &[config()]).unwrap();
        for bad in [f32::NAN, f32::INFINITY, -1., 1.1] {
            assert!(decode_normalized(&[0.5; 4], &[bad, 0.8], [100; 2], 2, 0., 0.).is_err());
            assert!(decode_normalized(&[bad; 4], &[0., 1.], [100; 2], 2, 0., 0.).is_err());
            assert!(decode(&[0.; 16], &[bad; 8], &set, 2, [0.1, 0.2], 0., 0.).is_err());
        }
        for v in [0., -1., f32::NAN, f32::INFINITY] {
            assert!(decode(&[0.; 16], &[0.; 8], &set, 2, [v, 0.2], 0., 0.).is_err());
        }
        assert!(decode(&[f32::MAX; 16], &[0.; 8], &set, 2, [0.1, 0.2], 0., 0.).is_err());
        assert!(decode_normalized(&[0.; 4], &[1.], [100; 2], 2, 0., 0.).is_err());
    }
}
