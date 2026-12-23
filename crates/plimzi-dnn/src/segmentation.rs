//! Dense semantic labels for CPU networks with channel-first output.
use crate::{ModelError, Network};
use plimzi_core::{Image, PixelFormat};

#[derive(Debug)]
pub struct Segmentation {
    /// Gray8 class IDs in the model's output grid. Zero is background.
    pub labels: Image,
    /// Winning score at each pixel in row-major order, before thresholding.
    pub scores: Vec<f32>,
}

impl Network {
    /// Run a network on contiguous samples in its declared input layout.
    /// At each output pixel select the largest of 2–256 NCHW channel scores.
    /// Ties favor the lowest ID. Scores below `min_score` map to background.
    /// The threshold uses raw output units. Use channel Softmax in the model
    /// for probabilities. No resize or normalization is performed here.
    pub fn segment(&self, input: &[f32], min_score: f32) -> Result<Segmentation, ModelError> {
        let &[1, classes, h, w] = self.output_shape() else {
            return Err(ModelError::InvalidInput);
        };
        if !(2..=256).contains(&classes) || !min_score.is_finite() {
            return Err(ModelError::InvalidInput);
        }
        let output = self.run(input)?;
        let mut labels =
            Image::zeros(w, h, PixelFormat::Gray8).map_err(|_| ModelError::LimitExceeded)?;
        let mut scores = output[..h * w].to_vec();
        for (class, plane) in output.chunks_exact(h * w).enumerate().skip(1) {
            for ((best, label), &score) in scores.iter_mut().zip(labels.as_bytes_mut()).zip(plane) {
                if score > *best {
                    *best = score;
                    *label = class as u8;
                }
            }
        }
        for (label, &score) in labels.as_bytes_mut().iter_mut().zip(&scores) {
            if score < min_score {
                *label = 0;
            }
        }
        Ok(Segmentation { labels, scores })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Layer;

    #[test]
    fn labels_all_classes_and_rejects_invalid_outputs() {
        let mut network = Network {
            input: vec![1, 3, 1, 4],
            output: vec![1, 3, 1, 4],
            width: 12,
            layers: vec![(vec![0], Layer::Relu)],
            uses: vec![1, 0],
        };
        let input = [0., 0., 0., 3., 1., 2., 0., 3., 0., 2., 4., 3.];
        let result = network.segment(&input, 2.).unwrap();
        assert_eq!(result.labels.as_bytes(), [0, 1, 2, 0]);
        assert_eq!(result.scores, [1., 2., 4., 3.]);
        assert!(network.segment(&input, f32::NAN).is_err());
        for shape in [vec![1, 12], vec![1, 1, 3, 4], vec![1, 257, 1, 1]] {
            network.output = shape;
            assert!(network.segment(&input, 0.).is_err());
        }
    }

    #[test]
    fn motion_matches_onnx_cpu_reference() {
        let net = Network::from_onnx(include_bytes!("../tests/data/motion.onnx")).unwrap();
        let input: Vec<_> = (0..2 * 96 * 160).map(|i| (i % 17) as f32 / 16.).collect();
        let result = net.segment(&input, 0.5).unwrap();
        let labels = result.labels.as_bytes();
        assert_eq!(labels.iter().filter(|&&id| id == 1).count(), 7318);
        for (i, expected) in [
            (0, 0.9933072),
            (1, 0.9840936),
            (158, 0.880797),
            (159, 0.6791787),
            (160, 0.46879065),
            (1890, 0.11920292),
            (15359, 0.20181322),
        ] {
            let best = result.scores[i];
            let foreground = if labels[i] == 1 { best } else { 1. - best };
            assert!((foreground - expected).abs() < 1e-6);
        }
    }
}
