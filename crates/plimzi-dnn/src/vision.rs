//! Vision adapters for static row or single-channel NCHW models. Inputs are Gray8 windows,
//! flattened by row and normalized by 255. No pretrained models are bundled.
use super::{ModelError, Network};
use ModelError::{InvalidInput, LimitExceeded};
use plimzi_core::{Image, ImageView, PixelFormat};

/// Spatial extent of the model's flattened input.
#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub width: usize,
    pub height: usize,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detection {
    pub x: usize,
    pub y: usize,
    pub class: usize,
    pub score: f32,
}
impl Window {
    fn check(self, network: &Network, input: ImageView<'_>) -> Result<(), ModelError> {
        if input.format() != PixelFormat::Gray8
            || !network.accepts_gray(self.width, self.height)
            || self.width > input.width()
            || self.height > input.height()
        {
            return Err(InvalidInput);
        }
        Ok(())
    }
    fn overlap(self, a: Detection, b: Detection) -> f64 {
        let area = self.width.saturating_sub(a.x.abs_diff(b.x))
            * self.height.saturating_sub(a.y.abs_diff(b.y));
        area as f64 / (2 * self.width * self.height - area) as f64
    }
}

fn argmax(values: &[f32]) -> (usize, f32) {
    values
        .iter()
        .copied()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, item| {
            if item.1 > best.1 { item } else { best }
        })
}

impl Network {
    pub(super) fn accepts_gray(&self, w: usize, h: usize) -> bool {
        w.checked_mul(h) == Some(self.width)
            && (self.input.len() == 2 || self.input == [1, 1, h, w])
    }
    fn predict_patch(
        &self,
        image: ImageView<'_>,
        window: Window,
        x: usize,
        y: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let mut values = Vec::with_capacity(self.width);
        for j in y..y + window.height {
            values.extend(
                image.row(j).unwrap()[x..x + window.width]
                    .iter()
                    .map(|&v| f32::from(v) / 255.),
            );
        }
        self.run(&values)
    }

    /// Extract a unit-length descriptor from a Gray8 patch, for example
    /// an image crop around a detected keypoint. Input samples are divided
    /// by 255. The caller supplies a compatible ONNX feature network.
    /// Spatial outputs flatten in NCHW order. Zero embeddings are rejected.
    pub fn descriptor(&self, patch: ImageView<'_>) -> Result<Vec<f64>, ModelError> {
        let window = Window {
            width: patch.width(),
            height: patch.height(),
        };
        window.check(self, patch)?;
        let features = self.predict_patch(patch, window, 0, 0)?;
        let norm = features
            .iter()
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>()
            .sqrt();
        if norm == 0. {
            return Err(InvalidInput);
        }
        Ok(features.into_iter().map(|v| f64::from(v) / norm).collect())
    }

    /// Evaluates complete windows at a positive stride. Class zero is
    /// background. Keeps the best class at each origin, then performs greedy
    /// per-class suppression for intersection-over-union above max_iou.
    /// Caps candidate storage at 4096 before quadratic suppression.
    pub fn detect(
        &self,
        input: ImageView<'_>,
        window: Window,
        stride: usize,
        min_score: f32,
        max_iou: f64,
    ) -> Result<Vec<Detection>, ModelError> {
        window.check(self, input)?;
        if stride == 0 || !min_score.is_finite() || !(0.0..=1.0).contains(&max_iou) {
            return Err(InvalidInput);
        }
        let mut candidates = Vec::new();
        for y in (0..=input.height() - window.height).step_by(stride) {
            for x in (0..=input.width() - window.width).step_by(stride) {
                let values = self.predict_patch(input, window, x, y)?;
                if values.len() < 2 {
                    return Err(InvalidInput);
                }
                let (class, score) = argmax(&values);
                if class != 0 && score >= min_score {
                    if candidates.len() >= 4096 {
                        return Err(LimitExceeded);
                    }
                    candidates.push(Detection { x, y, class, score });
                }
            }
        }
        candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut kept = Vec::new();
        for candidate in candidates {
            if !kept.iter().any(|&other: &Detection| {
                candidate.class == other.class && window.overlap(candidate, other) > max_iou
            }) {
                kept.push(candidate);
            }
        }
        Ok(kept)
    }

    /// Decodes one cropped text line using a window classifier and greedy
    /// CTC collapse. Index zero is blank, subsequent classes map to alphabet.
    /// The window height equals the line height. Incomplete trailing windows are skipped.
    pub fn read_line(
        &self,
        input: ImageView<'_>,
        stride: usize,
        alphabet: &[char],
    ) -> Result<String, ModelError> {
        let window = Window {
            width: self.width / input.height(),
            height: input.height(),
        };
        window.check(self, input)?;
        if stride == 0 || alphabet.is_empty() {
            return Err(InvalidInput);
        }
        let mut text = String::new();
        let mut previous = 0;
        for x in (0..=input.width() - window.width).step_by(stride) {
            let scores = self.predict_patch(input, window, x, 0)?;
            if scores.len() != alphabet.len() + 1 {
                return Err(InvalidInput);
            }
            let (class, _) = argmax(&scores);
            if class != 0 && class != previous {
                text.push(alphabet[class - 1]);
            }
            previous = class;
        }
        Ok(text)
    }

    /// Runs a caller-supplied super-resolution model on nonoverlapping
    /// square tiles. Expects a row-major normalized output tile per input.
    /// Values are clipped to `[0, 1]` before conversion to Gray8.
    pub fn upscale(
        &self,
        input: ImageView<'_>,
        tile: usize,
        scale: usize,
        max_output_bytes: usize,
    ) -> Result<Image, ModelError> {
        let window = Window {
            width: tile,
            height: tile,
        };
        window.check(self, input)?;
        if scale < 2 || input.width() % tile != 0 || input.height() % tile != 0 {
            return Err(InvalidInput);
        }
        let side = tile.checked_mul(scale).ok_or(LimitExceeded)?;
        let area = side.checked_mul(side).ok_or(LimitExceeded)?;
        if area > 65536 {
            return Err(InvalidInput);
        }
        let w = input.width().checked_mul(scale).ok_or(LimitExceeded)?;
        let h = input.height().checked_mul(scale).ok_or(LimitExceeded)?;
        if w.checked_mul(h).ok_or(LimitExceeded)? > max_output_bytes {
            return Err(LimitExceeded);
        }
        let mut out = Image::zeros(w, h, PixelFormat::Gray8).map_err(|_| LimitExceeded)?;
        for y in (0..input.height()).step_by(tile) {
            for x in (0..input.width()).step_by(tile) {
                let values = self.predict_patch(input, window, x, y)?;
                if values.len() != area {
                    return Err(InvalidInput);
                }
                for (row, src) in values.chunks_exact(side).enumerate() {
                    let start = (y * scale + row) * w + x * scale;
                    for (dst, v) in out.as_bytes_mut()[start..start + side].iter_mut().zip(src) {
                        *dst = (v.clamp(0., 1.) * 255.).round() as u8;
                    }
                }
            }
        }
        Ok(out)
    }
}
