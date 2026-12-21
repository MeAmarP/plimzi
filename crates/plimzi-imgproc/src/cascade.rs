//! A small single-scale cascade of pixel contrast tests.
use plimzi_core::{Image, ImageError, ImageView, PixelFormat};

/// Accept a window when intensity at positive minus intensity at negative
/// is at least minimum. Both offsets are `[x,y]` from the window's top left.
#[derive(Clone, Copy, Debug)]
pub struct ContrastStage {
    pub positive: [u8; 2],
    pub negative: [u8; 2],
    pub minimum: i16,
}

impl ContrastStage {
    /// Validates a complete detector before scalar or device execution.
    pub fn validate(stages: &[Self]) -> Result<(), ImageError> {
        if !(1..=256).contains(&stages.len())
            || stages.iter().any(|s| !(-255..=255).contains(&s.minimum))
        {
            return Err(ImageError::InvalidParameter);
        }
        Ok(())
    }
}

/// Slide a caller-supplied cascade at unit stride. The returned Gray8 mask
/// has 255 at each origin passing every stage. A test beyond the input
/// rejects the window. No padding, normalization or nonmaximum suppression.
pub fn contrast_cascade(
    input: ImageView<'_>,
    stages: &[ContrastStage],
) -> Result<Image, ImageError> {
    if input.format() != PixelFormat::Gray8 {
        return Err(ImageError::UnsupportedFormat);
    }
    ContrastStage::validate(stages)?;
    let mut out = Image::zeros(input.width(), input.height(), PixelFormat::Gray8)?;
    for (i, mask) in out.as_bytes_mut().iter_mut().enumerate() {
        let (x, y) = (i % input.width(), i / input.width());
        let sample = |[dx, dy]: [u8; 2]| {
            input
                .row(y + usize::from(dy))?
                .get(x + usize::from(dx))
                .copied()
                .map(i16::from)
        };
        let accepted=stages.iter().all(|stage| {
            matches!((sample(stage.positive),sample(stage.negative)),(Some(a),Some(b)) if a-b>=stage.minimum)
        });
        if accepted {
            *mask = 255;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn requires_all_stages_and_rejects_partial_windows() {
        let input =
            ImageView::from_bytes(5, 1, PixelFormat::Gray8, 5, &[20, 80, 10, 100, 99]).unwrap();
        let left = ContrastStage {
            positive: [1, 0],
            negative: [0, 0],
            minimum: 60,
        };
        let right = ContrastStage {
            negative: [2, 0],
            ..left
        };
        assert_eq!(
            contrast_cascade(input, &[left, right]).unwrap().as_bytes(),
            &[255, 0, 0, 0, 0]
        );
        assert!(contrast_cascade(input, &[]).is_err());
        assert!(contrast_cascade(input, &[left; 257]).is_err());
        assert!(
            contrast_cascade(
                input,
                &[ContrastStage {
                    minimum: -256,
                    ..left
                }]
            )
            .is_err()
        );
    }
}
