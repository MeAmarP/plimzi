//! Local binary pattern histograms for aligned, pre-cropped Gray8 patches.
use plimzi_core::{ImageError, ImageView, PixelFormat};

/// A nearest-sample classifier. All crops must have the same dimensions.
/// No face localization, alignment, pretrained parameters or calibrated
/// acceptance threshold is provided.
pub struct Lbph {
    shape: (usize, usize),
    cells: [usize; 2],
    samples: Vec<(u32, Vec<[f64; 256]>)>,
}

impl Lbph {
    /// Train from labeled samples. Split the interior (excluding one pixel
    /// on each side) into equal cells, specified as `[columns, rows]`.
    pub fn train(samples: &[(u32, ImageView<'_>)], cells: [usize; 2]) -> Result<Self, ImageError> {
        let &(_, first) = samples.first().ok_or(ImageError::InvalidParameter)?;
        let mut model = Self {
            shape: (first.width(), first.height()),
            cells,
            samples: Vec::new(),
        };
        model
            .samples
            .try_reserve_exact(samples.len())
            .map_err(|_| ImageError::AllocationFailed)?;
        for &(label, view) in samples {
            model.samples.push((label, model.features(view)?));
        }
        Ok(model)
    }

    fn features(&self, view: ImageView<'_>) -> Result<Vec<[f64; 256]>, ImageError> {
        let (w, h) = self.shape;
        if view.format() != PixelFormat::Gray8 {
            return Err(ImageError::UnsupportedFormat);
        }
        if (view.width(), view.height()) != self.shape {
            return Err(ImageError::ShapeMismatch);
        }
        let [cols, rows] = self.cells;
        if w < 3 || h < 3 || cols == 0 || rows == 0 || (w - 2) % cols != 0 || (h - 2) % rows != 0 {
            return Err(ImageError::InvalidParameter);
        }
        let (cw, ch) = ((w - 2) / cols, (h - 2) / rows);
        let mut histograms = Vec::new();
        histograms
            .try_reserve_exact(cols * rows)
            .map_err(|_| ImageError::AllocationFailed)?;
        histograms.resize(cols * rows, [0.; 256]);
        for y in 1..h - 1 {
            let (a, b, c) = (
                view.row(y - 1).unwrap(),
                view.row(y).unwrap(),
                view.row(y + 1).unwrap(),
            );
            for x in 1..w - 1 {
                let neighbors = [
                    a[x - 1],
                    a[x],
                    a[x + 1],
                    b[x + 1],
                    c[x + 1],
                    c[x],
                    c[x - 1],
                    b[x - 1],
                ];
                let code = neighbors
                    .into_iter()
                    .fold(0usize, |v, n| (v << 1) | usize::from(n >= b[x]));
                let cell = (y - 1) / ch * cols + (x - 1) / cw;
                histograms[cell][code] += 1.;
            }
        }
        for bin in histograms.iter_mut().flatten() {
            *bin /= (cw * ch) as f64;
        }
        Ok(histograms)
    }

    /// Mean symmetric chi-square distance, scaled to `[0,1]`. Reject samples
    /// farther than the inclusive cutoff. Training order breaks exact ties.
    pub fn predict(
        &self,
        view: ImageView<'_>,
        cutoff: f64,
    ) -> Result<Option<(u32, f64)>, ImageError> {
        if !(0.0..=1.0).contains(&cutoff) {
            return Err(ImageError::InvalidParameter);
        }
        let query = self.features(view)?;
        let mut best = None;
        for (label, features) in &self.samples {
            let distance = features
                .iter()
                .flatten()
                .zip(query.iter().flatten())
                .map(|(&p, &q)| {
                    if p + q > 0. {
                        (p - q).powi(2) / (p + q)
                    } else {
                        0.
                    }
                })
                .sum::<f64>()
                / (2. * query.len() as f64);
            let distance = distance.min(1.);
            if distance <= cutoff && best.is_none_or(|(_, d)| distance < d) {
                best = Some((*label, distance));
            }
        }
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recognizes_shifted_intensity_and_rejects_unseen_texture() {
        let crop = |data| ImageView::from_bytes(3, 3, PixelFormat::Gray8, 4, data).unwrap();
        let a = crop(&[0, 0, 0, 9, 0, 1, 0, 9, 0, 0, 0]);
        let b = crop(&[1, 1, 1, 9, 1, 0, 1, 9, 1, 1, 1]);
        let brighter = crop(&[5, 5, 5, 0, 5, 7, 5, 0, 5, 5, 5]);
        let other = crop(&[0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2]);
        let model = Lbph::train(&[(4, b), (8, a), (9, a)], [1, 1]).unwrap();
        assert_eq!(model.predict(brighter, 0.).unwrap(), Some((8, 0.)));
        assert_eq!(model.predict(other, 0.99).unwrap(), None);
        assert_eq!(model.predict(other, 1.).unwrap(), Some((4, 1.)));
        assert_eq!(
            model.predict(b.crop(0, 0, 1, 1).unwrap(), 1.),
            Err(ImageError::ShapeMismatch)
        );
        assert!(Lbph::train(&[(4, b)], [2, 1]).is_err());
        assert!(Lbph::train(&[], [1, 1]).is_err());
        assert!(model.predict(b, f64::NAN).is_err());
    }
}
