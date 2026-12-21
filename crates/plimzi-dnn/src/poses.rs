//! Discrete object pose retrieval with a fixed ONNX feature extractor.
use super::{ModelError, Network};
use plimzi_core::{ImageView, PixelFormat};

/// Object class and object-to-camera unit quaternion in `[w, x, y, z]` order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjectView {
    pub class: u32,
    pub rotation: [f64; 4],
}

/// Gallery of labeled object views. Borrows one embedding network for
/// both indexing and queries. Each input is a pre-cropped Gray8 image,
/// flattened by row and normalized by 255. No training or pose refinement.
pub struct PoseIndex<'a> {
    network: &'a Network,
    shape: [usize; 2],
    gallery: Vec<(ObjectView, Vec<f64>)>,
}

impl<'a> PoseIndex<'a> {
    /// Configure a common crop size matching the model input width.
    pub fn new(network: &'a Network, width: usize, height: usize) -> Result<Self, ModelError> {
        if width.checked_mul(height) != Some(network.width) {
            return Err(ModelError::InvalidInput);
        }
        Ok(Self {
            network,
            shape: [width, height],
            gallery: Vec::new(),
        })
    }
    fn descriptor(&self, image: ImageView<'_>) -> Result<Vec<f64>, ModelError> {
        if image.format() != PixelFormat::Gray8 || [image.width(), image.height()] != self.shape {
            return Err(ModelError::InvalidInput);
        }
        let mut input = Vec::with_capacity(self.network.width);
        for y in 0..image.height() {
            input.extend(image.row(y).unwrap().iter().map(|&p| f32::from(p) / 255.));
        }
        let features = self.network.run(&input)?;
        let norm = features
            .iter()
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>()
            .sqrt();
        if norm == 0. {
            return Err(ModelError::InvalidInput);
        }
        Ok(features.into_iter().map(|v| f64::from(v) / norm).collect())
    }

    /// Store a reference view. Rotation must have unit length within 1e-6.
    pub fn insert(&mut self, label: ObjectView, image: ImageView<'_>) -> Result<(), ModelError> {
        let norm = label.rotation.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !norm.is_finite() || (norm - 1.).abs() > 1e-6 {
            return Err(ModelError::InvalidInput);
        }
        let descriptor = self.descriptor(image)?;
        self.gallery
            .try_reserve(1)
            .map_err(|_| ModelError::LimitExceeded)?;
        self.gallery.push((label, descriptor));
        Ok(())
    }

    /// Return the nearest known orientation and Euclidean distance between
    /// unit descriptors, or None above the inclusive cutoff in `[0,2]`.
    /// Equal distances prefer the first inserted view.
    pub fn nearest(
        &self,
        image: ImageView<'_>,
        cutoff: f64,
    ) -> Result<Option<(ObjectView, f64)>, ModelError> {
        if !(0.0..=2.).contains(&cutoff) {
            return Err(ModelError::InvalidInput);
        }
        let query = self.descriptor(image)?;
        let mut best = None;
        for (label, descriptor) in &self.gallery {
            let d = descriptor
                .iter()
                .zip(&query)
                .map(|(p, q)| (p - q).powi(2))
                .sum::<f64>()
                .sqrt()
                .min(2.);
            if d <= cutoff && best.is_none_or(|(_, prev)| d < prev) {
                best = Some((*label, d));
            }
        }
        Ok(best)
    }
}
