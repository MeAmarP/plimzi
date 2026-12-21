//! Timestamped frame streams, background modeling and tracking.
#![forbid(unsafe_code)]
pub mod tracker;
use plimzi_core::{Image, ImageError, ImageView, PixelFormat};
use plimzi_imgproc::match_template;
use std::time::Duration;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub image: Image,
    pub timestamp: Duration,
}
pub trait FrameSource {
    type Error;
    /// End of stream is Ok(None).
    fn next_frame(&mut self) -> Result<Option<Frame>, Self::Error>;
}
pub trait FrameSink {
    type Error;
    fn write_frame(&mut self, frame: &Frame) -> Result<(), Self::Error>;
}

/// A timestamped stream of independently encoded PGM or PPM frames.
pub struct NetpbmSequence<I> {
    frames: I,
    max_bytes: usize,
}
impl<I: Iterator> NetpbmSequence<I> {
    pub fn new(frames: I, max_bytes: usize) -> Self {
        Self { frames, max_bytes }
    }
}
impl<B: AsRef<[u8]>, I: Iterator<Item = (Duration, B)>> FrameSource for NetpbmSequence<I> {
    type Error = plimzi_imgcodecs::DecodeError;
    fn next_frame(&mut self) -> Result<Option<Frame>, Self::Error> {
        self.frames
            .next()
            .map(|(timestamp, data)| {
                let image = plimzi_imgcodecs::decode_netpbm(data.as_ref(), self.max_bytes)?;
                Ok(Frame { image, timestamp })
            })
            .transpose()
    }
}

impl FrameSink for Vec<Frame> {
    type Error = std::convert::Infallible;
    fn write_frame(&mut self, frame: &Frame) -> Result<(), Self::Error> {
        self.push(frame.clone());
        Ok(())
    }
}

/// Gray8 exponential running average with floating point history.
pub struct Background {
    width: usize,
    height: usize,
    mean: Vec<f32>,
}
impl Background {
    pub fn new(first: ImageView<'_>) -> Result<Self, ImageError> {
        if first.format() != PixelFormat::Gray8 {
            return Err(ImageError::UnsupportedFormat);
        }
        let (width, height) = (first.width(), first.height());
        let mut mean = Vec::new();
        mean.try_reserve_exact(width * height)
            .map_err(|_| ImageError::AllocationFailed)?;
        for y in 0..height {
            mean.extend(first.row(y).unwrap().iter().copied().map(f32::from));
        }
        Ok(Self {
            width,
            height,
            mean,
        })
    }
    /// Thresholds absolute residuals before updating the mean. Rate zero freezes the model.
    pub fn apply(
        &mut self,
        frame: ImageView<'_>,
        rate: f32,
        threshold: u8,
    ) -> Result<Image, ImageError> {
        if !(0.0..=1.0).contains(&rate) {
            return Err(ImageError::InvalidParameter);
        }
        if (frame.width(), frame.height(), frame.format())
            != (self.width, self.height, PixelFormat::Gray8)
        {
            return Err(ImageError::ShapeMismatch);
        }
        let mut out = Image::zeros(self.width, self.height, PixelFormat::Gray8)?;
        for (i, (mean, dst)) in self.mean.iter_mut().zip(out.as_bytes_mut()).enumerate() {
            let delta = f32::from(frame.row(i / self.width).unwrap()[i % self.width]) - *mean;
            if delta.abs() > f32::from(threshold) {
                *dst = 255;
            }
            *mean += rate * delta;
        }
        Ok(out)
    }
}

/// Integer sparse flow by bounded patch search. Returns displacement in pixels
/// from the first view to the second. Equal errors favor raster order.
pub fn track_patch(
    first: ImageView<'_>,
    second: ImageView<'_>,
    center: (usize, usize),
    radius: usize,
    search: usize,
) -> Result<(isize, isize), ImageError> {
    if (first.width(), first.height(), first.format())
        != (second.width(), second.height(), second.format())
    {
        return Err(ImageError::ShapeMismatch);
    }
    let (x, y) = center;
    let side = radius
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or(ImageError::LayoutOverflow)?;
    if x < radius || y < radius {
        return Err(ImageError::OutOfBounds);
    }
    let patch = first.crop(x - radius, y - radius, side, side)?;
    let (x0, y0) = (
        (x - radius).saturating_sub(search),
        (y - radius).saturating_sub(search),
    );
    let x1 = second.width().min((x + radius + 1).saturating_add(search));
    let y1 = second.height().min((y + radius + 1).saturating_add(search));
    let best = match_template(second.crop(x0, y0, x1 - x0, y1 - y0)?, patch)?;
    Ok((
        (x0 + best.x + radius) as isize - x as isize,
        (y0 + best.y + radius) as isize - y as isize,
    ))
}

/// One-dimensional constant-velocity Kalman tracker with independent unit
/// initial variances. Use one per axis. Time steps are in seconds.
#[derive(Clone, Copy, Debug)]
pub struct Kalman {
    position: f64,
    velocity: f64,
    covariance: [f64; 3],
}
impl Kalman {
    pub fn new(position: f64) -> Option<Self> {
        position.is_finite().then_some(Self {
            position,
            velocity: 0.,
            covariance: [1., 0., 1.],
        })
    }
    /// Predicts with discrete acceleration variance q, then optionally corrects
    /// using a measured position and its positive variance.
    pub fn step(
        &mut self,
        dt: f64,
        q: f64,
        measurement: Option<(f64, f64)>,
    ) -> Result<(f64, f64), ImageError> {
        if !(dt > 0. && q >= 0.)
            || measurement.is_some_and(|(z, r)| !z.is_finite() || !r.is_finite() || r <= 0.)
        {
            return Err(ImageError::InvalidParameter);
        }
        let [a, b, c] = self.covariance;
        let mut x = self.position + dt * self.velocity;
        let mut v = self.velocity;
        let aa = a + 2. * dt * b + dt * dt * c + 0.25 * dt.powi(4) * q;
        let ab = b + dt * c + 0.5 * dt.powi(3) * q;
        let bb = c + dt * dt * q;
        let covariance = if let Some((z, r)) = measurement {
            let s = aa + r;
            if !s.is_finite() {
                return Err(ImageError::InvalidParameter);
            }
            let innovation = z - x;
            x += aa / s * innovation;
            v += ab / s * innovation;
            [aa / s * r, ab / s * r, (bb - ab / s * ab).max(0.)]
        } else {
            [aa, ab, bb]
        };
        if ![x, v].into_iter().chain(covariance).all(f64::is_finite) {
            return Err(ImageError::InvalidParameter);
        }
        *self = Self {
            position: x,
            velocity: v,
            covariance,
        };
        Ok((x, v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn streams_tracks_and_updates_background() {
        let t = Duration::from_millis(50);
        let mut frames = NetpbmSequence::new(
            [
                (Duration::ZERO, b"P5 4 1 255 \0\xff\0\0"),
                (t, b"P5 4 1 255 \0\0\xff\0"),
            ]
            .into_iter(),
            4,
        );
        let first = frames.next_frame().unwrap().unwrap();
        let next = frames.next_frame().unwrap().unwrap();
        let mut sink = Vec::new();
        sink.write_frame(&next).unwrap();
        assert_eq!(sink[0].timestamp, t);
        assert!(frames.next_frame().unwrap().is_none());
        let (a, b) = (first.image.view(), next.image.view());
        assert_eq!(track_patch(a, b, (1, 0), 0, 2), Ok((1, 0)));
        assert_eq!(
            track_patch(a, b, (1, 0), 1, 2),
            Err(ImageError::OutOfBounds)
        );
        let mut model = Background::new(a).unwrap();
        assert_eq!(model.apply(b, 1., 10).unwrap().as_bytes(), [0, 255, 255, 0]);
        assert_eq!(model.apply(b, 0., 10).unwrap().as_bytes(), [0; 4]);
    }
    #[test]
    fn prediction_bridges_missing_measurements() {
        let mut filter = Kalman::new(0.).unwrap();
        for i in 1..30 {
            filter.step(1., 0., Some((i as f64, 0.01))).unwrap();
        }
        assert!(filter.step(-1., 0., None).is_err());
        let (x, v) = filter.step(1., 0., None).unwrap();
        assert!((x - 30.).abs() < 0.01 && (v - 1.).abs() < 0.01);
    }
}

pub mod y4m;

mod flow;
pub use flow::{Flow, dense_flow};

mod alignment;
pub use alignment::{Stabilized, stabilize, super_resolution_2x, track_silhouette};

#[cfg(feature = "ffmpeg")]
pub mod ffmpeg;
