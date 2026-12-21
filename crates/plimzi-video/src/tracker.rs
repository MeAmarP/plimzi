//! Fixed-scale correlation tracking for local motion in Gray8 video.
use plimzi_core::{ImageError, ImageView, PixelFormat, numeric::fft};

type Complex = (f64, f64);
fn product((x, y): Complex, (u, v): Complex) -> Complex {
    (x * u - y * v, x * v + y * u)
}
fn transform(data: &mut [Complex], n: usize, inverse: bool) {
    // All internal buffers are square with power-of-two side lengths.
    for _ in 0..2 {
        for row in data.chunks_exact_mut(n) {
            fft(row, inverse).unwrap();
        }
        for i in 0..n {
            for j in 0..i {
                data.swap(i * n + j, j * n + i);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Kernelized correlation filter with the linear kernel.
    Kcf,
    /// Channel and spatial reliability with rectangular target support,
    /// intensity and two signed gradients.
    Csrt,
}

struct Channel {
    filter: Vec<Complex>,
    reliability: f64,
}

/// Tracks one square using a Hann-windowed search region twice its size.
/// Small translations only. No scale search, segmentation or re-detection.
pub struct Tracker {
    method: Method,
    origin: [usize; 2],
    side: usize,
    shape: [usize; 2],
    channels: Vec<Channel>,
}

fn features(
    view: ImageView<'_>,
    [x, y]: [usize; 2],
    side: usize,
    method: Method,
) -> Result<Vec<Vec<Complex>>, ImageError> {
    if view.format() != PixelFormat::Gray8 {
        return Err(ImageError::UnsupportedFormat);
    }
    let target = view.crop(x, y, side, side)?;
    let first = target.row(0).unwrap()[0];
    if (0..side).all(|j| target.row(j).unwrap().iter().all(|&v| v == first)) {
        return Err(ImageError::InvalidParameter);
    }
    let n = 2 * side;
    let sample = |i: usize, j: usize| {
        let u = (x + i).saturating_sub(side / 2).min(view.width() - 1);
        let v = (y + j).saturating_sub(side / 2).min(view.height() - 1);
        f64::from(view.row(v).unwrap()[u]) / 255.
    };
    let mean = (0..n * n).map(|k| sample(k % n, k / n)).sum::<f64>() / (n * n) as f64;
    let window: Vec<_> = (0..n)
        .map(|i| {
            (std::f64::consts::PI * i as f64 / (n - 1) as f64)
                .sin()
                .powi(2)
        })
        .collect();
    let count = if method == Method::Kcf { 1 } else { 3 };
    let mut channels = vec![vec![(0., 0.); n * n]; count];
    for j in 1..n - 1 {
        for i in 1..n - 1 {
            let w = window[i] * window[j];
            let k = j * n + i;
            channels[0][k].0 = w * (sample(i, j) - mean);
            if count > 1 {
                channels[1][k].0 = w * (sample(i + 1, j) - sample(i - 1, j));
                channels[2][k].0 = w * (sample(i, j + 1) - sample(i, j - 1));
            }
        }
    }
    for c in &mut channels {
        transform(c, n, false);
    }
    Ok(channels)
}

fn response(input: &[Complex], filter: &[Complex], n: usize) -> Vec<Complex> {
    let mut values: Vec<_> = input
        .iter()
        .zip(filter)
        .map(|(&x, &h)| product(x, h))
        .collect();
    transform(&mut values, n, true);
    values
}

fn train(input: Vec<Vec<Complex>>, side: usize, method: Method) -> Vec<Channel> {
    let n = 2 * side;
    let mut label: Vec<_> = (0..n * n)
        .map(|k| {
            let d = |x: usize| x.min(n - x) as f64;
            let r = d(k % n).hypot(d(k / n)) / (side as f64 * 0.08);
            ((-0.5 * r * r).exp(), 0.)
        })
        .collect();
    transform(&mut label, n, false);
    input
        .into_iter()
        .map(|x| {
            // Solve X H = Y in the Fourier domain. For CSRT alternate
            // this ridge update with projection onto the target support.
            let constrained = method == Method::Csrt;
            let mut h = vec![(0., 0.); n * n];
            let mut dual = h.clone();
            let mut rho = if constrained { 1. } else { 0. };
            for _ in 0..if constrained { 5 } else { 1 } {
                for k in 0..n * n {
                    let (a, b) = x[k];
                    let (u, v) = product((a, -b), label[k]);
                    let denominator = a * a + b * b + 0.01 + rho;
                    h[k] = (
                        (u + rho * h[k].0 - dual[k].0) / denominator,
                        (v + rho * h[k].1 - dual[k].1) / denominator,
                    );
                }
                if constrained {
                    let free = h.clone();
                    for (f, d) in h.iter_mut().zip(&dual) {
                        f.0 += d.0 / rho;
                        f.1 += d.1 / rho;
                    }
                    transform(&mut h, n, true);
                    for (k, f) in h.iter_mut().enumerate() {
                        // Convolution reverses the centered template modulo n.
                        let inside = |i: usize| (side / 2 + 1..=side + side / 2).contains(&i);
                        if !inside(k % n) || !inside(k / n) {
                            *f = (0., 0.);
                        }
                    }
                    transform(&mut h, n, false);
                    for k in 0..n * n {
                        dual[k].0 += rho * (free[k].0 - h[k].0);
                        dual[k].1 += rho * (free[k].1 - h[k].1);
                    }
                    rho *= 3.;
                }
            }
            let reliability = response(&x, &h, n)[0].0.max(0.);
            Channel {
                filter: h,
                reliability,
            }
        })
        .collect()
}

impl Tracker {
    /// Initialize on a textured square at its top-left pixel. Side must be
    /// a power of two from 4 through 128.
    pub fn new(
        view: ImageView<'_>,
        origin: [usize; 2],
        side: usize,
        method: Method,
    ) -> Result<Self, ImageError> {
        if !(4..=128).contains(&side) || !side.is_power_of_two() {
            return Err(ImageError::InvalidParameter);
        }
        let channels = train(features(view, origin, side, method)?, side, method);
        Ok(Self {
            method,
            origin,
            side,
            shape: [view.width(), view.height()],
            channels,
        })
    }
    /// Return the updated top-left corner. A flat target or weak peak yields
    /// None. Rejected observations leave the location and model untouched.
    pub fn update(&mut self, view: ImageView<'_>) -> Result<Option<[usize; 2]>, ImageError> {
        if [view.width(), view.height()] != self.shape {
            return Err(ImageError::ShapeMismatch);
        }
        let extract = |origin| match features(view, origin, self.side, self.method) {
            Ok(v) => Ok(Some(v)),
            Err(ImageError::InvalidParameter | ImageError::OutOfBounds) => Ok(None),
            Err(e) => Err(e),
        };
        let Some(input) = extract(self.origin)? else {
            return Ok(None);
        };
        let n = self.side * 2;
        let mut scores = vec![0.; n * n];
        let mut total = 0.;
        for (channel, x) in self.channels.iter().zip(input) {
            let r = response(&x, &channel.filter, n);
            let peak = r.iter().map(|v| v.0).fold(0., f64::max);
            let weight = channel.reliability * peak;
            total += weight;
            for (score, (v, _)) in scores.iter_mut().zip(r) {
                *score += weight * v;
            }
        }
        let (k, &score) = scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        if score <= total * 0.1 {
            return Ok(None);
        }
        let shift = |i: usize| {
            if i < self.side {
                i as isize
            } else {
                i as isize - n as isize
            }
        };
        let (Some(x), Some(y)) = (
            self.origin[0].checked_add_signed(shift(k % n)),
            self.origin[1].checked_add_signed(shift(k / n)),
        ) else {
            return Ok(None);
        };
        let Some(data) = extract([x, y])? else {
            return Ok(None);
        };
        let fresh = train(data, self.side, self.method);
        for (old, new) in self.channels.iter_mut().zip(fresh) {
            old.reliability = 0.95 * old.reliability + 0.05 * new.reliability;
            for (a, b) in old.filter.iter_mut().zip(new.filter) {
                a.0 = 0.95 * a.0 + 0.05 * b.0;
                a.1 = 0.95 * a.1 + 0.05 * b.1;
            }
        }
        self.origin = [x, y];
        Ok(Some(self.origin))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::Image;
    #[test]
    fn follows_translations_and_preserves_model_across_blank_frames() {
        let frame = |x: usize, y: usize| {
            let mut img = Image::zeros(56, 48, PixelFormat::Gray8).unwrap();
            for k in 0..256 {
                img.as_bytes_mut()[(y + k / 16) * 56 + x + k % 16] = (k * 53 + k * k * 17) as u8;
            }
            img
        };
        let empty = Image::zeros(56, 48, PixelFormat::Gray8).unwrap();
        for method in [Method::Kcf, Method::Csrt] {
            let img = frame(18, 15);
            let mut tracker = Tracker::new(img.view(), [18, 15], 16, method).unwrap();
            assert_eq!(tracker.update(empty.view()).unwrap(), None);
            for [x, y] in [[20, 14], [19, 16], [17, 17]] {
                assert_eq!(
                    tracker.update(frame(x, y).view()).unwrap(),
                    Some([x, y]),
                    "{method:?}"
                );
            }
            assert!(Tracker::new(img.view(), [0, 0], 7, method).is_err());
            assert!(Tracker::new(img.view(), [41, 33], 16, method).is_err());
            assert!(Tracker::new(empty.view(), [0, 0], 16, method).is_err());
            let edge = frame(0, 0);
            let mut t = Tracker::new(edge.view(), [0, 0], 16, method).unwrap();
            assert_eq!(t.update(edge.view()).unwrap(), Some([0, 0]));
        }
    }
}
