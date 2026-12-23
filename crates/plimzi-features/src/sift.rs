//! Gaussian scale space and gradient descriptors for Gray8 images.
use super::Keypoint;
use plimzi_core::{ImageError, ImageView, PixelFormat, numeric::Matrix};
use plimzi_imgproc::gaussian_plane;
use std::f64::consts::TAU;

pub type SiftDescriptor = [f32; 128];

/// Exact Euclidean nearest neighbor. Reject nonfinite queries and skip
/// nonfinite training descriptors. Ties prefer the first training sample.
pub fn nearest_sift(query: &SiftDescriptor, train: &[SiftDescriptor]) -> Option<(usize, f64)> {
    train
        .iter()
        .enumerate()
        .filter_map(|(i, row)| {
            let d = row
                .iter()
                .zip(query)
                .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
                .sum::<f64>()
                .sqrt();
            d.is_finite().then_some((i, d))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

struct Patch<'a> {
    pixels: &'a [f64],
    width: usize,
    center: [f64; 2],
    sigma: f64,
}

impl Patch<'_> {
    fn gradients(&self, radius: f64, mut vote: impl FnMut(f64, f64, f64, f64)) {
        let [x, y] = self.center;
        let w = self.width;
        let h = self.pixels.len() / w;
        for j in ((y - radius).ceil() as usize).max(1)..=((y + radius) as usize).min(h - 2) {
            for i in ((x - radius).ceil() as usize).max(1)..=((x + radius) as usize).min(w - 2) {
                let k = j * w + i;
                let dx = self.pixels[k + 1] - self.pixels[k - 1];
                let dy = self.pixels[k + w] - self.pixels[k - w];
                vote(i as f64 - x, j as f64 - y, dy.atan2(dx), dx.hypot(dy));
            }
        }
    }

    fn orientation(&self) -> f64 {
        let mut hist = [0.; 36];
        let width = 1.5 * self.sigma;
        self.gradients(3. * width, |x, y, angle, magnitude| {
            let bin = (angle.rem_euclid(TAU) * 36. / TAU).round() as usize % 36;
            hist[bin] += magnitude * (-(x * x + y * y) / (2. * width * width)).exp();
        });
        for _ in 0..4 {
            hist = std::array::from_fn(|i| {
                (hist[(i + 35) % 36] + 2. * hist[i] + hist[(i + 1) % 36]) * 0.25
            });
        }
        let i = (0..36)
            .max_by(|&a, &b| hist[a].total_cmp(&hist[b]))
            .unwrap();
        let (l, r) = (hist[(i + 35) % 36], hist[(i + 1) % 36]);
        let curvature = 2. * hist[i] - l - r;
        let offset = if curvature > 0. {
            0.5 * (r - l) / curvature
        } else {
            0.
        };
        ((i as f64 + offset) * TAU / 36.).rem_euclid(TAU)
    }

    fn descriptor(&self, angle: f64) -> Option<SiftDescriptor> {
        let mut hist = [0.; 128];
        let (s, c) = angle.sin_cos();
        let cell = 3. * self.sigma;
        self.gradients(3.54 * cell, |x, y, a, mag| {
            let (u, v) = ((x * c + y * s) / cell, (y * c - x * s) / cell);
            let weight = mag * (-(u * u + v * v) / 8.).exp();
            let bins = |f: f64| {
                [
                    (f.floor() as i32, 1. - f.rem_euclid(1.)),
                    (f.floor() as i32 + 1, f.rem_euclid(1.)),
                ]
            };
            for (i, wx) in bins(u + 1.5) {
                for (j, wy) in bins(v + 1.5) {
                    if !(0..4).contains(&i) || !(0..4).contains(&j) {
                        continue;
                    }
                    for (k, wa) in bins((a - angle).rem_euclid(TAU) * 8. / TAU) {
                        hist[((j * 4 + i) * 8 + k % 8) as usize] += weight * wx * wy * wa;
                    }
                }
            }
        });
        let norm = |h: &[f64; 128]| h.iter().map(|v| v * v).sum::<f64>().sqrt();
        let n = norm(&hist);
        if n <= f64::EPSILON {
            return None;
        }
        let clipped = hist.map(|x| (x / n).min(0.2));
        let n = norm(&clipped);
        Some(clipped.map(|x| (x / n) as f32))
    }
}

// Fit a quadratic in x, y and log scale at a strict 26-neighbor extremum.
// Reject ridges with a principal curvature ratio above ten.
fn localize(
    dog: &[Vec<f64>],
    level: usize,
    i: usize,
    w: usize,
    threshold: f64,
) -> Option<([f64; 3], f64)> {
    let val = dog[level][i];
    if val.abs() < threshold * 0.5 || val == 0. {
        return None;
    }
    for (k, plane) in dog.iter().enumerate().skip(level - 1).take(3) {
        for mid in [i - w, i, i + w] {
            for (j, &neighbor) in plane.iter().enumerate().skip(mid - 1).take(3) {
                if (k, j) != (level, i) && (neighbor - val) * val >= 0. {
                    return None;
                }
            }
        }
    }
    let center = &dog[level];
    let below = &dog[level - 1];
    let above = &dog[level + 1];
    let xx = center[i + 1] + center[i - 1] - 2. * val;
    let yy = center[i + w] + center[i - w] - 2. * val;
    let xy = (center[i + w + 1] + center[i - w - 1] - center[i + w - 1] - center[i - w + 1]) * 0.25;
    if (xx + yy).powi(2) >= 12.1 * (xx * yy - xy * xy) {
        return None;
    }
    let mixed = |d| (above[i + d] - above[i - d] - below[i + d] + below[i - d]) * 0.25;
    let (xs, ys, ss) = (mixed(1usize), mixed(w), above[i] + below[i] - 2. * val);
    let gradient = [
        center[i + 1] - center[i - 1],
        center[i + w] - center[i - w],
        above[i] - below[i],
    ]
    .map(|v| v * 0.5);
    let offset = Matrix([[xx, xy, xs], [xy, yy, ys], [xs, ys, ss]]).solve(gradient.map(|v| -v))?;
    if offset.iter().any(|v| v.abs() > 0.75) {
        return None;
    }
    let response = (val + 0.5 * gradient.iter().zip(offset).map(|(a, b)| a * b).sum::<f64>()).abs();
    (response >= threshold).then_some((offset, response))
}

/// SIFT with three intervals per octave and one dominant orientation per
/// extremum. Contrast is an absolute difference in normalized intensities.
/// Scale is Gaussian sigma in original pixels. Descriptors use a rotated
/// 4×4 grid, eight angular bins, trilinear voting and clipped L2 normalization.
pub fn sift(
    input: ImageView<'_>,
    contrast: f64,
    octaves: usize,
    limit: usize,
) -> Result<Vec<Keypoint<SiftDescriptor>>, ImageError> {
    if input.format() != PixelFormat::Gray8 {
        return Err(ImageError::UnsupportedFormat);
    }
    if !(0.0..=1.).contains(&contrast) || !(1..=8).contains(&octaves) {
        return Err(ImageError::InvalidParameter);
    }
    let (mut w, mut h) = (input.width(), input.height());
    let mut out = Vec::new();
    if limit == 0 || w.min(h) < 9 {
        return Ok(out);
    }
    let mut raw = Vec::new();
    raw.try_reserve_exact(w * h)
        .map_err(|_| ImageError::AllocationFailed)?;
    for y in 0..h {
        raw.extend(input.row(y).unwrap().iter().map(|&x| f64::from(x) / 255.));
    }
    let mut base = gaussian_plane(&raw, w, (1.6f64.powi(2) - 0.25).sqrt())?;
    drop(raw);
    for octave in 0..octaves {
        let scale = (1usize << octave) as f64;
        let sigma = |l: f64| 1.6 * 2f64.powf(l / 3.);
        let mut levels = vec![base];
        let mut dog = Vec::new();
        for l in 1..=5 {
            let delta = (sigma(l as f64).powi(2) - sigma(l as f64 - 1.).powi(2)).sqrt();
            let prev = &levels[l - 1];
            let next = gaussian_plane(prev, w, delta)?;
            dog.push(next.iter().zip(prev).map(|(a, b)| a - b).collect());
            levels.push(next);
        }
        for (l, plane) in levels.iter().enumerate().skip(1).take(3) {
            for y in 2..h - 2 {
                for x in 2..w - 2 {
                    let Some(([dx, dy, ds], response)) = localize(&dog, l, y * w + x, w, contrast)
                    else {
                        continue;
                    };
                    let center = [x as f64 + dx, y as f64 + dy];
                    let patch = Patch {
                        pixels: plane,
                        width: w,
                        center,
                        sigma: sigma(l as f64 + ds),
                    };
                    let angle = patch.orientation();
                    if let Some(descriptor) = patch.descriptor(angle) {
                        out.push(Keypoint {
                            position: center.map(|v| v * scale),
                            angle,
                            scale: patch.sigma * scale,
                            response,
                            descriptor,
                        });
                    }
                }
            }
        }
        if octave + 1 == octaves || w.min(h) < 18 {
            break;
        }
        let next = &levels[3];
        base = next
            .chunks_exact(w)
            .step_by(2)
            .flat_map(|row| row.iter().step_by(2).copied())
            .collect();
        w = w.div_ceil(2);
        h = h.div_ceil(2);
    }
    out.sort_by(|a, b| b.response.total_cmp(&a.response));
    out.truncate(limit);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::Image;
    #[test]
    fn localizes_and_matches_shifted_blobs() {
        let mut a = Image::zeros(128, 112, PixelFormat::Gray8).unwrap();
        for (i, v) in a.as_bytes_mut().iter_mut().enumerate() {
            let (x, y) = ((i % 128) as f64, (i / 128) as f64);
            for (u, w, s) in [
                (30., 40., 2.5),
                (92., 75., 4.8),
                (42., 82., 3.),
                (84., 28., 2.8),
                (97., 37., 3.),
            ] {
                *v = v.saturating_add(
                    (230. * (-((x - u).powi(2) + 1.25 * (y - w).powi(2)) / (2. * s * s)).exp())
                        as u8,
                );
            }
        }
        let left = sift(a.view().crop(0, 0, 120, 112).unwrap(), 0.02, 3, 20).unwrap();
        let right = sift(a.view().crop(8, 0, 120, 112).unwrap(), 0.02, 3, 20).unwrap();
        let train: Vec<_> = right.iter().map(|p| p.descriptor).collect();
        assert!(left.iter().any(|k| k.scale > 3.5));
        let mut n = 0;
        for p in left {
            let (j, d) = nearest_sift(&p.descriptor, &train).unwrap();
            assert!((p.descriptor.iter().map(|v| v * v).sum::<f32>() - 1.).abs() < 1e-5);
            let q = right[j].position;
            if d < 0.2 && (p.position[0] - q[0] - 8.).hypot(p.position[1] - q[1]) < 0.1 {
                n += 1;
            }
        }
        assert!(n >= 3, "only {n} matches");
        assert!(sift(a.view(), f64::NAN, 1, 50).is_err());
        assert!(nearest_sift(&[f32::NAN; 128], &train).is_none());
    }
}
