use super::{Descriptor, Detector, Keypoint};
use plimzi_core::{Image, ImageError, ImageView, PixelFormat};
use plimzi_imgproc::{gaussian_blur, pyr_down};

fn angle(input: ImageView<'_>, x: usize, y: usize) -> f64 {
    let (mut a, mut b) = (0i32, 0i32);
    for v in -15i32..=15 {
        let row = input
            .row(y.checked_add_signed(v as isize).unwrap())
            .unwrap();
        for u in -15i32..=15 {
            if u * u + v * v <= 225 {
                let luma = i32::from(row[x.checked_add_signed(u as isize).unwrap()]);
                a += u * luma;
                b += v * luma;
            }
        }
    }
    (b as f64).atan2(a as f64)
}

fn describe(input: ImageView<'_>, x: usize, y: usize, theta: f64) -> Descriptor {
    let (s, c) = theta.sin_cos();
    let mut seed = 0x84ab98f1u32;
    let mut coord = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        f64::from(seed % 21) - 10.
    };
    let mut sample = || {
        let (u, v) = (coord(), coord());
        let col = x
            .checked_add_signed((c * u - s * v).round() as isize)
            .unwrap();
        let row = y
            .checked_add_signed((s * u + c * v).round() as isize)
            .unwrap();
        input.row(row).unwrap()[col]
    };
    std::array::from_fn(|_| (0..8).fold(0, |byte, k| byte | (u8::from(sample() < sample()) << k)))
}

/// Oriented FAST-9 with intensity centroid angles and rotated BRIEF.
/// Uses up to eight octave levels, a circular radius-15 patch and a
/// deterministic Plimzi sampling pattern. Scale is the octave pixel spacing.
/// Rank by FAST response and preserve raster order on ties within a level.
pub fn orb(
    input: ImageView<'_>,
    threshold: u8,
    levels: usize,
    limit: usize,
) -> Result<Vec<Keypoint<Descriptor>>, ImageError> {
    if input.format() != PixelFormat::Gray8 {
        return Err(ImageError::UnsupportedFormat);
    }
    if !(1..=8).contains(&levels) {
        return Err(ImageError::InvalidParameter);
    }
    let mut out = Vec::new();
    let mut reduced: Option<Image> = None;
    for octave in 0..levels {
        let view = reduced.as_ref().map_or(input, Image::view);
        if limit == 0 || view.width().min(view.height()) < 31 {
            break;
        }
        let scale = (1usize << octave) as f64;
        let blurred = gaussian_blur(view, 1.5)?;
        let corners = Detector::Fast9 { threshold }.detect(view, 0., usize::MAX)?;
        for corner in corners
            .into_iter()
            .filter(|p| {
                p.x >= 15 && p.y >= 15 && p.x < view.width() - 15 && p.y < view.height() - 15
            })
            .take(limit)
        {
            let (x, y) = (corner.x, corner.y);
            let theta = angle(view, x, y);
            out.push(Keypoint {
                position: [x as f64 * scale, y as f64 * scale],
                angle: theta,
                scale,
                response: corner.score,
                descriptor: describe(blurred.view(), x, y, theta),
            });
        }
        if octave + 1 < levels {
            reduced = Some(pyr_down(view)?);
        }
    }
    out.sort_by(|a, b| b.response.total_cmp(&a.response));
    out.truncate(limit);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nearest;
    #[test]
    fn rotated_patch_matches_by_hamming_distance() {
        let mut a = Image::zeros(81, 81, PixelFormat::Gray8).unwrap();
        let mut b = a.clone();
        for y in 0..81 {
            for x in 0..81 {
                let v = ((x * 257 + y * 103 + x * y * 11 + x * x * 3) % 251) as u8;
                a.as_bytes_mut()[y * 81 + x] = v;
                b.as_bytes_mut()[x * 81 + 80 - y] = v;
            }
        }
        let src = orb(a.view(), 20, 2, 200).unwrap();
        let dst = orb(b.view(), 20, 2, 200).unwrap();
        let train: Vec<_> = dst.iter().map(|d| d.descriptor).collect();
        let correct = src
            .iter()
            .filter(|p| {
                let (j, d) = nearest(&p.descriptor, &train).unwrap();
                d <= 2 && dst[j].position == [80. - p.position[1], p.position[0]]
            })
            .count();
        assert!(
            correct > 30 && correct * 4 > src.len() * 3,
            "{correct} of {}",
            src.len()
        );
        assert!(orb(a.view(), 20, 0, 20).is_err());
        assert!(
            orb(a.view().crop(1, 1, 30, 31).unwrap(), 20, 1, 20)
                .unwrap()
                .is_empty()
        );
    }
}
