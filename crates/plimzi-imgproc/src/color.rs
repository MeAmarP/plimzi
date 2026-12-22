//! Numeric color coordinates, pseudocolor and color segmentation.
use crate::{filled, require_gray};
use plimzi_core::{Image, ImageError, ImageView, PixelFormat};
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy)]
pub enum Space {
    /// Hue in degrees `[0,360)`, saturation and value in `[0,1]`.
    Hsv,
    /// Hue in degrees `[0,360)`, saturation and arithmetic intensity in `[0,1]`.
    Hsi,
    /// Full-range BT.601 luma in `[0,1]`, signed Cb and Cr in `[−0.5,0.5]`.
    YCbCr,
    /// Cyan, magenta and yellow in `[0,1]`.
    Cmy,
}

impl Space {
    /// Convert one RGB8 triple. Achromatic samples use zero hue.
    pub fn encode(self, rgb: [u8; 3]) -> [f64; 3] {
        let [r, g, b] = rgb.map(|v| f64::from(v) / 255.);
        let high = r.max(g).max(b);
        let low = r.min(g).min(b);
        let d = high - low;
        match self {
            Self::Hsv => {
                if d == 0. {
                    return [0., 0., high];
                }
                let sector = if high == r {
                    (g - b) / d
                } else if high == g {
                    (b - r) / d + 2.
                } else {
                    (r - g) / d + 4.
                };
                [(sector * 60.).rem_euclid(360.), d / high, high]
            }
            Self::Hsi => {
                let intensity = (r + g + b) / 3.;
                if d == 0. {
                    return [0., 0., r];
                }
                let angle = (3f64.sqrt() * (g - b)).atan2(2. * r - g - b);
                [
                    angle.to_degrees().rem_euclid(360.),
                    1. - low / intensity,
                    intensity,
                ]
            }
            Self::YCbCr => {
                let y = 0.299 * r + 0.587 * g + 0.114 * b;
                [y, (b - y) / 1.772, (r - y) / 1.402]
            }
            Self::Cmy => [1. - r, 1. - g, 1. - b],
        }
    }

    /// Wrap hue, reject nonfinite coordinates and clip the result to RGB8.
    pub fn decode(self, values: [f64; 3]) -> Result<[u8; 3], ImageError> {
        if !values.iter().all(|v| v.is_finite()) {
            return Err(ImageError::InvalidParameter);
        }
        let [a, s, v] = values;
        let rgb = match self {
            Self::Hsv => {
                let h = a.rem_euclid(360.) / 60.;
                let c = v * s;
                let x = c * (1. - (h % 2. - 1.).abs());
                match h as u8 {
                    0 => [c, x, 0.],
                    1 => [x, c, 0.],
                    2 => [0., c, x],
                    3 => [0., x, c],
                    4 => [x, 0., c],
                    _ => [c, 0., x],
                }
                .map(|k| k + v - c)
            }
            Self::Hsi => {
                let h = a.rem_euclid(360.);
                let t = (h % 120.).to_radians();
                let low = v * (1. - s);
                let high = v * (1. + s * t.cos() / (PI / 3. - t).cos());
                let other = 3. * v - high - low;
                if h < 120. {
                    [high, other, low]
                } else if h < 240. {
                    [low, high, other]
                } else {
                    [other, low, high]
                }
            }
            Self::YCbCr => {
                let r = a + 1.402 * v;
                let b = a + 1.772 * s;
                [r, (a - 0.299 * r - 0.114 * b) / 0.587, b]
            }
            Self::Cmy => [1. - a, 1. - s, 1. - v],
        };
        if !rgb.iter().all(|v| v.is_finite()) {
            return Err(ImageError::InvalidParameter);
        }
        Ok(rgb.map(|x| (x * 255.).round() as u8))
    }

    /// Convert strided RGB8 input into packed floating-point triples.
    pub fn convert(self, input: ImageView<'_>) -> Result<Vec<[f64; 3]>, ImageError> {
        if input.format() != PixelFormat::Rgb8 {
            return Err(ImageError::UnsupportedFormat);
        }
        let w = input.width();
        let mut out = filled(w * input.height(), [0.; 3])?;
        for (y, row) in out.chunks_exact_mut(w).enumerate() {
            for (dst, pixel) in row.iter_mut().zip(input.row(y).unwrap().chunks_exact(3)) {
                *dst = self.encode([pixel[0], pixel[1], pixel[2]]);
            }
        }
        Ok(out)
    }
}

/// Replace each Gray8 level with one RGB8 color.
pub fn pseudocolor(input: ImageView<'_>, palette: &[[u8; 3]; 256]) -> Result<Image, ImageError> {
    require_gray(input)?;
    let mut out = Image::zeros(input.width(), input.height(), PixelFormat::Rgb8)?;
    for (y, row) in out
        .as_bytes_mut()
        .chunks_exact_mut(input.width() * 3)
        .enumerate()
    {
        for (dst, &p) in row.chunks_exact_mut(3).zip(input.row(y).unwrap()) {
            dst.copy_from_slice(&palette[p as usize]);
        }
    }
    Ok(out)
}

/// Select an inclusive HSV box. A descending hue range wraps across red.
/// Saturation and value bounds must be ordered. Hue bounds accept 0–360.
pub fn hsv_mask(input: ImageView<'_>, lo: [f64; 3], hi: [f64; 3]) -> Result<Image, ImageError> {
    if input.format() != PixelFormat::Rgb8 {
        return Err(ImageError::UnsupportedFormat);
    }
    if ![lo[0], hi[0]].iter().all(|h| (0.0..=360.).contains(h))
        || !(1..3).all(|i| (0.0..=1.0).contains(&lo[i]) && (lo[i]..=1.).contains(&hi[i]))
    {
        return Err(ImageError::InvalidParameter);
    }
    let mut out = Image::zeros(input.width(), input.height(), PixelFormat::Gray8)?;
    for (y, row) in out
        .as_bytes_mut()
        .chunks_exact_mut(input.width())
        .enumerate()
    {
        for (dst, p) in row.iter_mut().zip(input.row(y).unwrap().chunks_exact(3)) {
            let [h, s, v] = Space::Hsv.encode([p[0], p[1], p[2]]);
            let hue = if lo[0] <= hi[0] {
                (lo[0]..=hi[0]).contains(&h)
            } else {
                h >= lo[0] || h <= hi[0]
            };
            *dst =
                255 * u8::from(hue && (lo[1]..=hi[1]).contains(&s) && (lo[2]..=hi[2]).contains(&v));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn round_trips_color_cube_and_neutrals() {
        for space in [Space::Hsv, Space::Hsi, Space::YCbCr, Space::Cmy] {
            for r in (0..=255).step_by(17) {
                for g in (0..=255).step_by(17) {
                    for b in (0..=255).step_by(17) {
                        let p = [r, g, b];
                        assert_eq!(space.decode(space.encode(p)).unwrap(), p);
                    }
                }
            }
            assert!(space.decode([0., f64::NAN, 1.]).is_err());
        }
        assert_eq!(Space::Hsv.encode([0, 255, 0]), [120., 1., 1.]);
    }
    #[test]
    fn wraps_across_red_and_skips_padding() {
        let v = ImageView::from_bytes(
            2,
            2,
            PixelFormat::Rgb8,
            7,
            &[255, 0, 12, 255, 12, 0, 42, 0, 255, 0, 0, 0, 0],
        )
        .unwrap();
        let m = hsv_mask(v, [350., 0.5, 0.5], [10., 1., 1.]).unwrap();
        assert_eq!(m.as_bytes(), [255, 255, 0, 0]);
        let colors = std::array::from_fn(|i| [0, i as u8, 0]);
        assert_eq!(
            pseudocolor(m.view(), &colors).unwrap().as_bytes(),
            [0, 255, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0]
        );
    }
}
