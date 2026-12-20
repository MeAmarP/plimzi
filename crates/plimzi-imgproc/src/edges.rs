use super::{filled, require_gray};
use plimzi_core::{Image, ImageError, ImageView, PixelFormat};

/// Signed (dx, dy) 3×3 Sobel derivatives, packed in raster order.
/// Positive directions are right and down. Borders replicate the edge.
pub fn sobel(input: ImageView<'_>) -> Result<Vec<(i16, i16)>, ImageError> {
    require_gray(input)?;
    let (w, h) = (input.width(), input.height());
    let mut gradients = filled(w * h, (0, 0))?;
    for y in 0..h {
        let [a, b, c] = [y.saturating_sub(1), y, (y + 1).min(h - 1)].map(|i| input.row(i).unwrap());
        for x in 0..w {
            let l = x.saturating_sub(1);
            let r = (x + 1).min(w - 1);
            let diff = |p: u8, q: u8| i16::from(p) - i16::from(q);
            let dx = diff(a[r], a[l]) + 2 * diff(b[r], b[l]) + diff(c[r], c[l]);
            let dy = diff(c[l], a[l]) + 2 * diff(c[x], a[x]) + diff(c[r], a[r]);
            gradients[y * w + x] = (dx, dy);
        }
    }
    Ok(gradients)
}

/// Canny edges with L1 Sobel magnitude, four suppression directions and
/// eight-connected hysteresis. Thresholds are exclusive. Smooth beforehand
/// if needed. Missing neighbors have zero magnitude.
pub fn canny(input: ImageView<'_>, low: u16, high: u16) -> Result<Image, ImageError> {
    if low > high {
        return Err(ImageError::InvalidParameter);
    }
    let gradients = sobel(input)?;
    let (w, h) = (input.width(), input.height());
    let mut out = Image::zeros(w, h, PixelFormat::Gray8)?;
    let pixels = out.as_bytes_mut();
    let mut stack = Vec::new();
    let magnitude = |(dx, dy): (i16, i16)| dx.unsigned_abs() + dy.unsigned_abs();
    for (i, &(dx, dy)) in gradients.iter().enumerate() {
        let m = magnitude((dx, dy));
        if m <= low {
            continue;
        }
        let (x, y) = (i % w, i / w);
        let (ax, ay) = (i32::from(dx).abs(), i32::from(dy).abs());
        // tan(22.5 degrees) in fixed point.
        let (sx, sy) = if ay * 32768 < ax * 13573 {
            (1, 0)
        } else if ax * 32768 < ay * 13573 {
            (0, 1)
        } else if (dx < 0) == (dy < 0) {
            (1, 1)
        } else {
            (-1, 1)
        };
        let sample = |u: isize, v: isize| {
            let nx = x.wrapping_add_signed(u);
            let ny = y.wrapping_add_signed(v);
            if nx < w && ny < h {
                magnitude(gradients[ny * w + nx])
            } else {
                0
            }
        };
        if m > sample(-sx, -sy) && m >= sample(sx, sy) {
            if m > high {
                pixels[i] = 255;
                stack
                    .try_reserve(1)
                    .map_err(|_| ImageError::AllocationFailed)?;
                stack.push(i);
            } else {
                pixels[i] = 1;
            }
        }
    }
    while let Some(i) = stack.pop() {
        let (x, y) = (i % w, i / w);
        for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
            for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                let n = ny * w + nx;
                if pixels[n] == 1 {
                    pixels[n] = 255;
                    stack
                        .try_reserve(1)
                        .map_err(|_| ImageError::AllocationFailed)?;
                    stack.push(n);
                }
            }
        }
    }
    for v in pixels {
        if *v == 1 {
            *v = 0;
        }
    }
    Ok(out)
}

#[test]
fn steps_produce_signed_gradients_and_single_pixel_edges() {
    let src = ImageView::from_bytes(
        4,
        2,
        PixelFormat::Gray8,
        5,
        &[255, 255, 0, 0, 88, 255, 255, 0, 0],
    )
    .unwrap();
    assert_eq!(sobel(src).unwrap()[1], (-1020, 0));
    assert_eq!(
        canny(src, 50, 500).unwrap().as_bytes(),
        [0, 255, 0, 0, 0, 255, 0, 0]
    );
    assert_eq!(canny(src, 10, 1020).unwrap().as_bytes(), [0; 8]);
    assert_eq!(canny(src, 51, 50), Err(ImageError::InvalidParameter));
    assert_eq!(
        canny(src.crop(0, 0, 1, 1).unwrap(), 0, 0)
            .unwrap()
            .as_bytes(),
        [0]
    );
}
