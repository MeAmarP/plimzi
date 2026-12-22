//! Flat grayscale morphology and reconstruction on Gray8 images.
use crate::{Connectivity, filled, require_gray};
use plimzi_core::{Image, ImageError, ImageView};
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy)]
pub enum Operation {
    Erode,
    Dilate,
    Open,
    Close,
    Gradient,
    WhiteTopHat,
    BlackTopHat,
    InnerBoundary,
}

/// Offsets relative to the origin. Every element must include (0, 0).
pub struct Element(Vec<(isize, isize)>);
impl Element {
    pub fn new(offsets: Vec<(isize, isize)>) -> Result<Self, ImageError> {
        if !offsets.contains(&(0, 0))
            || offsets
                .iter()
                .any(|&(x, y)| x == isize::MIN || y == isize::MIN)
        {
            return Err(ImageError::InvalidParameter);
        }
        Ok(Self(offsets))
    }

    /// Build a centered footprint of radius 0–256.
    pub fn disk(radius: usize) -> Result<Self, ImageError> {
        if radius > 256 {
            return Err(ImageError::InvalidParameter);
        }
        let r = radius as isize;
        let mut offsets = Vec::new();
        for y in -r..=r {
            for x in -r..=r {
                if x * x + y * y <= r * r {
                    offsets.push((x, y));
                }
            }
        }
        Ok(Self(offsets))
    }

    fn extrema(&self, input: ImageView<'_>, dilate: bool) -> Result<Image, ImageError> {
        let (w, h) = (input.width(), input.height());
        let mut out = Image::zeros(w, h, input.format())?;
        for (i, p) in out.as_bytes_mut().iter_mut().enumerate() {
            let mut best = if dilate { 0 } else { 255 };
            for &(dx, dy) in &self.0 {
                let x = (i % w).wrapping_add_signed(if dilate { -dx } else { dx });
                let y = (i / w).wrapping_add_signed(if dilate { -dy } else { dy });
                if x < w && y < h {
                    let v = input.row(y).unwrap()[x];
                    best = if dilate { best.max(v) } else { best.min(v) };
                }
            }
            *p = best;
        }
        Ok(out)
    }

    /// Ignore out-of-image samples. Erosion samples at p + offset and
    /// dilation at p − offset, including for asymmetric footprints.
    pub fn apply(&self, input: ImageView<'_>, op: Operation) -> Result<Image, ImageError> {
        use Operation::*;
        require_gray(input)?;
        let extreme = |d| self.extrema(input, d);
        let open = || self.extrema(extreme(false)?.view(), true);
        let close = || self.extrema(extreme(true)?.view(), false);
        let diff = |a: ImageView<'_>, b: ImageView<'_>| -> Result<Image, ImageError> {
            let mut out = Image::zeros(a.width(), a.height(), a.format())?;
            for (y, row) in out.as_bytes_mut().chunks_exact_mut(a.width()).enumerate() {
                for ((dst, &l), &r) in row.iter_mut().zip(a.row(y).unwrap()).zip(b.row(y).unwrap())
                {
                    *dst = l - r;
                }
            }
            Ok(out)
        };
        match op {
            Erode => extreme(false),
            Dilate => extreme(true),
            Open => open(),
            Close => close(),
            Gradient => diff(extreme(true)?.view(), extreme(false)?.view()),
            WhiteTopHat => diff(input, open()?.view()),
            BlackTopHat => diff(close()?.view(), input),
            InnerBoundary => diff(input, extreme(false)?.view()),
        }
    }
}

/// Match a ternary 3×3 template in row-major order. 1 requires nonzero,
/// −1 requires zero and 0 ignores the pixel. Outside is background.
pub fn hit_or_miss(input: ImageView<'_>, template: [i8; 9]) -> Result<Image, ImageError> {
    require_gray(input)?;
    if template.iter().any(|&v| !(-1..=1).contains(&v)) {
        return Err(ImageError::InvalidParameter);
    }
    let w = input.width();
    let mut out = Image::zeros(w, input.height(), input.format())?;
    for (i, v) in out.as_bytes_mut().iter_mut().enumerate() {
        let hit = template.iter().enumerate().all(|(j, &t)| {
            let x = (i % w).wrapping_add_signed((j % 3) as isize - 1);
            let y = (i / w).wrapping_add_signed((j / 3) as isize - 1);
            t == 0
                || (t > 0)
                    == input
                        .row(y)
                        .and_then(|row| row.get(x))
                        .is_some_and(|&p| p != 0)
        });
        *v = 255 * u8::from(hit);
    }
    Ok(out)
}

pub(crate) fn neighbors(
    i: usize,
    w: usize,
    h: usize,
    conn: Connectivity,
) -> impl Iterator<Item = usize> {
    let (x, y) = (i % w, i / w);
    (y.saturating_sub(1)..=(y + 1).min(h - 1)).flat_map(move |v| {
        (x.saturating_sub(1)..=(x + 1).min(w - 1)).filter_map(move |u| {
            ((u, v) != (x, y) && (conn == Connectivity::Eight || x == u || y == v))
                .then_some(v * w + u)
        })
    })
}

/// Geodesic dilation to convergence. Each marker value must be at most
/// the corresponding mask value. At most one queued entry per pixel.
pub fn reconstruct(
    marker: ImageView<'_>,
    mask: ImageView<'_>,
    conn: Connectivity,
) -> Result<Image, ImageError> {
    require_gray(marker)?;
    require_gray(mask)?;
    let (w, h) = (marker.width(), marker.height());
    if (w, h) != (mask.width(), mask.height()) {
        return Err(ImageError::ShapeMismatch);
    }
    let mut out = Image::zeros(w, h, marker.format())?;
    out.view_mut().copy_from(marker)?;
    let data = out.as_bytes_mut();
    let mut queued = filled(w * h, false)?;
    let mut queue = VecDeque::new();
    queue
        .try_reserve(w * h)
        .map_err(|_| ImageError::AllocationFailed)?;
    for (i, &p) in data.iter().enumerate() {
        if p > mask.row(i / w).unwrap()[i % w] {
            return Err(ImageError::InvalidParameter);
        }
        if p > 0 {
            queue.push_back(i);
            queued[i] = true;
        }
    }
    while let Some(i) = queue.pop_front() {
        queued[i] = false;
        for j in neighbors(i, w, h, conn) {
            let v = data[i].min(mask.row(j / w).unwrap()[j % w]);
            if v > data[j] {
                data[j] = v;
                if !queued[j] {
                    queue.push_back(j);
                    queued[j] = true;
                }
            }
        }
    }
    Ok(out)
}

/// Fill grayscale valleys isolated from the border. For binary masks this
/// fills enclosed holes. Connectivity describes the background.
pub fn fill_holes(input: ImageView<'_>, conn: Connectivity) -> Result<Image, ImageError> {
    let mask = crate::intensity::Transform::Negative.apply(input)?;
    let (w, h) = (input.width(), input.height());
    let mut seed = Image::zeros(w, h, input.format())?;
    for (i, v) in seed.as_bytes_mut().iter_mut().enumerate() {
        if i < w || i >= w * (h - 1) || i % w == 0 || i % w == w - 1 {
            *v = mask.as_bytes()[i];
        }
    }
    crate::intensity::Transform::Negative.apply(reconstruct(seed.view(), mask.view(), conn)?.view())
}

#[cfg(test)]
mod tests {
    use super::*;
    use Operation::*;
    use plimzi_core::PixelFormat::Gray8;
    #[test]
    fn asymmetric_opening_is_idempotent_and_removes_isolated_peaks() {
        let v = ImageView::from_bytes(6, 1, Gray8, 6, &[0, 8, 8, 0, 7, 0]).unwrap();
        let k = Element::new(vec![(0, 0), (1, 0)]).unwrap();
        let opened = k.apply(v, Open).unwrap();
        assert_eq!(opened.as_bytes(), [0, 8, 8, 0, 0, 0]);
        assert_eq!(k.apply(opened.view(), Open).unwrap(), opened);
        assert_eq!(
            k.apply(v, WhiteTopHat).unwrap().as_bytes(),
            [0, 0, 0, 0, 7, 0]
        );
        assert_eq!(k.apply(v, Dilate).unwrap().as_bytes(), [0, 8, 8, 8, 7, 7]);
        assert!(Element::new(vec![(1, 0)]).is_err());
    }
    #[test]
    fn respects_diagonal_escape_and_mask_barriers() {
        let v = ImageView::from_bytes(3, 3, Gray8, 3, &[0, 9, 9, 9, 0, 9, 9, 9, 9]).unwrap();
        assert_eq!(fill_holes(v, Connectivity::Four).unwrap().as_bytes()[4], 9);
        assert_eq!(fill_holes(v, Connectivity::Eight).unwrap().as_bytes()[4], 0);
        assert_eq!(
            hit_or_miss(v, [0, 1, 0, 1, -1, 1, 0, 1, 0])
                .unwrap()
                .as_bytes()[4],
            255
        );
        let m = ImageView::from_bytes(4, 1, Gray8, 4, &[9, 0, 0, 0]).unwrap();
        let b = ImageView::from_bytes(4, 1, Gray8, 4, &[9, 3, 8, 7]).unwrap();
        assert_eq!(
            reconstruct(m, b, Connectivity::Four).unwrap().as_bytes(),
            [9, 3, 3, 3]
        );
        assert!(reconstruct(b, m, Connectivity::Four).is_err());
    }
}

/// Non-flat Gray8 morphology using (dx, dy, height) triples including
/// (0, 0, 0). Erosion subtracts heights and dilation adds them at reflected
/// offsets. Ignore out-of-frame samples and clip only the final result.
pub fn nonflat(
    input: ImageView<'_>,
    kernel: &[(isize, isize, i16)],
    op: Operation,
) -> Result<Image, ImageError> {
    use Operation::*;
    require_gray(input)?;
    if !kernel.contains(&(0, 0, 0))
        || kernel
            .iter()
            .any(|&(x, y, _)| x == isize::MIN || y == isize::MIN)
    {
        return Err(ImageError::InvalidParameter);
    }
    let (w, h) = (input.width(), input.height());
    let mut src = filled(w * h, 0i32)?;
    for (i, p) in src.iter_mut().enumerate() {
        *p = i32::from(input.row(i / w).unwrap()[i % w]);
    }
    let pass = |v: &[i32], dilate: bool| -> Result<Vec<i32>, ImageError> {
        let mut dst = filled(w * h, 0)?;
        for (i, p) in dst.iter_mut().enumerate() {
            *p = v[i];
            for &(dx, dy, z) in kernel {
                let x = (i % w).wrapping_add_signed(if dilate { -dx } else { dx });
                let y = (i / w).wrapping_add_signed(if dilate { -dy } else { dy });
                if x < w && y < h {
                    let a = v[y * w + x];
                    *p = if dilate {
                        (*p).max(a + i32::from(z))
                    } else {
                        (*p).min(a - i32::from(z))
                    };
                }
            }
        }
        Ok(dst)
    };
    let subtract = |mut a: Vec<i32>, b: &[i32]| {
        for (p, q) in a.iter_mut().zip(b) {
            *p -= q;
        }
        a
    };
    let values = match op {
        Erode => pass(&src, false)?,
        Dilate => pass(&src, true)?,
        Gradient => subtract(pass(&src, true)?, &pass(&src, false)?),
        InnerBoundary => {
            let lo = pass(&src, false)?;
            subtract(src, &lo)
        }
        Open | WhiteTopHat => {
            let opened = pass(&pass(&src, false)?, true)?;
            if matches!(op, Open) {
                opened
            } else {
                subtract(src, &opened)
            }
        }
        Close | BlackTopHat => {
            let closed = pass(&pass(&src, true)?, false)?;
            if matches!(op, Close) {
                closed
            } else {
                subtract(closed, &src)
            }
        }
    };
    let mut out = Image::zeros(w, h, input.format())?;
    for (p, v) in out.as_bytes_mut().iter_mut().zip(values) {
        *p = v.clamp(0, 255) as u8;
    }
    Ok(out)
}

#[test]
fn nonflat_preserves_signed_intermediates_and_reflects_offsets() {
    use Operation::*;
    let v = ImageView::from_bytes(3, 1, plimzi_core::PixelFormat::Gray8, 3, &[30, 5, 40]).unwrap();
    let k = [(0, 0, 0), (1, 0, 20)];
    assert_eq!(nonflat(v, &k, Dilate).unwrap().as_bytes(), [30, 50, 40]);
    assert_eq!(nonflat(v, &k, Erode).unwrap().as_bytes(), [0, 5, 40]);
    assert_eq!(nonflat(v, &k, Open).unwrap().as_bytes(), [0, 5, 40]);
    assert!(nonflat(v, &[], Open).is_err());
    for op in [
        Erode,
        Dilate,
        Open,
        Close,
        Gradient,
        InnerBoundary,
        WhiteTopHat,
        BlackTopHat,
    ] {
        let el = Element::new(vec![(0, 0), (1, 0)]).unwrap();
        assert_eq!(
            nonflat(v, &[(0, 0, 0), (1, 0, 0)], op).unwrap(),
            el.apply(v, op).unwrap()
        );
    }
}
