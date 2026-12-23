use plimzi_core::{ImageError, ImageView, PixelFormat};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flow {
    pub dx: isize,
    pub dy: isize,
    /// Sum of absolute differences over the matching window.
    pub cost: u128,
}

/// Exhaustive integer block flow on Gray8 using a summed-area table for
/// each displacement. The packed output is None where the source window
/// crosses an edge. Ties prefer shorter Manhattan motion, then (dy,dx).
/// Runtime is O(width × height × (2 × search + 1)²).
pub fn dense_flow(
    first: ImageView<'_>,
    next: ImageView<'_>,
    radius: usize,
    search: usize,
) -> Result<Vec<Option<Flow>>, ImageError> {
    let (w, h) = (first.width(), first.height());
    if first.format() != PixelFormat::Gray8 || next.format() != PixelFormat::Gray8 {
        return Err(ImageError::UnsupportedFormat);
    }
    if (next.width(), next.height()) != (w, h) {
        return Err(ImageError::ShapeMismatch);
    }
    if radius > (w.min(h) - 1) / 2 || search >= w.max(h) {
        return Err(ImageError::InvalidParameter);
    }
    let stride = w + 1;
    let size = stride
        .checked_mul(h + 1)
        .ok_or(ImageError::LayoutOverflow)?;
    let mut sums = Vec::new();
    sums.try_reserve_exact(size)
        .map_err(|_| ImageError::AllocationFailed)?;
    sums.resize(size, 0u128);
    let mut output: Vec<Option<Flow>> = Vec::new();
    output
        .try_reserve_exact(w * h)
        .map_err(|_| ImageError::AllocationFailed)?;
    output.resize(w * h, None);
    let max_x = search.min(w - 1 - 2 * radius) as isize;
    let max_y = search.min(h - 1 - 2 * radius) as isize;
    for dy in -max_y..=max_y {
        for dx in -max_x..=max_x {
            let y0 = dy.min(0).unsigned_abs();
            let y1 = h - dy.max(0) as usize;
            let x0 = dx.min(0).unsigned_abs();
            let x1 = w - dx.max(0) as usize;
            sums[y0 * stride + x0..=y0 * stride + x1].fill(0);
            for y in y0..y1 {
                let a = first.row(y).unwrap();
                let b = next.row(y.wrapping_add_signed(dy)).unwrap();
                let mut row_sum = 0u128;
                let offset = (y + 1) * stride;
                sums[offset + x0] = 0;
                for x in x0..x1 {
                    row_sum += u128::from(a[x].abs_diff(b[x.wrapping_add_signed(dx)]));
                    sums[offset + x + 1] = sums[y * stride + x + 1] + row_sum;
                }
            }
            let rank = |v: Flow| {
                (
                    v.cost,
                    v.dx.unsigned_abs() + v.dy.unsigned_abs(),
                    v.dy,
                    v.dx,
                )
            };
            for y in y0 + radius..y1 - radius {
                let top = (y - radius) * stride;
                let bottom = (y + radius + 1) * stride;
                for x in x0 + radius..x1 - radius {
                    let l = x - radius;
                    let r = x + radius + 1;
                    let cost =
                        (sums[bottom + r] - sums[bottom + l]) - (sums[top + r] - sums[top + l]);
                    let candidate = Flow { dx, dy, cost };
                    let best = &mut output[y * w + x];
                    if best.is_none_or(|v| rank(candidate) < rank(v)) {
                        *best = Some(candidate);
                    }
                }
            }
        }
    }
    Ok(output)
}

#[test]
fn reconstructs_translation_in_both_directions() {
    let input: Vec<u8> = (0..48).map(|i| ((i * 73 + i * i) % 251) as u8).collect();
    let view = ImageView::from_bytes(7, 6, PixelFormat::Gray8, 8, &input).unwrap();
    let a = view.crop(0, 1, 6, 5).unwrap();
    let b = view.crop(1, 0, 6, 5).unwrap();
    let forward = dense_flow(a, b, 1, 2).unwrap();
    let backward = dense_flow(b, a, 1, 2).unwrap();
    for y in 1..3 {
        for x in 2..5 {
            assert_eq!(
                forward[y * 6 + x],
                Some(Flow {
                    dx: -1,
                    dy: 1,
                    cost: 0
                })
            );
            assert_eq!(
                backward[(y + 1) * 6 + x - 1],
                Some(Flow {
                    dx: 1,
                    dy: -1,
                    cost: 0
                })
            );
        }
    }
    assert_eq!(forward[0], None);
    assert!(dense_flow(a, b, usize::MAX, 1).is_err());
}

#[test]
fn flat_input_prefers_stationary_matches() {
    let frame = ImageView::from_bytes(4, 3, PixelFormat::Gray8, 4, &[9; 12]).unwrap();
    assert_eq!(
        dense_flow(frame, frame, 0, 3).unwrap(),
        [Some(Flow {
            dx: 0,
            dy: 0,
            cost: 0
        }); 12]
    );
}
