//! Drawing coordinates are relative to the supplied view.
use super::require_gray;
use plimzi_core::{ImageError, ImageView, ImageViewMut};
use std::collections::BTreeSet;

type Point = (usize, usize);

/// Closed pixel-edge loops of a nonzero Gray8 mask. Outer boundaries run
/// clockwise in screen coordinates, holes counterclockwise. Diagonal contacts
/// stay separate. Corner coordinates can reach the image width and height.
pub fn contours(mask: ImageView<'_>) -> Result<Vec<Vec<Point>>, ImageError> {
    require_gray(mask)?;
    let mut edges = BTreeSet::new();
    let foreground =
        |x: usize, y: usize| mask.row(y).and_then(|r| r.get(x)).is_some_and(|&v| v != 0);
    for y in 0..mask.height() {
        for x in 0..mask.width() {
            if !foreground(x, y) {
                continue;
            }
            if !foreground(x, y.wrapping_sub(1)) {
                edges.insert(((x, y), 0u8));
            }
            if !foreground(x + 1, y) {
                edges.insert(((x + 1, y), 1));
            }
            if !foreground(x, y + 1) {
                edges.insert(((x + 1, y + 1), 2));
            }
            if !foreground(x.wrapping_sub(1), y) {
                edges.insert(((x, y + 1), 3));
            }
        }
    }
    let mut loops = Vec::new();
    while let Some((origin, mut dir)) = edges.pop_first() {
        let mut path = vec![origin];
        let (mut x, mut y) = origin;
        loop {
            match dir {
                0 => x += 1,
                1 => y += 1,
                2 => x -= 1,
                _ => y -= 1,
            }
            path.push((x, y));
            if (x, y) == origin {
                break;
            }
            // Turn right at vertices shared by diagonal foreground pixels.
            dir = [(dir + 1) % 4, dir, (dir + 3) % 4]
                .into_iter()
                .find(|&d| edges.remove(&((x, y), d)))
                .ok_or(ImageError::InvalidParameter)?;
        }
        loops.push(path);
    }
    Ok(loops)
}

fn paint(image: &mut ImageViewMut<'_>, (x, y): Point, color: &[u8]) {
    let i = x * color.len();
    image.row_mut(y).unwrap()[i..i + color.len()].copy_from_slice(color);
}

/// Draws a one-pixel Bresenham segment, including both endpoints.
/// Rejects off-image endpoints and mismatched channel counts before writing.
pub fn line(
    mut image: ImageViewMut<'_>,
    start: Point,
    end: Point,
    color: &[u8],
) -> Result<(), ImageError> {
    let view = image.view();
    if color.len() != view.format().channels() {
        return Err(ImageError::ShapeMismatch);
    }
    if [start, end]
        .iter()
        .any(|&(x, y)| x >= view.width() || y >= view.height())
    {
        return Err(ImageError::OutOfBounds);
    }
    let (mut x, mut y) = start;
    let dx = x.abs_diff(end.0) as i128;
    let dy = -(y.abs_diff(end.1) as i128);
    let mut error = dx + dy;
    loop {
        paint(&mut image, (x, y), color);
        if (x, y) == end {
            break;
        }
        let twice = 2 * error;
        if twice >= dy {
            error += dy;
            if x < end.0 {
                x += 1;
            } else {
                x -= 1;
            }
        }
        if twice <= dx {
            error += dx;
            if y < end.1 {
                y += 1;
            } else {
                y -= 1;
            }
        }
    }
    Ok(())
}

/// Renders a single line with a caller-provided 8×8 bitmap font. Most
/// significant bit is leftmost. Unset bits preserve the background.
pub fn bitmap_text(
    mut image: ImageViewMut<'_>,
    (x, y): Point,
    text: &str,
    color: &[u8],
    font: impl Fn(char) -> [u8; 8],
) -> Result<(), ImageError> {
    let view = image.view();
    if color.len() != view.format().channels() {
        return Err(ImageError::ShapeMismatch);
    }
    if x > view.width()
        || y > view.height()
        || view.height() - y < 8
        || text.chars().count() > (view.width() - x) / 8
    {
        return Err(ImageError::OutOfBounds);
    }
    for (i, ch) in text.chars().enumerate() {
        for (j, bits) in font(ch).into_iter().enumerate() {
            for k in 0..8 {
                if bits & (128 >> k) != 0 {
                    paint(&mut image, (x + i * 8 + k, y + j), color);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn traces_holes_and_separates_diagonals() {
    use plimzi_core::PixelFormat;
    let mask =
        ImageView::from_bytes(3, 3, PixelFormat::Gray8, 3, &[1, 1, 1, 1, 0, 1, 1, 1, 1]).unwrap();
    let paths = contours(mask).unwrap();
    let area = |p: &Vec<Point>| {
        p.windows(2)
            .map(|e| (e[0].0 * e[1].1) as i32 - (e[0].1 * e[1].0) as i32)
            .sum::<i32>()
            / 2
    };
    assert_eq!(paths.iter().map(area).collect::<Vec<_>>(), [9, -1]);
    let mask = ImageView::from_bytes(2, 2, PixelFormat::Gray8, 2, &[1, 0, 0, 1]).unwrap();
    assert_eq!(contours(mask).unwrap().len(), 2);
}
#[test]
fn draws_on_a_padded_view_without_clipping() {
    let mut data = [0; 72];
    let mut img =
        ImageViewMut::from_bytes(8, 8, plimzi_core::PixelFormat::Gray8, 9, &mut data).unwrap();
    line(img.crop(0, 0, 8, 8).unwrap(), (7, 7), (0, 0), &[1]).unwrap();
    assert!(line(img.crop(0, 0, 8, 8).unwrap(), (0, 0), (8, 7), &[3]).is_err());
    bitmap_text(img, (0, 0), "I", &[2], |_| [0x18; 8]).unwrap();
    assert_eq!(&data[..9], [1, 0, 0, 2, 2, 0, 0, 0, 0]);
    assert_eq!(&data[63..], [0, 0, 0, 2, 2, 0, 0, 1, 0]);
}
