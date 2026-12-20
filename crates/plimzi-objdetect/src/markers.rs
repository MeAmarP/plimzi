//! Square binary markers with a black one-cell border and a caller-supplied
//! 4×4 dictionary. Codes use row-major, MSB-first white bits.
use plimzi_core::{ImageError, ImageView};
use plimzi_geometry::{Point, homography, project};
use plimzi_imgproc::{contours, threshold};

#[derive(Debug, Clone, PartialEq)]
pub struct Marker {
    /// Index into the supplied dictionary.
    pub id: usize,
    /// Clockwise from the canonical top-left corner in pixel-center coordinates.
    pub corners: [Point; 4],
    pub errors: u32,
}

/// Samples a marker with known clockwise outer corners. Uses nearest samples
/// at cell centers. Rejects damaged borders and tied dictionary rotations.
pub fn decode(
    input: ImageView<'_>,
    corners: [Point; 4],
    dictionary: &[u16],
    cutoff: u8,
    max_errors: u32,
) -> Result<Option<Marker>, ImageError> {
    if input.format() != plimzi_core::PixelFormat::Gray8 {
        return Err(ImageError::UnsupportedFormat);
    }
    if dictionary.is_empty() || max_errors > 16 {
        return Err(ImageError::InvalidParameter);
    }
    let square = [[0., 0.], [6., 0.], [6., 6.], [0., 6.]];
    let Some(h) = homography(std::array::from_fn(|i| (square[i], corners[i]))) else {
        return Ok(None);
    };
    let mut cells = [[false; 4]; 4];
    for y in 0..6 {
        for x in 0..6 {
            let Some([u, v]) = project(h, [x as f64 + 0.5, y as f64 + 0.5]) else {
                return Ok(None);
            };
            if u.round() < 0. || v.round() < 0. {
                return Ok(None);
            }
            let Some(&value) = input
                .row(v.round() as usize)
                .and_then(|row| row.get(u.round() as usize))
            else {
                return Ok(None);
            };
            if x == 0 || y == 0 || x == 5 || y == 5 {
                if value > cutoff {
                    return Ok(None);
                }
            } else {
                cells[y - 1][x - 1] = value > cutoff;
            }
        }
    }
    let mut best = None;
    let mut distance = max_errors + 1;
    let mut ordered = corners;
    for _ in 0..4 {
        let bits = cells
            .iter()
            .flatten()
            .fold(0u16, |v, &b| (v << 1) | u16::from(b));
        for (id, code) in dictionary.iter().enumerate() {
            let errors = (bits ^ code).count_ones();
            match errors.cmp(&distance) {
                std::cmp::Ordering::Less => {
                    distance = errors;
                    best = Some(Marker {
                        id,
                        corners: ordered,
                        errors,
                    });
                }
                std::cmp::Ordering::Equal => {
                    best = None;
                }
                std::cmp::Ordering::Greater => {}
            }
        }
        cells = std::array::from_fn(|y| std::array::from_fn(|x| cells[x][3 - y]));
        ordered.rotate_left(1);
    }
    Ok(best)
}

/// Locates separated, roughly axis-aligned markers via dark contours and
/// diagonal extrema. Use [decode] directly for externally detected quads.
pub fn detect(
    input: ImageView<'_>,
    dictionary: &[u16],
    cutoff: u8,
    max_errors: u32,
) -> Result<Vec<Marker>, ImageError> {
    if dictionary.is_empty() || max_errors > 16 {
        return Err(ImageError::InvalidParameter);
    }
    let mut mask = threshold(input, cutoff)?;
    for b in mask.as_bytes_mut() {
        *b = !*b;
    }
    let mut result = Vec::new();
    for path in contours(mask.view())? {
        if path.len() < 25 {
            continue;
        }
        let area: f64 = path
            .windows(2)
            .map(|p| p[0].0 as f64 * p[1].1 as f64 - p[0].1 as f64 * p[1].0 as f64)
            .sum();
        if area <= 0. {
            continue;
        }
        let corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)].map(|(a, b)| {
            let &(x, y) = path
                .iter()
                .max_by_key(|&&(x, y)| x as i128 * a + y as i128 * b)
                .unwrap();
            [x as f64 - 0.5, y as f64 - 0.5]
        });
        if let Some(marker) = decode(input, corners, dictionary, cutoff, max_errors)? {
            result.push(marker);
        }
    }
    Ok(result)
}

#[test]
fn recognizes_rotated_marker_and_rejects_ambiguity() {
    use plimzi_core::{Image, PixelFormat};
    let mut image = Image::from_vec(32, 32, PixelFormat::Gray8, vec![255; 1024]).unwrap();
    let code = 0x8e61u16;
    for y in 0..24 {
        for x in 0..24 {
            let (i, j) = (x / 4, y / 4);
            let white = (1..=4).contains(&i)
                && (1..=4).contains(&j)
                && code & (1 << (15 - ((j - 1) * 4 + i - 1))) != 0;
            image.as_bytes_mut()[(x + 4) * 32 + (27 - y)] = if white { 255 } else { 0 };
        }
    }
    let found = detect(image.view(), &[0x1111, code], 127, 0).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].id, 1);
    assert_eq!(found[0].corners[0], [27.5, 3.5]);
    assert!(
        detect(image.view(), &[code, code], 127, 0)
            .unwrap()
            .is_empty()
    );
    image.as_bytes_mut()[10 * 32 + 22] ^= 255;
    assert_eq!(
        decode(image.view(), found[0].corners, &[code], 127, 1)
            .unwrap()
            .unwrap()
            .errors,
        1
    );
}
