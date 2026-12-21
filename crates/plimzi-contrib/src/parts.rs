//! Single-scale star-structured deformable part models over HOG blocks.
use crate::hog;
use plimzi_core::{ImageError, ImageView};

/// A one-block linear filter. Anchor offsets and search radius are in cells.
/// The deformation cost is penalty times squared distance from the anchor.
#[derive(Clone, Copy)]
pub struct Part {
    pub filter: [f32; 36],
    pub anchor: [i16; 2],
    pub radius: u8,
    pub penalty: f32,
}

#[derive(Debug, PartialEq)]
pub struct Placement {
    /// Top left pixel of the root's 2×2-cell HOG block.
    pub root: [usize; 2],
    /// Top left pixels of the part blocks in model order.
    pub parts: Vec<[usize; 2]>,
    pub score: f64,
}

/// Maximize root response plus independently optimized part responses.
/// Only complete blocks are eligible. Returns None if no feasible placement
/// reaches the threshold. Ties prefer the first row-major location.
pub fn locate(
    input: ImageView<'_>,
    cell: usize,
    root: &[f32; 36],
    parts: &[Part],
    threshold: f64,
) -> Result<Option<Placement>, ImageError> {
    let valid = |w: &[f32; 36]| w.iter().all(|x| x.is_finite());
    if !threshold.is_finite()
        || !valid(root)
        || parts.is_empty()
        || parts
            .iter()
            .any(|p| !valid(&p.filter) || !p.penalty.is_finite() || p.penalty < 0.)
    {
        return Err(ImageError::InvalidParameter);
    }
    let features = hog(input, cell)?;
    let (w, h) = (input.width() / cell - 1, input.height() / cell - 1);
    let response = |x: usize, y: usize, filter: &[f32; 36]| {
        let i = (y * w + x) * 36;
        features[i..i + 36]
            .iter()
            .zip(filter)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum::<f64>()
    };
    let mut best: Option<Placement> = None;
    let mut positions = Vec::new();
    positions
        .try_reserve_exact(parts.len())
        .map_err(|_| ImageError::AllocationFailed)?;
    for y in 0..h {
        'roots: for x in 0..w {
            let mut score = response(x, y, root);
            positions.clear();
            for part in parts {
                let ax = x as i64 + i64::from(part.anchor[0]);
                let ay = y as i64 + i64::from(part.anchor[1]);
                let r = i64::from(part.radius);
                let mut peak = f64::NEG_INFINITY;
                let mut position = [0; 2];
                for j in (ay - r).max(0)..=(ay + r).min(h as i64 - 1) {
                    for i in (ax - r).max(0)..=(ax + r).min(w as i64 - 1) {
                        let cost =
                            ((i - ax).pow(2) + (j - ay).pow(2)) as f64 * f64::from(part.penalty);
                        let value = response(i as usize, j as usize, &part.filter) - cost;
                        if value > peak {
                            peak = value;
                            position = [i as usize * cell, j as usize * cell];
                        }
                    }
                }
                if !peak.is_finite() {
                    continue 'roots;
                }
                score += peak;
                positions.push(position);
            }
            if score >= threshold && best.as_ref().is_none_or(|p| score > p.score) {
                best = Some(Placement {
                    root: [x * cell, y * cell],
                    parts: positions.clone(),
                    score,
                });
            }
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::PixelFormat;

    #[test]
    fn part_can_move_onto_an_edge_when_deformation_is_cheap() {
        let row = [0, 0, 0, 0, 0, 0, 0, 255];
        let bytes = row.repeat(4);
        let input = ImageView::from_bytes(8, 4, PixelFormat::Gray8, 8, &bytes).unwrap();
        let mut filter = [0.; 36];
        filter[9] = 1.;
        filter[27] = 1.;
        let mut part = Part {
            filter,
            anchor: [1, 0],
            radius: 1,
            penalty: 0.,
        };
        let root = [0.; 36];
        let fit = locate(input, 2, &root, &[part], 1.).unwrap().unwrap();
        assert_eq!((fit.root, fit.parts), ([0, 0], vec![[4, 0]]));
        part.penalty = 2.;
        assert_eq!(
            locate(input, 2, &root, &[part], 1.).unwrap().unwrap().root,
            [2, 0]
        );
        part.anchor = [-4, 0];
        assert_eq!(locate(input, 2, &root, &[part], -1.).unwrap(), None);
        part.penalty = -1.;
        assert!(locate(input, 2, &root, &[part], 0.).is_err());
    }
}
