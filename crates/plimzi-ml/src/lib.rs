//! Classical estimators for fixed-size feature vectors.
#![forbid(unsafe_code)]
use plimzi_core::{ImageError, numeric::Matrix};

fn finite<const D: usize>(v: &[f64; D]) -> bool {
    D != 0 && v.iter().all(|x| x.is_finite())
}

fn distance<const D: usize>(a: &[f64; D], b: &[f64; D]) -> Result<f64, ImageError> {
    let d = a.iter().zip(b).fold(0f64, |d, (x, y)| d.hypot(x - y));
    if d.is_finite() {
        Ok(d)
    } else {
        Err(ImageError::InvalidParameter)
    }
}

/// Euclidean k-nearest classification. Equal distances retain input order.
/// Tied vote counts favor the smallest numeric label.
pub struct Knn<const D: usize> {
    samples: Vec<([f64; D], u32)>,
    k: usize,
}

impl<const D: usize> Knn<D> {
    pub fn fit(samples: Vec<([f64; D], u32)>, k: usize) -> Result<Self, ImageError> {
        if k == 0 || k > samples.len() || samples.iter().any(|(p, _)| !finite(p)) {
            return Err(ImageError::InvalidParameter);
        }
        Ok(Self { samples, k })
    }
    pub fn predict(&self, input: &[f64; D]) -> Result<u32, ImageError> {
        let mut neighbors = self
            .samples
            .iter()
            .map(|(p, label)| Ok((distance(p, input)?, *label)))
            .collect::<Result<Vec<_>, ImageError>>()?;
        neighbors.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut votes = std::collections::BTreeMap::new();
        for &(_, label) in &neighbors[..self.k] {
            *votes.entry(label).or_insert(0usize) += 1;
        }
        votes
            .into_iter()
            .max_by_key(|&(label, count)| (count, std::cmp::Reverse(label)))
            .map(|(label, _)| label)
            .ok_or(ImageError::InvalidParameter)
    }
}

/// Lloyd's algorithm with caller-selected initial centers, exact convergence
/// or a hard iteration cap. Empty clusters keep their previous center.
pub fn kmeans<const D: usize>(
    points: &[[f64; D]],
    mut centers: Vec<[f64; D]>,
    iterations: usize,
) -> Result<Vec<[f64; D]>, ImageError> {
    if iterations == 0
        || centers.is_empty()
        || points.len() < centers.len()
        || !points.iter().chain(&centers).all(finite)
    {
        return Err(ImageError::InvalidParameter);
    }
    for _ in 0..iterations {
        let mut next = vec![[0.; D]; centers.len()];
        let mut counts = vec![0usize; centers.len()];
        for point in points {
            let mut best = (f64::INFINITY, 0);
            for (i, c) in centers.iter().enumerate() {
                let d = distance(point, c)?;
                if d < best.0 {
                    best = (d, i);
                }
            }
            let k = best.1;
            counts[k] += 1;
            for (v, x) in next[k].iter_mut().zip(point) {
                *v += (x - *v) / counts[k] as f64;
            }
            if !finite(&next[k]) {
                return Err(ImageError::InvalidParameter);
            }
        }
        for (i, &n) in counts.iter().enumerate() {
            if n == 0 {
                next[i] = centers[i];
            }
        }
        if next == centers {
            break;
        }
        centers = next;
    }
    Ok(centers)
}

/// Solves ridge regression through normal equations for small well-scaled
/// problems. All columns are regularized. Supply an explicit intercept column if needed.
pub fn ridge<const D: usize>(
    samples: &[([f64; D], f64)],
    lambda: f64,
) -> Result<[f64; D], ImageError> {
    if !lambda.is_finite() || lambda < 0. || samples.is_empty() {
        return Err(ImageError::InvalidParameter);
    }
    let mut a = [[0.; D]; D];
    let mut b = [0.; D];
    for (i, row) in a.iter_mut().enumerate() {
        row[i] = lambda;
        for (x, y) in samples {
            b[i] += x[i] * y;
            for (v, &z) in row.iter_mut().zip(x) {
                *v += x[i] * z;
            }
        }
    }
    Matrix(a).solve(b).ok_or(ImageError::InvalidParameter)
}

#[test]
fn separates_clusters_and_breaks_ties() {
    let data = [[0.], [2.], [10.], [12.]];
    assert_eq!(kmeans(&data, vec![[0.], [12.]], 10).unwrap(), [[1.], [11.]]);
    let classifier = Knn::fit(vec![([0.], 3), ([2.], 3), ([10.], 1), ([12.], 1)], 2).unwrap();
    assert_eq!(classifier.predict(&[1.]), Ok(3));
    assert_eq!(classifier.predict(&[6.]), Ok(1));
    assert!(classifier.predict(&[f64::NAN]).is_err());
    assert!(Knn::<1>::fit(vec![], 1).is_err());
}
#[test]
fn fits_known_line_and_regularizes_singular_samples() {
    let data = [([0., 1.], 1.), ([1., 1.], 3.), ([2., 1.], 5.)];
    let [m, b] = ridge(&data, 0.).unwrap();
    assert!((m - 2.).hypot(b - 1.) < 1e-12);
    assert!(ridge(&data[..1], 0.).is_err());
    assert_eq!(ridge(&data[..1], 1.).unwrap(), [0., 0.5]);
}
