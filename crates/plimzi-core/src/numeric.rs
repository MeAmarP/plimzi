//! Row-major numeric containers. Floating-point operations use f64.
use crate::ImageError;
pub use crate::least_squares::LeastSquares;

/// Contiguous tensor with positive extents. An empty shape represents a scalar.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor<T> {
    shape: Vec<usize>,
    data: Vec<T>,
}

fn size(shape: &[usize]) -> Result<usize, ImageError> {
    shape.iter().try_fold(1usize, |n, &s| {
        if s == 0 {
            return Err(ImageError::EmptyDimensions);
        }
        n.checked_mul(s).ok_or(ImageError::LayoutOverflow)
    })
}

impl<T> Tensor<T> {
    pub fn new(shape: Vec<usize>, data: Vec<T>) -> Result<Self, ImageError> {
        if size(&shape)? != data.len() {
            return Err(ImageError::InvalidBufferLength);
        }
        Ok(Self { shape, data })
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn data(&self) -> &[T] {
        &self.data
    }
    pub fn get(&self, index: &[usize]) -> Option<&T> {
        if self.shape.len() != index.len() {
            return None;
        }
        let mut offset = 0;
        for (&s, &i) in self.shape.iter().zip(index) {
            if i >= s {
                return None;
            }
            offset = offset * s + i;
        }
        self.data.get(offset)
    }

    /// Elementwise combination with trailing axes aligned. Missing axes
    /// and axes of length one repeat without expanding either operand.
    pub fn broadcast<U, V>(
        &self,
        other: &Tensor<U>,
        mut op: impl FnMut(&T, &U) -> V,
    ) -> Result<Tensor<V>, ImageError> {
        let mut shape = Vec::new();
        let mut left = self.shape.iter().rev();
        let mut right = other.shape.iter().rev();
        for _ in 0..self.shape.len().max(other.shape.len()) {
            let a = *left.next().unwrap_or(&1);
            let b = *right.next().unwrap_or(&1);
            if a != b && a != 1 && b != 1 {
                return Err(ImageError::ShapeMismatch);
            }
            shape.push(a.max(b));
        }
        shape.reverse();
        let len = size(&shape)?;
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| ImageError::AllocationFailed)?;
        let offset = |mut i: usize, dims: &[usize]| {
            let mut stride = 1;
            let mut pos = 0;
            for (&s, &n) in shape.iter().rev().zip(dims.iter().rev()) {
                if n > 1 {
                    pos += (i % s) * stride;
                }
                i /= s;
                stride *= n;
            }
            pos
        };
        for i in 0..len {
            data.push(op(
                &self.data[offset(i, &self.shape)],
                &other.data[offset(i, &other.shape)],
            ));
        }
        Tensor::new(shape, data)
    }
}

/// Fixed-size row-major matrix. Solvers reject nonfinite values and singular pivots.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matrix<const R: usize, const C: usize>(pub [[f64; C]; R]);

impl<const R: usize, const C: usize> Matrix<R, C> {
    pub fn multiply<const K: usize>(&self, b: &Matrix<C, K>) -> Matrix<R, K> {
        Matrix(std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..C).map(|k| self.0[i][k] * b.0[k][j]).sum())
        }))
    }
}
impl<const N: usize> Matrix<N, N> {
    /// Gaussian elimination with partial pivoting. Returns None if a pivot
    /// is below machine precision relative to the largest entry.
    pub fn solve(self, mut rhs: [f64; N]) -> Option<[f64; N]> {
        let mut a = self.0;
        if N == 0 || !a.iter().flatten().chain(&rhs).all(|v| v.is_finite()) {
            return None;
        }
        let scale = a.iter().flatten().fold(0f64, |s, v| s.max(v.abs()));
        for i in 0..N {
            let p = (i..N).max_by(|&j, &k| a[j][i].abs().total_cmp(&a[k][i].abs()))?;
            if a[p][i].abs() <= scale * f64::EPSILON {
                return None;
            }
            a.swap(i, p);
            rhs.swap(i, p);
            let pivot = a[i];
            for j in i + 1..N {
                let f = a[j][i] / pivot[i];
                for (v, &b) in a[j][i..].iter_mut().zip(&pivot[i..]) {
                    *v -= f * b;
                }
                rhs[j] -= f * rhs[i];
            }
        }
        for i in (0..N).rev() {
            let residual: f64 = (i + 1..N).map(|j| a[i][j] * rhs[j]).sum();
            rhs[i] = (rhs[i] - residual) / a[i][i];
        }
        rhs.iter().all(|v| v.is_finite()).then_some(rhs)
    }
}

/// In-place radix-2 FFT of (real, imaginary) pairs. Negative forward sign,
/// unnormalized forward coefficients, inverse divided by length. NaNs propagate.
pub fn fft(data: &mut [(f64, f64)], inverse: bool) -> Result<(), ImageError> {
    let n = data.len();
    if !n.is_power_of_two() {
        return Err(ImageError::InvalidParameter);
    }
    if n == 1 {
        return Ok(());
    }
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - n.trailing_zeros());
        if i < j {
            data.swap(i, j);
        }
    }
    let mut width = 2;
    while width <= n {
        let phase = std::f64::consts::TAU / width as f64 * if inverse { 1. } else { -1. };
        for chunk in data.chunks_exact_mut(width) {
            let (left, right) = chunk.split_at_mut(width / 2);
            for (k, (a, b)) in left.iter_mut().zip(right).enumerate() {
                let (s, c) = (phase * k as f64).sin_cos();
                let t = (c * b.0 - s * b.1, s * b.0 + c * b.1);
                *b = (a.0 - t.0, a.1 - t.1);
                *a = (a.0 + t.0, a.1 + t.1);
            }
        }
        width *= 2;
    }
    if inverse {
        for v in data {
            v.0 /= n as f64;
            v.1 /= n as f64;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn broadcasts_across_leading_and_unit_axes() {
        let a = Tensor::new(vec![2, 1], vec![1, 2]).unwrap();
        let b = Tensor::new(vec![3], vec![10, 20, 30]).unwrap();
        let out = a.broadcast(&b, |x, y| x + y).unwrap();
        assert_eq!(out.data(), [11, 21, 31, 12, 22, 32]);
        assert_eq!(out.get(&[1, 2]), Some(&32));
        assert_eq!(out.get(&[1, 3]), None);
        assert_eq!(
            Tensor::<u8>::new(vec![usize::MAX, 2], vec![]),
            Err(ImageError::LayoutOverflow)
        );
        assert_eq!(
            b.broadcast(&Tensor::new(vec![2], vec![1, 2]).unwrap(), |x, y| x + y),
            Err(ImageError::ShapeMismatch)
        );
    }
    #[test]
    fn pivoting_reconstructs_rhs_and_rejects_singular_systems() {
        let a = Matrix([[0., 3.], [2., 4.]]);
        let x = a.solve([4., 8.]).unwrap();
        let y = a.multiply(&Matrix(x.map(|v| [v])));
        assert!((y.0[1][0] - 8.).abs() < 1e-12);
        assert_eq!(Matrix([[1., 1.], [1., 1.]]).solve([1., 1.]), None);
    }
    #[test]
    fn fft_preserves_phase_and_inverts() {
        let mut data = [(0., 0.); 8];
        data[1] = (1., 0.);
        fft(&mut data, false).unwrap();
        assert!((data[2].1 + 1.).abs() < 1e-12);
        fft(&mut data, true).unwrap();
        for (i, (r, j)) in data.into_iter().enumerate() {
            assert!((r - f64::from(i == 1)).hypot(j) < 1e-12);
        }
        assert!(fft(&mut data[..3], false).is_err());
    }
}
