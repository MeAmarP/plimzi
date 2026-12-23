use crate::numeric::Matrix;

/// Streaming QR factorization for small dense, overdetermined problems.
/// Uses Givens rotations and stores only the triangular factor and transformed
/// right side. A nonfinite observation invalidates the fit.
#[derive(Debug, Clone)]
pub struct LeastSquares<const N: usize> {
    r: Matrix<N, N>,
    rhs: [f64; N],
}

impl<const N: usize> Default for LeastSquares<N> {
    fn default() -> Self {
        Self {
            r: Matrix([[0.; N]; N]),
            rhs: [0.; N],
        }
    }
}

impl<const N: usize> LeastSquares<N> {
    /// Append one equation, preserving the sum-of-squares objective.
    pub fn push(&mut self, mut row: [f64; N], mut value: f64) {
        for i in 0..N {
            let a = self.r.0[i][i];
            let b = row[i];
            if a == 0. && b == 0. {
                continue;
            }
            let norm = a.hypot(b);
            let (c, s) = (a / norm, b / norm);
            let rotate = |x: &mut f64, y: &mut f64| {
                (*x, *y) = (c * *x + s * *y, c * *y - s * *x);
            };
            for (x, y) in self.r.0[i][i..].iter_mut().zip(&mut row[i..]) {
                rotate(x, y);
            }
            rotate(&mut self.rhs[i], &mut value);
        }
        if !value.is_finite() && N > 0 {
            self.rhs.fill(f64::NAN);
        }
    }

    /// Return the unique minimizer, rejecting rank loss at working precision.
    pub fn solve(&self) -> Option<[f64; N]> {
        let scale = self.r.0.iter().flatten().fold(0f64, |s, v| s.max(v.abs()));
        if (0..N).any(|i| self.r.0[i][i].abs() <= scale * f64::EPSILON * N as f64) {
            return None;
        }
        self.r.solve(self.rhs)
    }
}

impl<const R: usize, const C: usize> Matrix<R, C> {
    pub fn transpose(&self) -> Matrix<C, R> {
        Matrix(std::array::from_fn(|j| {
            std::array::from_fn(|i| self.0[i][j])
        }))
    }
    pub fn least_squares(&self, rhs: [f64; R]) -> Option<[f64; C]> {
        let mut qr = LeastSquares::default();
        for (&row, v) in self.0.iter().zip(rhs) {
            qr.push(row, v);
        }
        qr.solve()
    }
}
impl<const N: usize> Matrix<N, N> {
    pub fn inverse(&self) -> Option<Self> {
        if N == 0 {
            return None;
        }
        let mut columns = [[0.; N]; N];
        for (i, col) in columns.iter_mut().enumerate() {
            let mut rhs = [0.; N];
            rhs[i] = 1.;
            *col = self.solve(rhs)?;
        }
        Some(Matrix(columns).transpose())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rectangular_fit_has_orthogonal_residual() {
        let m = Matrix([[1., -1.], [1., 0.], [1., 1.]]);
        let b = [2., 2., 5.];
        let x = m.least_squares(b).unwrap();
        let fit = m.multiply(&Matrix(x.map(|v| [v])));
        let residual = Matrix(std::array::from_fn(|i| [fit.0[i][0] - b[i]]));
        let projected = m.transpose().multiply(&residual);
        assert!(projected.0.iter().flatten().all(|v| v.abs() < 1e-12));
        assert!((x[1] - 1.5).abs() < 1e-12);
        assert!(m.least_squares([1., f64::INFINITY, 3.]).is_none());
        assert!(m.transpose().least_squares([0.; 2]).is_none());
        assert!(
            Matrix([[1., 2.], [2., 4.], [3., 6.]])
                .least_squares(b)
                .is_none()
        );
    }
    #[test]
    fn inverse_handles_pivoting_and_rejects_singular() {
        let m = Matrix([[0., 2.], [1., 4.]]);
        assert_eq!(
            m.multiply(&m.inverse().unwrap()),
            Matrix([[1., 0.], [0., 1.]])
        );
        assert!(Matrix([[0.]]).inverse().is_none());
    }
}
