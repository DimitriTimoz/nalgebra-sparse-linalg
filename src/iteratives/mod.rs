pub mod biconjugate_gradient;
pub mod conjugate_gradient;
pub mod gauss_seidel;
pub mod jacobi;
pub mod relaxation;

#[cfg(feature = "amg")]
pub mod amg;

pub use biconjugate_gradient::solve as solve_biconjugate_gradient;
pub use conjugate_gradient::solve as solve_conjugate_gradient;
pub use gauss_seidel::solve as solve_gauss_seidel;
pub use jacobi::solve as solve_jacobi;
pub use relaxation::solve as solve_relaxation;

#[cfg(feature = "amg")]
pub use amg::{Amg, solve_amg, solve_amg_with_initial_guess};

use crate::preconditioners::{LinAlgError, LinAlgResult};
#[allow(unused_imports, reason = "Available to solver modules through super::*")]
pub(crate) use crate::preconditioners::{IdentityPreconditioner, Preconditioner};
pub(crate) use nalgebra_sparse::na::{DVector, SimdRealField};
pub use nalgebra_sparse::{CscMatrix, CsrMatrix};
pub(crate) use rayon::prelude::*;

/// Sparse matrix operations used by iterative solvers.
pub trait SpMatVecMul<T: SimdRealField + Copy> {
    fn nrows(&self) -> usize;
    fn ncols(&self) -> usize;
    fn mul_vec(&self, v: &DVector<T>) -> DVector<T>;

    /// Writes the matrix-vector product into `out`.
    ///
    /// CSR and CSC reuse storage without allocating. For these formats, `v` must
    /// have `ncols()` elements and `out` must have `nrows()` elements.
    fn mul_vec_into(&self, v: &DVector<T>, out: &mut DVector<T>) {
        *out = self.mul_vec(v);
    }

    /// Returns the reciprocal of each nonzero diagonal entry, preserving zeros.
    fn inv_diagonal(&self) -> Self;
}

impl<T: SimdRealField + Copy> SpMatVecMul<T> for CsrMatrix<T> {
    #[inline]
    fn nrows(&self) -> usize {
        self.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.ncols()
    }

    #[inline]
    fn mul_vec(&self, v: &DVector<T>) -> DVector<T> {
        self * v
    }

    fn mul_vec_into(&self, v: &DVector<T>, out: &mut DVector<T>) {
        assert_eq!(self.ncols(), v.len());
        assert_eq!(self.nrows(), out.len());

        for (i, row) in self.row_iter().enumerate() {
            let mut sum = T::zero();
            for (&j, &value) in row.col_indices().iter().zip(row.values()) {
                sum += value * v[j];
            }
            out[i] = sum;
        }
    }

    #[inline]
    fn inv_diagonal(&self) -> Self {
        let mut a = self.diagonal_as_csr();
        invert_nonzero(a.values_mut());
        a
    }
}

impl<T: SimdRealField + Copy> SpMatVecMul<T> for CscMatrix<T> {
    #[inline]
    fn nrows(&self) -> usize {
        self.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.ncols()
    }

    #[inline]
    fn mul_vec(&self, v: &DVector<T>) -> DVector<T> {
        self * v
    }

    fn mul_vec_into(&self, v: &DVector<T>, out: &mut DVector<T>) {
        assert_eq!(self.ncols(), v.len());
        assert_eq!(self.nrows(), out.len());
        out.fill(T::zero());

        for (j, col) in self.col_iter().enumerate() {
            let input = v[j];
            for (&i, &value) in col.row_indices().iter().zip(col.values()) {
                out[i] += value * input;
            }
        }
    }

    #[inline]
    fn inv_diagonal(&self) -> Self {
        let mut a = self.diagonal_as_csc();
        invert_nonzero(a.values_mut());
        a
    }
}

fn invert_nonzero<T: SimdRealField + Copy>(values: &mut [T]) {
    for value in values {
        if *value != T::zero() {
            *value = T::one() / *value;
        }
    }
}

#[allow(dead_code, reason = "Available for solver entry points returning LinAlgResult")]
pub(crate) fn validate_square_system<M, T>(
    a: &M,
    b: &DVector<T>,
    x: Option<&DVector<T>>,
) -> LinAlgResult<()>
where
    M: SpMatVecMul<T>,
    T: SimdRealField + Copy,
{
    let rows = a.nrows();
    let cols = a.ncols();
    if rows != cols || b.len() != rows || x.is_some_and(|x0| x0.len() != cols) {
        return Err(LinAlgError::DimensionMismatch);
    }
    Ok(())
}

pub trait IterativeSolver<M, V, T> {
    /// Initializes the solver's internal state with the system and vector b.
    fn init(&mut self, a: &M, b: &V, x0: Option<&V>);
    /// Performs one iteration of the solver. Returns true if converged.
    fn step(&mut self, a: &M, b: &V) -> bool;
    /// Resets the internal state (soft reset, preserves allocated memory).
    fn reset(&mut self);
    /// Completely resets the internal state (hard reset, frees memory if needed).
    fn hard_reset(&mut self);
    /// Partially resets the state (e.g., to restart with a new b but same matrix).
    fn soft_reset(&mut self);
    /// Gets the current solution.
    fn solution(&self) -> &V;
    /// Gets the number of iterations performed.
    fn iterations(&self) -> usize;

    /// Runs up to `max_iter` steps. Returns true if a step reports convergence.
    fn solve_iterations(&mut self, a: &M, b: &V, max_iter: usize) -> bool {
        for _ in 0..max_iter {
            if self.step(a, b) {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_system_validation_checks_each_dimension() {
        let a = CsrMatrix::<f64>::identity(2);
        let rectangular = CsrMatrix::zeros(2, 3);
        let full = DVector::zeros(2);
        let short = DVector::zeros(1);

        assert_eq!(validate_square_system(&a, &full, None), Ok(()));
        assert_eq!(validate_square_system(&a, &full, Some(&full)), Ok(()));
        for result in [
            validate_square_system(&rectangular, &full, None),
            validate_square_system(&a, &short, None),
            validate_square_system(&a, &full, Some(&short)),
        ] {
            assert_eq!(result, Err(LinAlgError::DimensionMismatch));
        }
    }
}
