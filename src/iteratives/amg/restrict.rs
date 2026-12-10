//! Restriction operator.

use super::{CsrMatrix, RealField};

/// Builds the Galerkin restriction operator `R = P^T`.
pub fn build_r<N>(_a: &CsrMatrix<N>, p: &CsrMatrix<N>) -> CsrMatrix<N>
where
    N: RealField + Copy,
{
    p.transpose()
}
