//! Preconditioners for linear algebra solvers.

use std::fmt;

use nalgebra_sparse::na::{DVector, RealField};
use nalgebra_sparse::{CscMatrix, CsrMatrix, SparseEntry};

/// The result of a fallible linear algebra operation.
pub type LinAlgResult<T> = Result<T, LinAlgError>;

/// Errors reported by linear algebra operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinAlgError {
    Singular,
    NotSPD,
    DimensionMismatch,
    Internal(String),
    InvalidParameter(String),
    Breakdown(String),
    MaxIterationsReached,
    NonFinite,
}

impl fmt::Display for LinAlgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Singular => f.write_str("matrix is singular"),
            Self::NotSPD => f.write_str("matrix is not symmetric positive definite"),
            Self::DimensionMismatch => f.write_str("matrix or vector dimensions do not match"),
            Self::Internal(message) => write!(f, "internal error ({message})"),
            Self::InvalidParameter(message) => write!(f, "invalid parameter ({message})"),
            Self::Breakdown(message) => write!(f, "numerical breakdown ({message})"),
            Self::MaxIterationsReached => f.write_str("maximum iterations reached"),
            Self::NonFinite => f.write_str("encountered a non-finite value"),
        }
    }
}

impl std::error::Error for LinAlgError {}

/// An in-place preconditioner for matrix type `M` and vector type `V`.
pub trait Preconditioner<M, V> {
    fn build(a: &M) -> LinAlgResult<Self>
    where
        Self: Sized;

    /// Applies left preconditioning, approximating the action of the inverse matrix.
    fn apply_left(&self, v: &mut V);

    /// Applies right preconditioning when supported by the implementation.
    fn apply_right(&self, v: &mut V);
}

/// Leaves the input vector unchanged.
#[derive(Debug, Clone, Default)]
pub struct IdentityPreconditioner;

impl<M, V> Preconditioner<M, V> for IdentityPreconditioner {
    fn build(_a: &M) -> LinAlgResult<Self> {
        Ok(Self)
    }

    fn apply_left(&self, _v: &mut V) {}

    fn apply_right(&self, _v: &mut V) {}
}

/// Scales a vector by the reciprocal of the matrix diagonal.
#[derive(Debug, Clone)]
pub struct JacobiPreconditioner<T> {
    inv_diag: Vec<T>,
}

impl<T: RealField + Copy> JacobiPreconditioner<T> {
    fn from_diagonal(mut diagonal: Vec<T>) -> Self {
        for value in &mut diagonal {
            *value = T::one() / *value;
        }
        Self { inv_diag: diagonal }
    }

    /// Returns the reciprocal diagonal entries in matrix index order.
    pub fn inv_diagonal(&self) -> &[T] {
        &self.inv_diag
    }

    /// Applies the inverse diagonal in place.
    ///
    /// # Panics
    ///
    /// Panics if the vector length differs from the diagonal length.
    pub fn apply_left(&self, v: &mut DVector<T>) {
        assert_eq!(v.len(), self.inv_diag.len());
        for (value, &scale) in v.iter_mut().zip(&self.inv_diag) {
            *value *= scale;
        }
    }

    /// Applies the same inverse diagonal as [`Self::apply_left`].
    ///
    /// # Panics
    ///
    /// Panics if the vector length differs from the diagonal length.
    pub fn apply_right(&self, v: &mut DVector<T>) {
        self.apply_left(v);
    }
}

impl<T: RealField + Copy> Preconditioner<CsrMatrix<T>, DVector<T>> for JacobiPreconditioner<T> {
    fn build(a: &CsrMatrix<T>) -> LinAlgResult<Self> {
        if a.nrows() != a.ncols() {
            return Err(LinAlgError::DimensionMismatch);
        }
        let diagonal = validated_diagonal(a.nrows(), |i| a.get_entry(i, i))?;
        Ok(Self::from_diagonal(diagonal))
    }

    fn apply_left(&self, v: &mut DVector<T>) {
        Self::apply_left(self, v);
    }

    fn apply_right(&self, v: &mut DVector<T>) {
        Self::apply_right(self, v);
    }
}

impl<T: RealField + Copy> Preconditioner<CscMatrix<T>, DVector<T>> for JacobiPreconditioner<T> {
    fn build(a: &CscMatrix<T>) -> LinAlgResult<Self> {
        if a.nrows() != a.ncols() {
            return Err(LinAlgError::DimensionMismatch);
        }
        let diagonal = validated_diagonal(a.nrows(), |i| a.get_entry(i, i))?;
        Ok(Self::from_diagonal(diagonal))
    }

    fn apply_left(&self, v: &mut DVector<T>) {
        Self::apply_left(self, v);
    }

    fn apply_right(&self, v: &mut DVector<T>) {
        Self::apply_right(self, v);
    }
}

/// Symmetric successive over-relaxation (SSOR) for symmetric positive-definite CSR systems.
///
/// Left application performs the full SSOR solve. Right application leaves the
/// vector unchanged. The default relaxation factor of one gives symmetric
/// Gauss–Seidel.
#[derive(Debug, Clone)]
pub struct SsorPreconditioner<T> {
    a: CsrMatrix<T>,
    diagonal: Vec<T>,
    omega: T,
}

impl<T: RealField + Copy> SsorPreconditioner<T> {
    /// Builds SSOR with a finite relaxation factor strictly between zero and two.
    pub fn build_with_omega(a: &CsrMatrix<T>, omega: T) -> LinAlgResult<Self> {
        if a.nrows() != a.ncols() {
            return Err(LinAlgError::DimensionMismatch);
        }
        let two = T::one() + T::one();
        if !omega.is_finite() || omega <= T::zero() || omega >= two {
            return Err(LinAlgError::InvalidParameter(
                "omega must be finite and strictly between 0 and 2".into(),
            ));
        }

        Ok(Self {
            diagonal: validated_diagonal(a.nrows(), |i| a.get_entry(i, i))?,
            a: a.clone(),
            omega,
        })
    }
}

impl<T: RealField + Copy> Preconditioner<CsrMatrix<T>, DVector<T>> for SsorPreconditioner<T> {
    fn build(a: &CsrMatrix<T>) -> LinAlgResult<Self> {
        Self::build_with_omega(a, T::one())
    }

    fn apply_left(&self, v: &mut DVector<T>) {
        assert_eq!(v.len(), self.diagonal.len());

        // Solve (D + omega L) y = v.
        for (i, row) in self.a.row_iter().enumerate() {
            let mut lower = T::zero();
            for (&j, &value) in row.col_indices().iter().zip(row.values()) {
                if j >= i {
                    break;
                }
                lower += value * v[j];
            }
            v[i] = (v[i] - self.omega * lower) / self.diagonal[i];
        }

        // Scale y by omega (2 - omega) D and solve (D + omega U) z = scaled y.
        let scale = self.omega * (T::one() + T::one() - self.omega);
        for i in (0..v.len()).rev() {
            let row = self.a.row(i);
            let mut upper = T::zero();
            for (&j, &value) in row.col_indices().iter().zip(row.values()).rev() {
                if j <= i {
                    break;
                }
                upper += value * v[j];
            }
            let scaled = v[i] * self.diagonal[i] * scale;
            v[i] = (scaled - self.omega * upper) / self.diagonal[i];
        }
    }

    fn apply_right(&self, _v: &mut DVector<T>) {}
}

fn validated_diagonal<'a, T: RealField + Copy>(
    size: usize,
    entry: impl Fn(usize) -> Option<SparseEntry<'a, T>>,
) -> LinAlgResult<Vec<T>> {
    (0..size)
        .map(|i| match entry(i) {
            Some(SparseEntry::NonZero(&value))
                if value.is_finite() && value.abs() > T::default_epsilon() =>
            {
                Ok(value)
            }
            _ => Err(LinAlgError::Singular),
        })
        .collect()
}
