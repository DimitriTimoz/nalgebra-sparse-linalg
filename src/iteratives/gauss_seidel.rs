//! Gauss–Seidel iteration for sparse linear systems.
//!
//! Each sweep immediately uses the latest value of every variable. The first
//! sweep runs forward and subsequent sweeps alternate in direction.

use nalgebra_sparse::na::{DVector, RealField};

use crate::preconditioners::{LinAlgError, LinAlgResult};

use super::{
    CsrMatrix, IterativeSolver,
    jacobi::{StationaryState, off_diagonal_rhs},
};

/// Alternating-sweep Gauss–Seidel solver for a sparse CSR system.
///
/// Initialize again when the matrix changes. A soft reset restarts with a zero
/// guess and reuses the cached diagonal for the same matrix.
#[derive(Debug, Clone)]
pub struct GaussSeidel<T> {
    state: StationaryState<T>,
    tol: T,
    /// Configured iteration budget.
    pub max_iter: usize,
}

impl<T: RealField + Copy> GaussSeidel<T> {
    /// Creates a solver with an absolute residual tolerance and iteration budget.
    pub fn new(tol: T, max_iter: usize) -> Self {
        Self {
            state: StationaryState::new(),
            tol,
            max_iter,
        }
    }

    fn run(&mut self, a: &CsrMatrix<T>, b: &DVector<T>, max_iter: usize) -> LinAlgResult<usize> {
        self.state.run(a, b, self.tol, max_iter, false, |state| {
            let rows = 0..a.nrows();
            let forward = state.iter.is_multiple_of(2);
            let update = |i| {
                state.x[i] = off_diagonal_rhs(a, &state.x, i, b[i]) / state.diagonal[i];
            };
            if forward {
                rows.for_each(update);
            } else {
                rows.rev().for_each(update);
            }
        })
    }
}

impl<T: RealField + Copy> IterativeSolver<CsrMatrix<T>, DVector<T>, T> for GaussSeidel<T> {
    fn init(&mut self, a: &CsrMatrix<T>, b: &DVector<T>, x0: Option<&DVector<T>>) {
        self.state.init(a, b, x0, Ok(()));
    }

    fn step(&mut self, a: &CsrMatrix<T>, b: &DVector<T>) -> bool {
        self.run(a, b, 1).is_ok()
    }

    fn solve_iterations(&mut self, a: &CsrMatrix<T>, b: &DVector<T>, max_iter: usize) -> bool {
        self.run(a, b, max_iter).is_ok()
    }

    fn reset(&mut self) {
        self.state.reset();
    }

    fn soft_reset(&mut self) {
        self.state.soft_reset();
    }

    fn hard_reset(&mut self) {
        self.state = StationaryState::new();
    }

    fn solution(&self) -> &DVector<T> {
        &self.state.x
    }

    fn iterations(&self) -> usize {
        self.state.iter
    }
}

/// Solves `Ax = b` using alternating Gauss–Seidel sweeps with a zero initial guess.
///
/// Returns the solution when `||b - Ax||_inf <= tol` within `max_iter` sweeps.
/// Returns `None` if the system is invalid or convergence fails.
///
/// The scalar type implements [`RealField`] and [`Copy`].
///
/// # Example
///
/// ```
/// use nalgebra_sparse::{CooMatrix, CsrMatrix, na::DVector};
/// use nalgebra_sparse_linalg::iteratives::gauss_seidel::solve;
///
/// let a = CsrMatrix::from(&CooMatrix::try_from_triplets(
///     3, 3,
///     vec![0, 0, 1, 1, 1, 2, 2],
///     vec![0, 1, 0, 1, 2, 1, 2],
///     vec![4.0, 1.0, 1.0, 4.0, 1.0, 1.0, 4.0],
/// ).unwrap());
/// let b = DVector::from_vec(vec![1.0_f64, 2.0, 3.0]);
/// let x = solve(&a, &b, 100, 1e-10).unwrap();
/// let expected = DVector::from_vec(vec![5.0 / 28.0, 2.0 / 7.0, 19.0 / 28.0]);
/// assert!((&x - expected).amax() < 1e-9);
/// ```
pub fn solve<T: RealField + Copy>(
    a: &CsrMatrix<T>,
    b: &DVector<T>,
    max_iter: usize,
    tol: T,
) -> Option<DVector<T>> {
    try_solve(a, b, max_iter, tol).ok()
}

/// Solves `Ax = b` using alternating Gauss–Seidel sweeps with a zero initial guess.
///
/// # Errors
///
/// Returns [`LinAlgError::DimensionMismatch`] for incompatible dimensions,
/// [`LinAlgError::Singular`] for a missing, non-finite, or near-zero diagonal,
/// [`LinAlgError::NonFinite`] for a non-finite iterate or residual, or
/// [`LinAlgError::MaxIterationsReached`] when the sweep budget is exhausted.
pub fn try_solve<T: RealField + Copy>(
    a: &CsrMatrix<T>,
    b: &DVector<T>,
    max_iter: usize,
    tol: T,
) -> LinAlgResult<DVector<T>> {
    let mut solver = GaussSeidel::new(tol, max_iter);
    solver.init(a, b, None);
    solver.run(a, b, solver.max_iter)?;
    Ok(solver.state.x)
}

/// Refines the initial guess `x` in place using alternating Gauss–Seidel sweeps.
///
/// Returns whether `||b - Ax||_inf <= tol` within `max_iter` sweeps.
/// If the sweep budget runs out, `x` contains the last iterate.
///
/// # Example
///
/// ```
/// use nalgebra_sparse::{CooMatrix, CsrMatrix, na::DVector};
/// use nalgebra_sparse_linalg::iteratives::gauss_seidel::solve_with_initial_guess;
///
/// let a = CsrMatrix::from(&CooMatrix::try_from_triplets(
///     3, 3,
///     vec![0, 0, 1, 1, 1, 2, 2],
///     vec![0, 1, 0, 1, 2, 1, 2],
///     vec![4.0, 1.0, 1.0, 4.0, 1.0, 1.0, 4.0],
/// ).unwrap());
/// let b = DVector::from_vec(vec![1.0_f64, 2.0, 3.0]);
/// let mut x = DVector::from_element(3, 0.25);
/// assert!(solve_with_initial_guess(&a, &b, &mut x, 100, 1e-10));
/// let expected = DVector::from_vec(vec![5.0 / 28.0, 2.0 / 7.0, 19.0 / 28.0]);
/// assert!((&x - expected).amax() < 1e-9);
/// ```
pub fn solve_with_initial_guess<T: RealField + Copy>(
    a: &CsrMatrix<T>,
    b: &DVector<T>,
    x: &mut DVector<T>,
    max_iter: usize,
    tol: T,
) -> bool {
    try_solve_with_initial_guess(a, b, x, max_iter, tol).is_ok()
}

/// Refines `x` in place and returns the number of sweeps taken on success.
///
/// # Errors
///
/// Returns the same errors as [`try_solve`]. If the sweep budget is exhausted,
/// `x` contains the last iterate. Other errors leave `x` unchanged.
pub fn try_solve_with_initial_guess<T: RealField + Copy>(
    a: &CsrMatrix<T>,
    b: &DVector<T>,
    x: &mut DVector<T>,
    max_iter: usize,
    tol: T,
) -> LinAlgResult<usize> {
    let mut solver = GaussSeidel::new(tol, max_iter);
    solver.init(a, b, Some(x));
    let result = solver.run(a, b, solver.max_iter);
    if matches!(result, Ok(_) | Err(LinAlgError::MaxIterationsReached)) {
        *x = solver.state.x;
    }
    result
}
