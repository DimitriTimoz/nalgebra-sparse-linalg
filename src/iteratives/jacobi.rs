//! Jacobi iteration for sparse linear systems.
//!
//! Jacobi uses the previous iterate for every row update. Updates and residual
//! reduction run in parallel with Rayon when the matrix has at least 50,000
//! stored entries.

use nalgebra_sparse::{
    SparseEntry,
    na::{DVector, RealField},
};
use rayon::prelude::*;

use crate::preconditioners::{LinAlgError, LinAlgResult};

use super::{CsrMatrix, IterativeSolver, SpMatVecMul, validate_square_system};

/// Jacobi solver for a sparse CSR system.
///
/// Initialize again when the matrix changes. A soft reset restarts with a zero
/// guess and reuses the cached diagonal for the same matrix.
#[derive(Debug, Clone)]
pub struct Jacobi<T> {
    state: StationaryState<T>,
    new_x: DVector<T>,
    tol: T,
    /// Configured iteration budget.
    pub max_iter: usize,
}

impl<T: RealField + Copy> Jacobi<T> {
    /// Creates a solver with an absolute residual tolerance and iteration budget.
    pub fn new(tol: T, max_iter: usize) -> Self {
        Self {
            state: StationaryState::new(),
            new_x: DVector::zeros(0),
            tol,
            max_iter,
        }
    }

    fn run(&mut self, a: &CsrMatrix<T>, b: &DVector<T>, max_iter: usize) -> LinAlgResult<usize> {
        let use_parallel = a.nnz() >= 50_000;
        self.state
            .run(a, b, self.tol, max_iter, use_parallel, |state| {
                let update = |(i, next): (usize, &mut T)| {
                    *next = off_diagonal_rhs(a, &state.x, i, b[i]) * state.diagonal[i];
                };
                let next = self.new_x.as_mut_slice();
                if use_parallel {
                    next.par_iter_mut().enumerate().for_each(update);
                } else {
                    next.iter_mut().enumerate().for_each(update);
                }
                std::mem::swap(&mut state.x, &mut self.new_x);
            })
    }
}

impl<T: RealField + Copy> IterativeSolver<CsrMatrix<T>, DVector<T>, T> for Jacobi<T> {
    fn init(&mut self, a: &CsrMatrix<T>, b: &DVector<T>, x0: Option<&DVector<T>>) {
        if self.state.init(a, b, x0, Ok(())) {
            for diagonal in &mut self.state.diagonal {
                *diagonal = T::one() / *diagonal;
            }
            if self.new_x.len() != a.nrows() {
                self.new_x = DVector::zeros(a.nrows());
            }
        }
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
        self.new_x = DVector::zeros(0);
    }

    fn solution(&self) -> &DVector<T> {
        &self.state.x
    }

    fn iterations(&self) -> usize {
        self.state.iter
    }
}

/// Solves `Ax = b` using the Jacobi method with a zero initial guess.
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
/// use nalgebra_sparse_linalg::iteratives::jacobi::solve;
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

/// Solves `Ax = b` using the Jacobi method with a zero initial guess.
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
    let mut solver = Jacobi::new(tol, max_iter);
    solver.init(a, b, None);
    solver.run(a, b, solver.max_iter)?;
    Ok(solver.state.x)
}

/// Refines the initial guess `x` in place using the Jacobi method.
///
/// Returns whether `||b - Ax||_inf <= tol` within `max_iter` sweeps.
/// If the sweep budget runs out, `x` contains the last iterate.
///
/// # Example
///
/// ```
/// use nalgebra_sparse::{CooMatrix, CsrMatrix, na::DVector};
/// use nalgebra_sparse_linalg::iteratives::jacobi::solve_with_initial_guess;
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
    let mut solver = Jacobi::new(tol, max_iter);
    solver.init(a, b, Some(x));
    let result = solver.run(a, b, solver.max_iter);
    if matches!(result, Ok(_) | Err(LinAlgError::MaxIterationsReached)) {
        *x = solver.state.x;
    }
    result
}

// The stationary solvers share setup and convergence checks. Each solver
// supplies the row sweep and decides whether to use the cached reciprocals.
#[derive(Debug, Clone)]
pub(super) struct StationaryState<T> {
    pub(super) x: DVector<T>,
    pub(super) diagonal: Vec<T>,
    pub(super) iter: usize,
    residual_buf: DVector<T>,
    status: Status,
}

#[derive(Debug, Clone)]
enum Status {
    Uninitialized,
    Invalid(LinAlgError),
    Running,
    Converged,
    NonFinite,
}

impl<T: RealField + Copy> StationaryState<T> {
    pub(super) fn new() -> Self {
        Self {
            x: DVector::zeros(0),
            diagonal: Vec::new(),
            iter: 0,
            residual_buf: DVector::zeros(0),
            status: Status::Uninitialized,
        }
    }

    pub(super) fn init(
        &mut self,
        a: &CsrMatrix<T>,
        b: &DVector<T>,
        x0: Option<&DVector<T>>,
        parameters: LinAlgResult<()>,
    ) -> bool {
        self.reset();
        let checked = validate_square_system(a, b, x0)
            .and(parameters)
            .and_then(|()| self.cache_diagonal(a));
        if let Err(error) = checked {
            self.status = Status::Invalid(error);
            return false;
        }

        let n = a.nrows();
        if self.x.len() != n {
            self.x = DVector::zeros(n);
            self.residual_buf = DVector::zeros(n);
        }
        if let Some(x0) = x0 {
            self.x.copy_from(x0);
        }
        self.status = Status::Running;
        true
    }

    fn cache_diagonal(&mut self, a: &CsrMatrix<T>) -> LinAlgResult<()> {
        self.diagonal.reserve(a.nrows());
        let epsilon = T::default_epsilon();
        for i in 0..a.nrows() {
            match a.get_entry(i, i) {
                Some(SparseEntry::NonZero(&value))
                    if value.is_finite() && value.abs() > epsilon =>
                {
                    self.diagonal.push(value);
                }
                _ => return Err(LinAlgError::Singular),
            }
        }
        Ok(())
    }

    pub(super) fn reset(&mut self) {
        self.soft_reset();
        self.diagonal.clear();
        self.status = Status::Uninitialized;
    }

    pub(super) fn soft_reset(&mut self) {
        self.x.fill(T::zero());
        self.iter = 0;
        if matches!(
            self.status,
            Status::Running | Status::Converged | Status::NonFinite
        ) {
            self.status = Status::Running;
        }
    }

    pub(super) fn run(
        &mut self,
        a: &CsrMatrix<T>,
        b: &DVector<T>,
        tol: T,
        max_iter: usize,
        use_parallel: bool,
        mut sweep: impl FnMut(&mut Self),
    ) -> LinAlgResult<usize> {
        match &self.status {
            Status::Uninitialized => {
                return Err(LinAlgError::Internal(
                    "solver has not been initialized".into(),
                ));
            }
            Status::Invalid(error) => return Err(error.clone()),
            Status::NonFinite => return Err(LinAlgError::NonFinite),
            Status::Running | Status::Converged => {}
        }
        validate_square_system(a, b, Some(&self.x))?;

        if (self.iter == 0 || max_iter == 0 || matches!(self.status, Status::Converged))
            && self.check_residual(a, b, tol, use_parallel)?
        {
            return Ok(self.iter);
        }
        for _ in 0..max_iter {
            sweep(self);
            self.iter += 1;
            if self.check_residual(a, b, tol, use_parallel)? {
                return Ok(self.iter);
            }
        }
        Err(LinAlgError::MaxIterationsReached)
    }

    fn check_residual(
        &mut self,
        a: &CsrMatrix<T>,
        b: &DVector<T>,
        tol: T,
        use_parallel: bool,
    ) -> LinAlgResult<bool> {
        a.mul_vec_into(&self.x, &mut self.residual_buf);
        let residual = |((&x, &ax), &rhs): ((&T, &T), &T)| {
            let value = (rhs - ax).abs();
            (x.is_finite() && value.is_finite()).then_some(value)
        };
        // A non-finite value makes the entire norm invalid in either reduction.
        let norm = if use_parallel {
            self.x
                .as_slice()
                .par_iter()
                .zip(self.residual_buf.as_slice())
                .zip(b.as_slice())
                .map(residual)
                .try_reduce(T::zero, |left, right| Some(left.max(right)))
        } else {
            self.x
                .iter()
                .zip(self.residual_buf.iter())
                .zip(b.iter())
                .map(residual)
                .try_fold(T::zero(), |max, value| value.map(|value| max.max(value)))
        };
        let Some(norm) = norm else {
            self.status = Status::NonFinite;
            return Err(LinAlgError::NonFinite);
        };
        let converged = norm <= tol;
        self.status = if converged {
            Status::Converged
        } else {
            Status::Running
        };
        Ok(converged)
    }
}

#[inline]
pub(super) fn off_diagonal_rhs<T: RealField + Copy>(
    a: &CsrMatrix<T>,
    x: &DVector<T>,
    i: usize,
    rhs: T,
) -> T {
    let row = a.row(i);
    let mut sigma = rhs;
    for (&j, &value) in row.col_indices().iter().zip(row.values()) {
        if i != j {
            sigma -= value * x[j];
        }
    }
    sigma
}
