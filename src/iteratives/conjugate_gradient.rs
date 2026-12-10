//! Conjugate Gradient (CG) for sparse symmetric positive-definite systems.
//!
//! The preconditioned variant applies an SPD preconditioner to the residual.
//! Both variants use the absolute L2 norm of `b - A * x` for convergence.
//!
//! ```
//! use nalgebra_sparse::{CsrMatrix, na::DVector};
//! use nalgebra_sparse_linalg::iteratives::conjugate_gradient::solve;
//!
//! let a = CsrMatrix::identity(3);
//! let b = DVector::from_element(3, 2.0);
//! assert_eq!(solve(&a, &b, 100, 1e-10), Some(b));
//! ```

use nalgebra_sparse::na::{DVector, RealField};

use super::{IterativeSolver, SpMatVecMul, validate_square_system};
use crate::preconditioners::{IdentityPreconditioner, LinAlgError, LinAlgResult, Preconditioner};

/// Solves an SPD system from a zero guess. Returns `None` if convergence fails.
pub fn solve<M, T>(a: &M, b: &DVector<T>, max_iter: usize, tol: T) -> Option<DVector<T>>
where
    M: SpMatVecMul<T>,
    T: RealField + Copy,
{
    try_solve(a, b, max_iter, tol).ok()
}

/// Refines an initial guess in place and returns whether the solver converged.
pub fn solve_with_initial_guess<M, T>(
    a: &M,
    b: &DVector<T>,
    x: &mut DVector<T>,
    max_iter: usize,
    tol: T,
) -> bool
where
    M: SpMatVecMul<T>,
    T: RealField + Copy,
{
    solve_preconditioned_with_initial_guess(a, b, x, max_iter, tol, IdentityPreconditioner)
}

/// Solves an SPD system from a zero guess, returning a diagnostic on failure.
pub fn try_solve<M, T>(a: &M, b: &DVector<T>, max_iter: usize, tol: T) -> LinAlgResult<DVector<T>>
where
    M: SpMatVecMul<T>,
    T: RealField + Copy,
{
    try_solve_preconditioned(a, b, max_iter, tol, IdentityPreconditioner)
}

/// Solves an SPD system from the supplied initial guess, returning a new vector.
pub fn try_solve_with_initial_guess<M, T>(
    a: &M,
    b: &DVector<T>,
    x: &DVector<T>,
    max_iter: usize,
    tol: T,
) -> LinAlgResult<DVector<T>>
where
    M: SpMatVecMul<T>,
    T: RealField + Copy,
{
    let mut solver = ConjugateGradient::new(tol, max_iter);
    solver.init(a, b, Some(x));
    solver.solve_iterations(a, b, max_iter);
    solver.into_result()
}

/// Solves an SPD system from zero using a preconditioner built for `a`.
pub fn solve_preconditioned<M, T, P>(
    a: &M,
    b: &DVector<T>,
    max_iter: usize,
    tol: T,
    preconditioner: P,
) -> Option<DVector<T>>
where
    M: SpMatVecMul<T>,
    T: RealField + Copy,
    P: Preconditioner<M, DVector<T>>,
{
    try_solve_preconditioned(a, b, max_iter, tol, preconditioner).ok()
}

/// Refines an initial guess in place using a preconditioner built for `a`.
pub fn solve_preconditioned_with_initial_guess<M, T, P>(
    a: &M,
    b: &DVector<T>,
    x: &mut DVector<T>,
    max_iter: usize,
    tol: T,
    preconditioner: P,
) -> bool
where
    M: SpMatVecMul<T>,
    T: RealField + Copy,
    P: Preconditioner<M, DVector<T>>,
{
    let mut solver = ConjugateGradient::with_preconditioner(tol, max_iter, preconditioner);
    solver.init(a, b, Some(x));
    let converged = solver.solve_iterations(a, b, max_iter);
    if solver.initialized {
        *x = solver.x;
    }
    converged
}

/// Solves an SPD system from zero using a preconditioner built for `a`.
///
/// The preconditioner must apply an SPD inverse approximation via
/// [`Preconditioner::apply_left`].
pub fn try_solve_preconditioned<M, T, P>(
    a: &M,
    b: &DVector<T>,
    max_iter: usize,
    tol: T,
    preconditioner: P,
) -> LinAlgResult<DVector<T>>
where
    M: SpMatVecMul<T>,
    T: RealField + Copy,
    P: Preconditioner<M, DVector<T>>,
{
    let mut solver = ConjugateGradient::with_preconditioner(tol, max_iter, preconditioner);
    solver.init(a, b, None);
    solver.solve_iterations(a, b, max_iter);
    solver.into_result()
}

/// CG solver with reusable workspace. Call [`IterativeSolver::init`] before
/// the first step and after a reset.
#[derive(Debug, Clone)]
pub struct ConjugateGradient<T, P = IdentityPreconditioner> {
    pub x: DVector<T>,
    pub r: DVector<T>,
    pub p: DVector<T>,
    pub ap: DVector<T>,
    pub residual_dot: T,
    pub tol: T,
    pub max_iter: usize,
    pub iter: usize,
    pub converged: bool,
    z: DVector<T>,
    next_x: DVector<T>,
    previous_r_dot_z: T,
    initialized: bool,
    error: Option<KrylovError>,
    preconditioner: P,
}

/// Preconditioned CG. Construct with [`ConjugateGradient::with_preconditioner`].
pub type PreconditionedConjugateGradient<T, P> = ConjugateGradient<T, P>;

impl<T: RealField + Copy> ConjugateGradient<T> {
    /// Creates a solver with an absolute residual tolerance and iteration limit.
    pub fn new(tol: T, max_iter: usize) -> Self {
        Self::with_preconditioner(tol, max_iter, IdentityPreconditioner)
    }
}

impl<T: RealField + Copy, P> ConjugateGradient<T, P> {
    /// Creates a solver with the supplied SPD preconditioner.
    pub fn with_preconditioner(tol: T, max_iter: usize, preconditioner: P) -> Self {
        Self {
            x: DVector::zeros(0),
            r: DVector::zeros(0),
            p: DVector::zeros(0),
            ap: DVector::zeros(0),
            z: DVector::zeros(0),
            next_x: DVector::zeros(0),
            residual_dot: T::zero(),
            previous_r_dot_z: T::zero(),
            tol,
            max_iter,
            iter: 0,
            converged: false,
            initialized: false,
            error: None,
            preconditioner,
        }
    }

    /// Returns the current solution estimate.
    pub fn solution(&self) -> &DVector<T> {
        &self.x
    }

    /// Returns the number of completed steps.
    pub fn iterations(&self) -> usize {
        self.iter
    }

    /// Returns any error recorded during initialization or iteration.
    pub fn error(&self) -> Option<LinAlgError> {
        self.error.map(LinAlgError::from)
    }

    fn into_result(self) -> LinAlgResult<DVector<T>> {
        if self.converged {
            Ok(self.x)
        } else {
            Err(self.error().unwrap_or(LinAlgError::MaxIterationsReached))
        }
    }

    fn buffers(&mut self) -> [&mut DVector<T>; 6] {
        [
            &mut self.x,
            &mut self.r,
            &mut self.p,
            &mut self.ap,
            &mut self.z,
            &mut self.next_x,
        ]
    }

    fn clear_iteration(&mut self) {
        self.residual_dot = T::zero();
        self.previous_r_dot_z = T::zero();
        self.iter = 0;
        self.converged = false;
        self.initialized = false;
        self.error = None;
    }

    fn fail(&mut self, error: KrylovError) -> bool {
        self.error = Some(error);
        false
    }

    fn can_step(&self) -> bool {
        self.initialized && !self.converged && self.error.is_none() && self.iter < self.max_iter
    }
}

impl<M, T, P> IterativeSolver<M, DVector<T>, T> for ConjugateGradient<T, P>
where
    M: SpMatVecMul<T>,
    T: RealField + Copy,
    P: Preconditioner<M, DVector<T>>,
{
    fn init(&mut self, a: &M, b: &DVector<T>, x0: Option<&DVector<T>>) {
        self.clear_iteration();
        if let Some(error) = initialization_error(a, b, x0, self.tol) {
            self.error = Some(error);
            return;
        }
        let n = a.nrows();
        for buffer in self.buffers() {
            if buffer.len() != n {
                *buffer = DVector::zeros(n);
            }
        }
        initialize_residual(a, b, x0, &mut self.x, &mut self.r);
        self.residual_dot = self.r.dot(&self.r);
        self.initialized = true;
        if !self.residual_dot.is_finite() {
            self.error = Some(KrylovError::NonFinite);
        } else {
            self.converged = self.residual_dot.sqrt() <= self.tol;
        }
    }

    fn step(&mut self, a: &M, b: &DVector<T>) -> bool {
        if !self.can_step() {
            return self.converged;
        }
        if validate_square_system(a, b, Some(&self.x)).is_err() {
            return self.fail(KrylovError::DimensionMismatch);
        }
        if !self.residual_dot.is_finite() {
            return self.fail(KrylovError::NonFinite);
        }
        if self.residual_dot <= T::zero() {
            return self.fail(KrylovError::Breakdown("CG residual norm vanished"));
        }

        self.z.copy_from(&self.r);
        self.preconditioner.apply_left(&mut self.z);
        let r_dot_z = self.r.dot(&self.z);
        if !r_dot_z.is_finite() {
            return self.fail(KrylovError::NonFinite);
        }
        if r_dot_z <= dot_threshold(self.residual_dot.sqrt(), self.z.norm()) {
            return self.fail(KrylovError::NotSpd);
        }

        if self.previous_r_dot_z == T::zero() {
            self.p.copy_from(&self.z);
        } else {
            let beta = r_dot_z / self.previous_r_dot_z;
            if !beta.is_finite() {
                return self.fail(KrylovError::NonFinite);
            }
            self.p *= beta;
            self.p += &self.z;
        }

        a.mul_vec_into(&self.p, &mut self.ap);
        let p_ap = self.p.dot(&self.ap);
        if !p_ap.is_finite() {
            return self.fail(KrylovError::NonFinite);
        }
        if p_ap <= dot_threshold(self.p.norm(), self.ap.norm()) {
            return self.fail(KrylovError::NotSpd);
        }
        let alpha = r_dot_z / p_ap;
        if !alpha.is_finite() {
            return self.fail(KrylovError::NonFinite);
        }
        self.next_x.copy_from(&self.x);
        self.next_x.axpy(alpha, &self.p, T::one());
        if !self.next_x.iter().all(|value| value.is_finite()) {
            return self.fail(KrylovError::NonFinite);
        }
        self.r.axpy(-alpha, &self.ap, T::one());

        let mut residual_dot = self.r.dot(&self.r);
        if !residual_dot.is_finite() {
            return self.fail(KrylovError::NonFinite);
        }
        let mut residual_norm = residual_dot.sqrt();
        let near_convergence = residual_norm <= self.tol;
        let iter = self.iter + 1;
        if iter.is_multiple_of(50) || near_convergence {
            true_residual(a, b, &self.next_x, &mut self.r);
            residual_dot = self.r.dot(&self.r);
            if !residual_dot.is_finite() {
                return self.fail(KrylovError::NonFinite);
            }
            residual_norm = residual_dot.sqrt();
        }

        std::mem::swap(&mut self.x, &mut self.next_x);
        self.iter = iter;
        self.residual_dot = residual_dot;
        self.converged = residual_norm <= self.tol;
        // Restart the search if the residual check rejected convergence.
        self.previous_r_dot_z = if near_convergence { T::zero() } else { r_dot_z };
        self.converged
    }

    fn solve_iterations(&mut self, a: &M, b: &DVector<T>, max_iter: usize) -> bool {
        for _ in 0..max_iter {
            if !self.can_step() {
                break;
            }
            self.step(a, b);
        }
        self.converged
    }

    fn reset(&mut self) {
        for buffer in self.buffers() {
            buffer.fill(T::zero());
        }
        self.clear_iteration();
    }

    fn hard_reset(&mut self) {
        for buffer in self.buffers() {
            *buffer = DVector::zeros(0);
        }
        self.clear_iteration();
    }

    fn soft_reset(&mut self) {
        for buffer in self.buffers().into_iter().skip(1) {
            buffer.fill(T::zero());
        }
        self.clear_iteration();
    }

    fn solution(&self) -> &DVector<T> {
        self.solution()
    }

    fn iterations(&self) -> usize {
        self.iterations()
    }
}

// Store static diagnostics so even a failed step does not allocate a String.
#[derive(Debug, Clone, Copy)]
pub(super) enum KrylovError {
    DimensionMismatch,
    InvalidTolerance,
    NonFinite,
    NotSpd,
    Breakdown(&'static str),
}

impl From<KrylovError> for LinAlgError {
    fn from(error: KrylovError) -> Self {
        match error {
            KrylovError::DimensionMismatch => Self::DimensionMismatch,
            KrylovError::InvalidTolerance => {
                Self::InvalidParameter("tolerance must be finite and nonnegative".into())
            }
            KrylovError::NonFinite => Self::NonFinite,
            KrylovError::NotSpd => Self::NotSPD,
            KrylovError::Breakdown(message) => Self::Breakdown(message.into()),
        }
    }
}

pub(super) fn initialization_error<M, T>(
    a: &M,
    b: &DVector<T>,
    x0: Option<&DVector<T>>,
    tol: T,
) -> Option<KrylovError>
where
    M: SpMatVecMul<T>,
    T: RealField + Copy,
{
    if validate_square_system(a, b, x0).is_err() {
        Some(KrylovError::DimensionMismatch)
    } else if !tol.is_finite() || tol < T::zero() {
        Some(KrylovError::InvalidTolerance)
    } else if x0.is_some_and(|x| !x.iter().all(|value| value.is_finite())) {
        Some(KrylovError::NonFinite)
    } else {
        None
    }
}

pub(super) fn initialize_residual<M, T>(
    a: &M,
    b: &DVector<T>,
    x0: Option<&DVector<T>>,
    x: &mut DVector<T>,
    r: &mut DVector<T>,
) where
    M: SpMatVecMul<T>,
    T: RealField + Copy,
{
    if let Some(guess) = x0 {
        x.copy_from(guess);
        true_residual(a, b, x, r);
    } else {
        x.fill(T::zero());
        r.copy_from(b);
    }
}

pub(super) fn true_residual<M, T>(a: &M, b: &DVector<T>, x: &DVector<T>, r: &mut DVector<T>)
where
    M: SpMatVecMul<T>,
    T: RealField + Copy,
{
    a.mul_vec_into(x, r);
    for (value, &rhs) in r.iter_mut().zip(b.iter()) {
        *value = rhs - *value;
    }
}

// A fixed absolute epsilon would reject valid directions as the residual shrinks.
pub(super) fn dot_threshold<T: RealField + Copy>(left_norm: T, right_norm: T) -> T {
    T::default_epsilon() * left_norm * right_norm
}
