//! Stabilized BiConjugate Gradient (BiCGSTAB) for sparse linear systems.
//!
//! This implements the method of van der Vorst (1992) for systems that may
//! be nonsymmetric. The preconditioned variant applies the operator
//! `A * M^-1` while keeping the convergence tolerance on `||b - A * x||₂`.
//!
//! ```
//! use nalgebra_sparse::{CsrMatrix, na::DVector};
//! use nalgebra_sparse_linalg::iteratives::biconjugate_gradient::solve;
//!
//! let a = CsrMatrix::identity(3);
//! let b = DVector::from_element(3, 2.0);
//! assert_eq!(solve(&a, &b, 100, 1e-10), Some(b));
//! ```

use nalgebra_sparse::na::{DVector, RealField};

use super::conjugate_gradient::{
    KrylovError, dot_threshold, initialization_error, initialize_residual, true_residual,
};
use super::{IterativeSolver, SpMatVecMul, validate_square_system};
use crate::preconditioners::{IdentityPreconditioner, LinAlgError, LinAlgResult, Preconditioner};

/// Solves a system from a zero guess. Returns `None` if convergence fails.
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

/// Solves a system from a zero guess, returning a diagnostic on failure.
pub fn try_solve<M, T>(a: &M, b: &DVector<T>, max_iter: usize, tol: T) -> LinAlgResult<DVector<T>>
where
    M: SpMatVecMul<T>,
    T: RealField + Copy,
{
    try_solve_preconditioned(a, b, max_iter, tol, IdentityPreconditioner)
}

/// Solves a system from the supplied initial guess, returning a new vector.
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
    let mut solver = BiConjugateGradient::new(tol, max_iter);
    solver.init(a, b, Some(x));
    solver.solve_iterations(a, b, max_iter);
    solver.into_result()
}

/// Solves a system from zero using a right preconditioner built for `a`.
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

/// Refines an initial guess in place using a right preconditioner built for `a`.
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
    let mut solver = BiConjugateGradient::with_preconditioner(tol, max_iter, preconditioner);
    solver.init(a, b, Some(x));
    let converged = solver.solve_iterations(a, b, max_iter);
    if solver.initialized {
        *x = solver.x;
    }
    converged
}

/// Solves a system from zero using a right preconditioner built for `a`.
///
/// Each inverse application uses [`Preconditioner::apply_left`] on a search
/// direction before applying the matrix.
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
    let mut solver = BiConjugateGradient::with_preconditioner(tol, max_iter, preconditioner);
    solver.init(a, b, None);
    solver.solve_iterations(a, b, max_iter);
    solver.into_result()
}

/// BiCGSTAB solver with reusable workspace. Call [`IterativeSolver::init`]
/// before the first step and after a reset.
#[derive(Debug, Clone)]
pub struct BiConjugateGradient<T, P = IdentityPreconditioner> {
    pub x: DVector<T>,
    pub r: DVector<T>,
    pub r_hat: DVector<T>,
    pub p: DVector<T>,
    pub v: DVector<T>,
    pub iter: usize,
    pub tol: T,
    pub max_iter: usize,
    pub converged: bool,
    s: DVector<T>,
    t: DVector<T>,
    preconditioned: DVector<T>,
    next_x: DVector<T>,
    r_norm: T,
    r_hat_norm: T,
    previous_r_dot: T,
    alpha: T,
    omega: T,
    initialized: bool,
    error: Option<KrylovError>,
    preconditioner: P,
}

/// Stabilized BiConjugate Gradient without preconditioning.
pub type BiCGSTAB<T> = BiConjugateGradient<T>;

/// Right-preconditioned BiCGSTAB. Construct with
/// [`BiConjugateGradient::with_preconditioner`].
pub type PreconditionedBiCGSTAB<T, P> = BiConjugateGradient<T, P>;

impl<T: RealField + Copy> BiConjugateGradient<T> {
    /// Creates a solver with an absolute residual tolerance and iteration limit.
    pub fn new(tol: T, max_iter: usize) -> Self {
        Self::with_preconditioner(tol, max_iter, IdentityPreconditioner)
    }
}

impl<T: RealField + Copy, P> BiConjugateGradient<T, P> {
    /// Creates a solver with the supplied right preconditioner.
    pub fn with_preconditioner(tol: T, max_iter: usize, preconditioner: P) -> Self {
        Self {
            x: DVector::zeros(0),
            r: DVector::zeros(0),
            r_hat: DVector::zeros(0),
            p: DVector::zeros(0),
            v: DVector::zeros(0),
            s: DVector::zeros(0),
            t: DVector::zeros(0),
            preconditioned: DVector::zeros(0),
            next_x: DVector::zeros(0),
            iter: 0,
            tol,
            max_iter,
            converged: false,
            r_norm: T::zero(),
            r_hat_norm: T::zero(),
            previous_r_dot: T::zero(),
            alpha: T::one(),
            omega: T::one(),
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

    fn buffers(&mut self) -> [&mut DVector<T>; 9] {
        [
            &mut self.x,
            &mut self.r,
            &mut self.r_hat,
            &mut self.p,
            &mut self.v,
            &mut self.s,
            &mut self.t,
            &mut self.preconditioned,
            &mut self.next_x,
        ]
    }

    fn clear_iteration(&mut self) {
        self.iter = 0;
        self.converged = false;
        self.r_norm = T::zero();
        self.r_hat_norm = T::zero();
        self.previous_r_dot = T::zero();
        self.alpha = T::one();
        self.omega = T::one();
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

    fn finish_step<M>(&mut self, a: &M, b: &DVector<T>, mut norm: T) -> bool
    where
        M: SpMatVecMul<T>,
    {
        if !self.next_x.iter().all(|value| value.is_finite()) {
            return self.fail(KrylovError::NonFinite);
        }
        if norm <= self.tol {
            true_residual(a, b, &self.next_x, &mut self.r);
            norm = self.r.norm();
            if !norm.is_finite() {
                return self.fail(KrylovError::NonFinite);
            }
            if norm > self.tol {
                // Restart the recurrence from the true residual.
                self.r_hat.copy_from(&self.r);
                self.r_hat_norm = norm;
                self.previous_r_dot = T::zero();
            }
        } else {
            self.r.copy_from(&self.s);
        }
        std::mem::swap(&mut self.x, &mut self.next_x);
        self.r_norm = norm;
        self.iter += 1;
        self.converged = norm <= self.tol;
        self.converged
    }
}

impl<M, T, P> IterativeSolver<M, DVector<T>, T> for BiConjugateGradient<T, P>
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
        self.r_hat.copy_from(&self.r);
        self.r_norm = self.r.norm();
        self.r_hat_norm = self.r_norm;
        self.initialized = true;
        if !self.r_norm.is_finite() {
            self.error = Some(KrylovError::NonFinite);
        } else {
            self.converged = self.r_norm <= self.tol;
        }
    }

    fn step(&mut self, a: &M, b: &DVector<T>) -> bool {
        if !self.can_step() {
            return self.converged;
        }
        if validate_square_system(a, b, Some(&self.x)).is_err() {
            return self.fail(KrylovError::DimensionMismatch);
        }
        let r_dot = self.r.dot(&self.r_hat);
        if !r_dot.is_finite() {
            return self.fail(KrylovError::NonFinite);
        }
        if r_dot.abs() <= dot_threshold(self.r_norm, self.r_hat_norm) {
            return self.fail(KrylovError::Breakdown(
                "BiCGSTAB residual and shadow residual are orthogonal",
            ));
        }
        if self.previous_r_dot == T::zero() {
            self.p.copy_from(&self.r);
        } else {
            let beta = (r_dot / self.previous_r_dot) * (self.alpha / self.omega);
            if !beta.is_finite() {
                return self.fail(KrylovError::NonFinite);
            }
            self.p.axpy(-self.omega, &self.v, T::one());
            self.p *= beta;
            self.p += &self.r;
        }

        self.preconditioned.copy_from(&self.p);
        self.preconditioner.apply_left(&mut self.preconditioned);
        a.mul_vec_into(&self.preconditioned, &mut self.v);
        let denom = self.r_hat.dot(&self.v);
        if !denom.is_finite() {
            return self.fail(KrylovError::NonFinite);
        }
        if denom.abs() <= dot_threshold(self.r_hat_norm, self.v.norm()) {
            return self.fail(KrylovError::Breakdown("BiCGSTAB step denominator vanished"));
        }
        let alpha = r_dot / denom;
        if !alpha.is_finite() {
            return self.fail(KrylovError::NonFinite);
        }

        self.next_x.copy_from(&self.x);
        self.next_x.axpy(alpha, &self.preconditioned, T::one());
        self.s.copy_from(&self.r);
        self.s.axpy(-alpha, &self.v, T::one());
        let s_norm = self.s.norm();
        if !s_norm.is_finite() {
            return self.fail(KrylovError::NonFinite);
        }
        if s_norm <= self.tol {
            return self.finish_step(a, b, s_norm);
        }

        self.preconditioned.copy_from(&self.s);
        self.preconditioner.apply_left(&mut self.preconditioned);
        a.mul_vec_into(&self.preconditioned, &mut self.t);
        let t_dot_t = self.t.dot(&self.t);
        let t_dot_s = self.t.dot(&self.s);
        if !t_dot_t.is_finite() || !t_dot_s.is_finite() {
            return self.fail(KrylovError::NonFinite);
        }
        // A self dot product has no cancellation. A zero value cannot be divided.
        if t_dot_t <= T::zero() {
            return self.fail(KrylovError::Breakdown(
                "BiCGSTAB stabilization direction vanished",
            ));
        }
        let omega = t_dot_s / t_dot_t;
        if !omega.is_finite() {
            return self.fail(KrylovError::NonFinite);
        }
        if omega == T::zero() || t_dot_s.abs() <= dot_threshold(t_dot_t.sqrt(), s_norm) {
            return self.fail(KrylovError::Breakdown(
                "BiCGSTAB stabilization coefficient vanished",
            ));
        }

        self.next_x.axpy(omega, &self.preconditioned, T::one());
        self.s.axpy(-omega, &self.t, T::one());
        let new_r_norm = self.s.norm();
        if !new_r_norm.is_finite() {
            return self.fail(KrylovError::NonFinite);
        }
        self.previous_r_dot = r_dot;
        self.alpha = alpha;
        self.omega = omega;
        self.finish_step(a, b, new_r_norm)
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
