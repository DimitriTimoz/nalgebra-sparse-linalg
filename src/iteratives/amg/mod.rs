//! Algebraic multigrid (AMG) solver based on classical Ruge-Stüben coarsening.
//!
//! The hierarchy is built once by [`level::setup`]: strength-of-connection
//! graphs, a two-pass Ruge-Stüben coarse/fine splitting, classical
//! interpolation `P`, restriction `R = P^T` and the Galerkin coarse operator
//! `R A P`. The coarsest level is factorized with a dense LU. Every V-cycle
//! smooths with forward (pre) and backward (post) Gauss-Seidel sweeps.
//!
//! Convergence is declared when the absolute residual `||A x - b||_inf` drops
//! to the tolerance.
//!
//! Reference: <https://edoc.unibas.ch/server/api/core/bitstreams/d56e8bdd-9b91-49ec-a8f5-04eff6db51ca/content>

pub mod coarsen;
pub mod graph;
pub mod interpolate;
pub mod level;
pub mod restrict;

use nalgebra_sparse::na::{DVector, RealField};

use super::{CsrMatrix, IterativeSolver, SpMatVecMul, validate_square_system};
use crate::preconditioners::{LinAlgError, LinAlgResult};

/// Default size below which coarsening stops and the level is solved directly.
const DEFAULT_COARSE_SIZE: usize = 16;

/// Computes the Galerkin coarse operator `R * A * P`.
pub fn rap<N>(r: &CsrMatrix<N>, a: &CsrMatrix<N>, p: &CsrMatrix<N>) -> CsrMatrix<N>
where
    N: RealField + Copy,
{
    // Compute A * P first, then R * (A * P).
    let ap = a * p;
    r * &ap
}

/// Writes `A x - b` into `buffer` and returns its infinity norm.
///
/// Returns the first non-finite deviation (`NaN` or infinity) if there is one,
/// so that a diverged iterate never looks converged.
fn residual_amax<T>(a: &CsrMatrix<T>, x: &DVector<T>, b: &DVector<T>, buffer: &mut DVector<T>) -> T
where
    T: RealField + Copy,
{
    a.mul_vec_into(x, buffer);
    let mut norm = T::zero();
    for (r, &bi) in buffer.iter_mut().zip(b.iter()) {
        *r -= bi;
        let deviation = r.abs();
        if norm.is_finite() && (!deviation.is_finite() || deviation > norm) {
            norm = deviation;
        }
    }
    norm
}

/// Solves `A x = b` starting from `x`, overwriting it with the last iterate.
///
/// Returns `true` if the residual reached `tol` within `max_iter` V-cycles.
pub fn solve_with_initial_guess<T>(
    a: CsrMatrix<T>,
    b: &DVector<T>,
    x: &mut DVector<T>,
    max_iter: usize,
    tol: T,
    theta: T,
) -> bool
where
    T: RealField + Copy,
{
    solve_amg_with_initial_guess(&a, b, x, max_iter, tol, theta)
}

/// Solves `A x = b` from a zero initial guess.
///
/// Returns `None` if the solver did not converge within `max_iter` V-cycles.
pub fn solve<T>(
    a: CsrMatrix<T>,
    b: &DVector<T>,
    max_iter: usize,
    tol: T,
    theta: T,
) -> Option<DVector<T>>
where
    T: RealField + Copy,
{
    solve_amg(&a, b, max_iter, tol, theta)
}

/// AMG (Algebraic Multigrid) solver struct that implements the IterativeSolver trait
/// for customizable solving with configurable parameters.
pub struct Amg<T: RealField> {
    pub x: DVector<T>,
    pub tol: T,
    pub theta: T,
    pub max_iter: usize,
    pub iter: usize,
    pub converged: bool,
    pub nu_pre: usize,
    pub nu_post: usize,
    pub n_min: usize,
    hierarchy: Option<level::Hierarchy<T>>,
    workspace: Option<level::Workspace<T>>,
    residual_buffer: DVector<T>,
    last_residual: T,
}

impl<T> Amg<T>
where
    T: RealField + Copy,
{
    /// Creates a new AMG solver with specified parameters
    pub fn new(tol: T, theta: T, max_iter: usize) -> Self {
        Self::with_smoothing(tol, theta, max_iter, 1, 1)
    }

    /// Creates a new AMG solver with custom smoothing parameters
    pub fn with_smoothing(tol: T, theta: T, max_iter: usize, nu_pre: usize, nu_post: usize) -> Self {
        Self {
            x: DVector::zeros(0),
            tol,
            theta,
            max_iter,
            iter: 0,
            converged: false,
            nu_pre,
            nu_post,
            n_min: DEFAULT_COARSE_SIZE,
            hierarchy: None,
            workspace: None,
            residual_buffer: DVector::zeros(0),
            last_residual: T::zero(),
        }
    }

    /// Sets the minimum coarse level size
    pub fn with_coarse_size(mut self, n_min: usize) -> Self {
        self.n_min = n_min;
        self
    }

    /// Sets the pre and post smoothing iterations
    pub fn set_smoothing(&mut self, nu_pre: usize, nu_post: usize) {
        self.nu_pre = nu_pre;
        self.nu_post = nu_post;
    }

    /// Gets the current tolerance
    pub fn tolerance(&self) -> T {
        self.tol
    }

    /// Sets a new tolerance
    pub fn set_tolerance(&mut self, tol: T) {
        self.tol = tol;
    }

    /// Gets the theta parameter for strength-of-connection
    pub fn theta(&self) -> T {
        self.theta
    }

    /// Sets a new theta parameter (requires rebuilding hierarchy)
    pub fn set_theta(&mut self, theta: T) {
        self.theta = theta;
        // Clear hierarchy to force rebuild with new theta
        self.hierarchy = None;
        self.workspace = None;
    }

    /// Gets the minimum coarse level size
    pub fn coarse_size(&self) -> usize {
        self.n_min
    }

    /// Gets the pre-smoothing iterations
    pub fn pre_smoothing(&self) -> usize {
        self.nu_pre
    }

    /// Gets the post-smoothing iterations
    pub fn post_smoothing(&self) -> usize {
        self.nu_post
    }

    /// Checks if the solver has converged
    pub fn has_converged(&self) -> bool {
        self.converged
    }

    /// Gets the number of levels in the AMG hierarchy
    pub fn num_levels(&self) -> usize {
        self.hierarchy.as_ref().map_or(0, |h| h.levels.len())
    }

    /// Get residual norm (absolute maximum) of the current iterate.
    ///
    /// Returns `NaN` or infinity if the residual is not finite.
    pub fn residual_norm(&self, a: &CsrMatrix<T>, b: &DVector<T>) -> T {
        let mut buffer = DVector::zeros(a.nrows());
        residual_amax(a, &self.x, b, &mut buffer)
    }
}

impl<T> IterativeSolver<CsrMatrix<T>, DVector<T>, T> for Amg<T>
where
    T: RealField + Copy,
{
    fn init(&mut self, a: &CsrMatrix<T>, b: &DVector<T>, x0: Option<&DVector<T>>) {
        if validate_square_system(a, b, x0).is_err() {
            self.hard_reset();
            return;
        }
        let n = a.nrows();
        self.x = match x0 {
            Some(x0) => x0.clone(),
            None => DVector::<T>::zeros(n),
        };
        self.residual_buffer = DVector::zeros(n);
        self.iter = 0;
        self.converged = false;
        self.last_residual = T::zero();

        // Build the AMG hierarchy and its V-cycle scratch space.
        let hierarchy = level::setup(a.clone(), self.theta, self.n_min);
        self.workspace = Some(hierarchy.workspace());
        self.hierarchy = Some(hierarchy);
    }

    fn step(&mut self, a: &CsrMatrix<T>, b: &DVector<T>) -> bool {
        let n = a.nrows();
        if a.ncols() != n || b.len() != n || self.x.len() != n || self.residual_buffer.len() != n {
            return false;
        }
        let (Some(hierarchy), Some(workspace)) = (self.hierarchy.as_ref(), self.workspace.as_mut())
        else {
            return false;
        };

        // The initial guess may already solve the system.
        if self.iter == 0 {
            self.last_residual = residual_amax(a, &self.x, b, &mut self.residual_buffer);
            self.converged = self.last_residual.is_finite() && self.last_residual <= self.tol;
            if self.converged || !self.last_residual.is_finite() {
                return self.converged;
            }
        }

        let smoothing = level::Smoothing {
            nu_pre: self.nu_pre,
            nu_post: self.nu_post,
        };
        hierarchy.vcycle(b, &mut self.x, workspace, smoothing);
        self.iter += 1;

        let residual_norm = residual_amax(a, &self.x, b, &mut self.residual_buffer);
        log::debug!("AMG iteration {}: residual norm = {}", self.iter, residual_norm);
        self.last_residual = residual_norm;
        self.converged = residual_norm.is_finite() && residual_norm <= self.tol;
        self.converged
    }

    fn solve_iterations(&mut self, a: &CsrMatrix<T>, b: &DVector<T>, max_iter: usize) -> bool {
        if self.hierarchy.is_none()
            || validate_square_system(a, b, Some(&self.x)).is_err()
            || self.residual_buffer.len() != b.len()
        {
            return false;
        }
        if max_iter == 0 {
            self.last_residual = residual_amax(a, &self.x, b, &mut self.residual_buffer);
            self.converged = self.last_residual.is_finite() && self.last_residual <= self.tol;
            return self.converged;
        }
        for _ in 0..max_iter {
            if self.step(a, b) {
                return true;
            }
            if !self.last_residual.is_finite() {
                break;
            }
        }
        false
    }

    fn reset(&mut self) {
        self.x.fill(T::zero());
        self.residual_buffer.fill(T::zero());
        self.iter = 0;
        self.converged = false;
        self.last_residual = T::zero();
        // Keep hierarchy for reuse
    }

    fn hard_reset(&mut self) {
        self.x = DVector::<T>::zeros(0);
        self.residual_buffer = DVector::<T>::zeros(0);
        self.iter = 0;
        self.converged = false;
        self.last_residual = T::zero();
        self.hierarchy = None;
        self.workspace = None;
    }

    fn soft_reset(&mut self) {
        self.reset();
    }

    fn solution(&self) -> &DVector<T> {
        &self.x
    }

    fn iterations(&self) -> usize {
        self.iter
    }
}

/// Convenience function to create an AMG solver with default parameters
/// and solve the linear system Ax = b.
pub fn solve_amg<T>(
    a: &CsrMatrix<T>,
    b: &DVector<T>,
    max_iter: usize,
    tol: T,
    theta: T,
) -> Option<DVector<T>>
where
    T: RealField + Copy,
{
    try_solve_amg(a, b, max_iter, tol, theta).ok()
}

/// Convenience function to create an AMG solver with default parameters
/// and solve with an initial guess.
pub fn solve_amg_with_initial_guess<T>(
    a: &CsrMatrix<T>,
    b: &DVector<T>,
    x: &mut DVector<T>,
    max_iter: usize,
    tol: T,
    theta: T,
) -> bool
where
    T: RealField + Copy,
{
    if validate_square_system(a, b, Some(x)).is_err() {
        return false;
    }
    let mut solver = Amg::new(tol, theta, max_iter);
    solver.init(a, b, Some(x));
    let converged = solver.solve_iterations(a, b, max_iter);
    *x = solver.x;
    converged
}

/// Like [`solve_amg`], but reports failures as errors.
///
/// Reports [`LinAlgError::DimensionMismatch`] for incompatible dimensions,
/// [`LinAlgError::NonFinite`] for non-finite inputs or iterates, and
/// [`LinAlgError::MaxIterationsReached`] when the solver exhausts the cycle budget.
pub fn try_solve_amg<T>(
    a: &CsrMatrix<T>,
    b: &DVector<T>,
    max_iter: usize,
    tol: T,
    theta: T,
) -> LinAlgResult<DVector<T>>
where
    T: RealField + Copy,
{
    validate_square_system(a, b, None)?;
    if !a.values().iter().chain(b.iter()).all(|v| v.is_finite()) {
        return Err(LinAlgError::NonFinite);
    }

    let mut solver = Amg::new(tol, theta, max_iter);
    solver.init(a, b, None);
    if solver.solve_iterations(a, b, max_iter) {
        Ok(solver.x)
    } else if !solver.last_residual.is_finite() || solver.x.iter().any(|v| !v.is_finite()) {
        Err(LinAlgError::NonFinite)
    } else {
        Err(LinAlgError::MaxIterationsReached)
    }
}

/// Like [`solve`], but reports failures as errors. See [`try_solve_amg`].
pub fn try_solve<T>(
    a: CsrMatrix<T>,
    b: &DVector<T>,
    max_iter: usize,
    tol: T,
    theta: T,
) -> LinAlgResult<DVector<T>>
where
    T: RealField + Copy,
{
    try_solve_amg(&a, b, max_iter, tol, theta)
}

#[cfg(test)]
mod tests {
    use crate::iteratives::amg::{coarsen::Mark, graph::strength_graph, interpolate::build_p};

    use super::*;
    use approx::assert_relative_eq;
    use nalgebra_sparse::coo::CooMatrix;

    /// 1-D Poisson: 2 on the diagonal, −1 on neighbours.
    fn poisson_1d(n: usize) -> CsrMatrix<f64> {
        let mut coo = CooMatrix::new(n, n);
        for i in 0..n {
            coo.push(i, i, 2.0);
            if i + 1 < n {
                coo.push(i, i + 1, -1.0);
                coo.push(i + 1, i, -1.0);
            }
        }
        CsrMatrix::from(&coo)
    }

    #[test]
    fn graph_neighbours() {
        let a = poisson_1d(5);
        let g = strength_graph(&a, 0.0);
        assert_eq!(g[0], [1]);
        assert_eq!(g[2], [1, 3]);
    }

    #[test]
    fn coarsen_basic() {
        let a = poisson_1d(6);
        let (marks, coarse_of) = coarsen::coarsen(&a, 0.0);
        let n_c = marks.iter().filter(|m| matches!(m, Mark::C)).count();
        let n_f = marks.iter().filter(|m| matches!(m, Mark::F)).count();
        assert!(n_c >= 1 && n_f >= 1);
        for (i, m) in marks.iter().enumerate() {
            match m {
                Mark::C => assert!(coarse_of[i] < n_c),
                Mark::F => assert_eq!(coarse_of[i], usize::MAX),
                _ => unreachable!(),
            }
        }
    }

    #[test]
    fn p_shape_and_identity() {
        let a = poisson_1d(8);
        let (marks, coarse_of) = coarsen::coarsen(&a, 0.0);
        let s = strength_graph(&a, 0.0);
        let p = build_p(&a, &marks, &coarse_of, &s);

        assert_eq!(p.nrows(), a.nrows());
        let n_c = marks.iter().filter(|m| matches!(m, Mark::C)).count();
        assert_eq!(p.ncols(), n_c);

        for (i, m) in marks.iter().enumerate() {
            if matches!(m, Mark::C) {
                let j = coarse_of[i];
                let row = p.row(i);
                assert_eq!(row.nnz(), 1);
                assert_eq!(row.col_indices()[0], j);
                assert_relative_eq!(row.values()[0], 1.0);
            }
        }
    }

    #[test]
    fn amg_solver_struct() {
        let a = poisson_1d(20);
        let b = DVector::from_vec(vec![1.0; 20]);
        
        // Test with struct-based solver
        let mut solver = Amg::new(1e-6, 0.25, 100);
        solver.init(&a, &b, None);
        
        let converged = solver.solve_iterations(&a, &b, 100);
        assert!(converged, "AMG solver should converge");
        assert!(solver.iterations() > 0, "Should perform at least one iteration");
        
        // Verify solution quality
        let residual = &a * solver.solution() - &b;
        let residual_norm = residual.amax();
        assert!(residual_norm <= 1e-6, "Residual should be below tolerance");
    }

    #[test]
    fn amg_solver_with_custom_smoothing() {
        let a = poisson_1d(16);
        let b = DVector::from_vec(vec![1.0; 16]);
        
        // Test with custom smoothing parameters
        let mut solver = Amg::with_smoothing(1e-6, 0.25, 50, 2, 2);
        assert_eq!(solver.nu_pre, 2);
        assert_eq!(solver.nu_post, 2);
        
        solver.init(&a, &b, None);
        let converged = solver.solve_iterations(&a, &b, 50);
        assert!(converged, "AMG solver with custom smoothing should converge");
    }

    #[test]
    fn amg_convenience_functions() {
        let a = poisson_1d(12);
        let b = DVector::from_vec(vec![1.0; 12]);
        
        // Test convenience function
        let solution = solve_amg(&a, &b, 100, 1e-6, 0.25);
        assert!(solution.is_some(), "Convenience function should return a solution");
        
        // Test with initial guess
        let mut x = DVector::zeros(12);
        let converged = solve_amg_with_initial_guess(&a, &b, &mut x, 100, 1e-6, 0.25);
        assert!(converged, "Convenience function with initial guess should converge");
    }

    #[test]
    fn amg_customization_methods() {
        let mut solver = Amg::new(1e-6, 0.25, 100);
        
        // Test getters
        assert_eq!(solver.tolerance(), 1e-6);
        assert_eq!(solver.theta(), 0.25);
        assert_eq!(solver.coarse_size(), 16);
        assert_eq!(solver.pre_smoothing(), 1);
        assert_eq!(solver.post_smoothing(), 1);
        assert!(!solver.has_converged());
        assert_eq!(solver.num_levels(), 0);
        
        // Test setters
        solver.set_tolerance(1e-8);
        assert_eq!(solver.tolerance(), 1e-8);
        
        solver.set_theta(0.5);
        assert_eq!(solver.theta(), 0.5);
        
        solver.set_smoothing(3, 2);
        assert_eq!(solver.pre_smoothing(), 3);
        assert_eq!(solver.post_smoothing(), 2);
    }

    #[test] 
    fn amg_hierarchy_info() {
        let a = poisson_1d(20);
        let b = DVector::from_vec(vec![1.0; 20]);
        
        let mut solver = Amg::new(1e-6, 0.25, 100);
        solver.init(&a, &b, None);
        
        // After initialization, hierarchy should be built
        assert!(solver.num_levels() >= 2, "Hierarchy should be multi-level after init");
        
        // Test theta change clears hierarchy
        solver.set_theta(0.1);
        solver.init(&a, &b, None);
        assert!(solver.num_levels() >= 2, "Hierarchy should be rebuilt after theta change");
    }

    #[test]
    fn strength_ignores_positive_off_diagonals() {
        // Row 0 has a negative and a positive off-diagonal: only the negative
        // one can be strong. Row 1 has no negative entry and falls back to |a_ij|.
        let mut coo = CooMatrix::new(3, 3);
        coo.push(0, 0, 4.0);
        coo.push(0, 1, -1.0);
        coo.push(0, 2, 3.0);
        coo.push(1, 0, 3.0);
        coo.push(1, 1, 4.0);
        coo.push(1, 2, 1.0);
        coo.push(2, 0, f64::NAN);
        coo.push(2, 2, 1.0);
        let a = CsrMatrix::from(&coo);

        for theta in [0.0, 0.25] {
            let (s, s_t) = graph::build_strength_graphs(&a, theta);
            assert_eq!(s[0], [1]);
            assert_eq!(s[1], [0, 2]);
            assert!(s[2].is_empty());
            assert_eq!(s_t[0], [1]);
            assert_eq!(s_t[1], [0]);
            assert_eq!(s_t[2], [1]);
        }
    }

    #[test]
    fn every_fine_point_has_a_strong_coarse_neighbour() {
        let a = poisson_1d(31);
        let (s, s_t) = graph::build_strength_graphs(&a, 0.25);
        let (marks, coarse_of) = coarsen::coarsen_with_graphs(&s, &s_t);
        for (i, m) in marks.iter().enumerate() {
            match m {
                Mark::C => assert_ne!(coarse_of[i], usize::MAX),
                Mark::F => assert!(s[i].iter().any(|&j| marks[j] == Mark::C)),
                Mark::Unmarked => panic!("point {i} left unmarked"),
            }
        }
    }

    #[test]
    fn unsupported_fine_coupling_promotes_a_coarse_point() {
        let s = vec![vec![], vec![2, 3], vec![0], vec![]];
        let s_t = vec![vec![2], vec![], vec![1], vec![1]];
        let (marks, coarse_of) = coarsen::coarsen_with_graphs(&s, &s_t);

        assert_eq!(marks, [Mark::C, Mark::F, Mark::C, Mark::C]);
        assert_eq!(coarse_of, [0, usize::MAX, 2, 1]);
    }

    #[test]
    fn smoothers_run_exact_sweeps() {
        let a = poisson_1d(4);
        let b = DVector::from_vec(vec![1.0; 4]);
        let inv_diag = vec![0.5; 4];
        let mut x = DVector::zeros(4);
        level::smooth_forward(&a, &inv_diag, &b, &mut x, 1);
        assert_eq!(x.as_slice(), &[0.5, 0.75, 0.875, 0.9375]);

        let mut y = DVector::zeros(4);
        level::smooth_backward(&a, &inv_diag, &b, &mut y, 1);
        assert_eq!(y.as_slice(), &[0.9375, 0.875, 0.75, 0.5]);
    }

    #[test]
    fn try_solve_reports_errors() {
        let a = poisson_1d(30);
        let short = DVector::from_vec(vec![1.0; 29]);
        assert_eq!(
            try_solve_amg(&a, &short, 50, 1e-8, 0.25),
            Err(LinAlgError::DimensionMismatch)
        );
        assert_eq!(
            try_solve_amg(&a, &DVector::from_vec(vec![1.0; 30]), 0, 1e-8, 0.25),
            Err(LinAlgError::MaxIterationsReached)
        );
        let x = try_solve(a.clone(), &DVector::from_vec(vec![1.0; 30]), 50, 1e-8, 0.25).unwrap();
        assert!((&a * &x - DVector::from_vec(vec![1.0; 30])).amax() <= 1e-8);
    }
}
