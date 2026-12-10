#![cfg(feature = "amg")]

use approx::assert_relative_eq;
use nalgebra_sparse_linalg::iteratives::IterativeSolver;
use nalgebra_sparse_linalg::iteratives::amg::coarsen::{Mark, coarsen_with_graphs};
use nalgebra_sparse_linalg::iteratives::amg::graph::build_strength_graphs;
use nalgebra_sparse_linalg::iteratives::amg::interpolate::build_p;
use nalgebra_sparse_linalg::iteratives::amg::restrict::build_r;
use nalgebra_sparse_linalg::iteratives::amg::{
    Amg, rap, solve, solve_amg, solve_amg_with_initial_guess, try_solve, try_solve_amg,
};
use nalgebra_sparse_linalg::na_sparse::coo::CooMatrix;
use nalgebra_sparse_linalg::na_sparse::na::RealField;
use nalgebra_sparse_linalg::{CsrMatrix, DVector, LinAlgError};

const THETA: f64 = 0.25;

fn scalar<T: RealField>(value: f64) -> T {
    T::from_f64(value).unwrap()
}

/// Tridiagonal matrix with `diag` on the diagonal and `off` on both neighbors.
fn tridiagonal<T: RealField + Copy>(n: usize, diag: f64, off: f64) -> CsrMatrix<T> {
    let mut coo = CooMatrix::new(n, n);
    for i in 0..n {
        coo.push(i, i, scalar::<T>(diag));
        if i + 1 < n {
            coo.push(i, i + 1, scalar::<T>(off));
            coo.push(i + 1, i, scalar::<T>(off));
        }
    }
    CsrMatrix::from(&coo)
}

/// 1D Poisson matrix: 2 on the diagonal, -1 on the neighbors.
fn poisson_1d<T: RealField + Copy>(n: usize) -> CsrMatrix<T> {
    tridiagonal(n, 2.0, -1.0)
}

/// 2D 5-point Laplacian on an `m x m` grid with Dirichlet boundaries.
fn poisson_2d<T: RealField + Copy>(m: usize) -> CsrMatrix<T> {
    let mut coo = CooMatrix::new(m * m, m * m);
    for i in 0..m {
        for j in 0..m {
            let k = i * m + j;
            coo.push(k, k, scalar::<T>(4.0));
            if i > 0 {
                coo.push(k, k - m, scalar::<T>(-1.0));
            }
            if i + 1 < m {
                coo.push(k, k + m, scalar::<T>(-1.0));
            }
            if j > 0 {
                coo.push(k, k - 1, scalar::<T>(-1.0));
            }
            if j + 1 < m {
                coo.push(k, k + 1, scalar::<T>(-1.0));
            }
        }
    }
    CsrMatrix::from(&coo)
}

/// A smooth, strictly positive reference solution.
fn reference_solution<T: RealField + Copy>(n: usize) -> DVector<T> {
    DVector::from_fn(n, |i, _| scalar::<T>((0.1 * i as f64).sin() + 1.0))
}

/// Builds the hierarchy and runs at most `max_iter` V-cycles from zero.
fn run<T: RealField + Copy>(
    a: &CsrMatrix<T>,
    b: &DVector<T>,
    tol: T,
    theta: T,
    max_iter: usize,
) -> (Amg<T>, bool) {
    let mut solver = Amg::new(tol, theta, max_iter);
    solver.init(a, b, None);
    let converged = solver.solve_iterations(a, b, max_iter);
    (solver, converged)
}

fn entry(m: &CsrMatrix<f64>, i: usize, j: usize) -> f64 {
    m.get_entry(i, j).map_or(0.0, |e| e.into_value())
}

fn row_sum(p: &CsrMatrix<f64>, i: usize) -> f64 {
    p.row(i).values().iter().sum()
}

#[test]
fn multilevel_1d_poisson_converges_independently_of_size() {
    for n in [50usize, 200, 500] {
        let a = poisson_1d::<f64>(n);
        let x_true = reference_solution::<f64>(n);
        let b = &a * &x_true;

        let (solver, converged) = run(&a, &b, 1e-8, THETA, 24);

        assert!(solver.num_levels() >= 3, "n = {n}: {} levels", solver.num_levels());
        assert!(converged, "n = {n} did not converge");
        assert!(solver.iterations() < 25, "n = {n}: {} cycles", solver.iterations());
        assert!(solver.residual_norm(&a, &b) < 1e-8);
        assert!((solver.solution() - &x_true).amax() < 1e-6);
    }
}

#[test]
fn multilevel_2d_poisson_converges_independently_of_size() {
    for m in [10usize, 20, 30] {
        let n = m * m;
        let a = poisson_2d::<f64>(m);
        let x_true = reference_solution::<f64>(n);
        let b = &a * &x_true;

        let (solver, converged) = run(&a, &b, 1e-8, THETA, 29);

        assert!(solver.num_levels() >= 3, "{m}x{m}: {} levels", solver.num_levels());
        assert!(converged, "{m}x{m} did not converge");
        assert!(solver.iterations() < 30, "{m}x{m}: {} cycles", solver.iterations());
        assert!(solver.residual_norm(&a, &b) < 1e-8);
        assert!((solver.solution() - &x_true).amax() < 1e-6);
    }
}

#[test]
fn large_rhs_is_not_frozen_at_zero() {
    // Regression: an adaptive tolerance derived from the residual used to make
    // the smoothers stop immediately for large right-hand sides, leaving x = 0.
    let a = poisson_1d::<f64>(50);
    for (value, tol) in [(2001.0, 1e-6), (1e6, 1e-4)] {
        let b = DVector::from_element(50, value);
        let (solver, converged) = run(&a, &b, tol, THETA, 60);

        assert!(converged, "b = {value} did not converge");
        assert!(solver.iterations() > 0);
        assert!(solver.solution().iter().all(|&v| v > 0.0), "b = {value}: x stayed at zero");
        assert!(solver.residual_norm(&a, &b) <= tol);
    }
}

#[test]
fn small_system_is_solved_directly_in_one_cycle() {
    let a = poisson_1d::<f64>(10);
    let b = DVector::from_element(10, 1.0);
    let (solver, converged) = run(&a, &b, 1e-10, THETA, 5);
    assert!(converged);
    assert_eq!(solver.num_levels(), 1);
    assert_eq!(solver.iterations(), 1);
}

#[test]
fn singular_coarsest_level_falls_back_to_smoothing() {
    let mut coo = CooMatrix::new(2, 2);
    coo.push(0, 0, 2.0);
    let a = CsrMatrix::from(&coo);
    let b = DVector::from_vec(vec![4.0, 0.0]);

    let (solver, converged) = run(&a, &b, 1e-12, THETA, 1);
    assert!(converged);
    assert_eq!(solver.num_levels(), 1);
    assert_eq!(solver.iterations(), 1);
    assert_eq!(solver.solution().as_slice(), &[2.0, 0.0]);
}

#[test]
fn dirichlet_boundary_interpolation_weight_is_one_half() {
    let n = 20;
    let a = poisson_1d::<f64>(n);
    let (s, s_t) = build_strength_graphs(&a, THETA);
    let (marks, coarse_of) = coarsen_with_graphs(&s, &s_t);
    let p = build_p(&a, &marks, &coarse_of, &s);

    // Node 0 is a fine point whose only strong coarse neighbor is node 1.
    assert_eq!(marks[0], Mark::F);
    let row = p.row(0);
    assert_eq!(row.nnz(), 1);
    assert_eq!(row.col_indices()[0], coarse_of[1]);
    assert_relative_eq!(row.values()[0], 0.5);

    // Interior fine points interpolate linearly.
    for (i, &mark) in marks.iter().enumerate().take(n - 1).skip(1) {
        if mark == Mark::F {
            assert_eq!(p.row(i).nnz(), 2);
            for &w in p.row(i).values() {
                assert_relative_eq!(w, 0.5);
            }
        }
    }

    // The Galerkin operator keeps the 1D stencil at the Dirichlet boundary
    // (1.0 rather than the 1.5 produced by a boundary weight of 1).
    let r = build_r(&a, &p);
    let a_c = rap(&r, &a, &p);
    assert_eq!(a_c.nrows(), p.ncols());
    assert_relative_eq!(entry(&a_c, 0, 0), 1.0);
    assert_relative_eq!(entry(&a_c, 0, 1), -0.5);
    assert_relative_eq!(entry(&a_c, 1, 0), -0.5);
    assert_relative_eq!(entry(&a_c, 1, 1), 1.0);
    assert_relative_eq!(entry(&a_c, 1, 2), -0.5);
}

#[test]
fn interpolation_reproduces_constants_in_the_interior() {
    let n = 21;
    let a = poisson_1d::<f64>(n);
    let (s, s_t) = build_strength_graphs(&a, THETA);
    let (marks, coarse_of) = coarsen_with_graphs(&s, &s_t);
    let p = build_p(&a, &marks, &coarse_of, &s);

    for i in 1..n - 1 {
        assert_relative_eq!(row_sum(&p, i), 1.0, epsilon = 1e-12);
    }
    // Boundary rows keep the Dirichlet information: only half of the mass
    // comes from the coarse grid.
    for i in [0, n - 1] {
        if marks[i] == Mark::F {
            assert_relative_eq!(row_sum(&p, i), 0.5, epsilon = 1e-12);
        }
    }
}

#[test]
fn classical_interpolation_distributes_strong_fine_couplings() {
    let marks = [Mark::F, Mark::C, Mark::C, Mark::F, Mark::C];
    let coarse_of = [usize::MAX, 0, 1, usize::MAX, 2];

    for (fine_couplings, weights) in [
        ([-3.0, -1.0], [7.0 / 17.0, 9.0 / 17.0]),
        ([-3.0, 3.0], [4.0 / 13.0, 8.0 / 13.0]),
    ] {
        let mut coo = CooMatrix::new(5, 5);
        for (i, j, v) in [
            (0, 0, 9.0),
            (0, 1, -2.0),
            (0, 2, -4.0),
            (0, 3, -2.0),
            (0, 4, -0.5),
            (3, 1, fine_couplings[0]),
            (3, 2, fine_couplings[1]),
            (3, 3, 8.0),
        ] {
            coo.push(i, j, v);
        }
        let a = CsrMatrix::from(&coo);
        let (s, _) = build_strength_graphs(&a, 0.5);
        let p = build_p(&a, &marks, &coarse_of, &s);

        assert_eq!(p.row(0).col_indices(), &[0, 1]);
        assert_relative_eq!(entry(&p, 0, 0), weights[0]);
        assert_relative_eq!(entry(&p, 0, 1), weights[1]);
    }
}

#[test]
fn interpolation_of_decoupled_and_zero_diagonal_points_is_finite() {
    // Fine point 1 has no connection at all: its row must stay empty instead of
    // coupling to coarse column 0.
    let mut coo = CooMatrix::new(3, 3);
    coo.push(0, 0, 2.0);
    coo.push(2, 2, 2.0);
    let a = CsrMatrix::<f64>::from(&coo);
    let s = vec![Vec::new(), Vec::new(), Vec::new()];
    let marks = [Mark::C, Mark::F, Mark::C];
    let coarse_of = [0, usize::MAX, 1];
    let p = build_p(&a, &marks, &coarse_of, &s);
    assert_eq!((p.nrows(), p.ncols()), (3, 2));
    assert_eq!(p.row(1).nnz(), 0);
    assert_eq!(p.nnz(), 2);

    // Fine point 1 has no stored diagonal entry (an implicit zero): the modified
    // diagonal vanishes, so there must be no division by zero.
    let mut coo = CooMatrix::new(3, 3);
    coo.push(0, 0, 2.0);
    coo.push(0, 1, -1.0);
    coo.push(1, 0, -1.0);
    coo.push(1, 2, -1.0);
    coo.push(2, 1, -1.0);
    coo.push(2, 2, 2.0);
    let a = CsrMatrix::<f64>::from(&coo);
    let (s, _) = build_strength_graphs(&a, THETA);
    let p = build_p(&a, &marks, &coarse_of, &s);
    assert_eq!(p.row(1).nnz(), 0);
    assert!(p.values().iter().all(|v| v.is_finite()));

    // A stored zero diagonal behaves the same way.
    coo.push(1, 1, 0.0);
    let a = CsrMatrix::<f64>::from(&coo);
    let p = build_p(&a, &marks, &coarse_of, &s);
    assert_eq!(p.row(1).nnz(), 0);
    assert!(p.values().iter().all(|v| v.is_finite()));
}

#[test]
fn isolated_nodes_and_positive_couplings_still_converge() {
    // A Poisson block plus decoupled nodes.
    let n = 30;
    let extra = 5;
    let mut coo = CooMatrix::new(n + extra, n + extra);
    let poisson = poisson_1d::<f64>(n);
    for (i, row) in poisson.row_iter().enumerate() {
        for (&j, &v) in row.col_indices().iter().zip(row.values()) {
            coo.push(i, j, v);
        }
    }
    for i in n..n + extra {
        coo.push(i, i, 3.0);
    }
    let a = CsrMatrix::from(&coo);
    let b = DVector::from_element(n + extra, 1.0);
    let (solver, converged) = run(&a, &b, 1e-8, THETA, 30);
    assert!(converged);
    assert!(solver.solution().iter().all(|v| v.is_finite()));
    assert!(solver.residual_norm(&a, &b) <= 1e-8);

    // Diagonally dominant matrix with positive off-diagonals.
    let a = tridiagonal::<f64>(100, 4.0, 1.0);
    let b = DVector::from_element(100, 1.0);
    let (solver, converged) = run(&a, &b, 1e-8, THETA, 30);
    assert!(converged);
    assert!(solver.residual_norm(&a, &b) <= 1e-8);
}

#[test]
fn f32_poisson_1d_and_2d_converge() {
    let a = poisson_1d::<f32>(40);
    let b = DVector::from_element(40, 1.0f32);
    let (solver, converged) = run(&a, &b, 1e-3f32, THETA as f32, 40);
    assert!(converged);
    assert!(solver.num_levels() >= 2);
    assert!(solver.residual_norm(&a, &b) <= 1e-3);

    let a = poisson_2d::<f32>(8);
    let b = DVector::from_element(64, 1.0f32);
    let (solver, converged) = run(&a, &b, 1e-3f32, THETA as f32, 40);
    assert!(converged);
    assert!(solver.num_levels() >= 2);
    assert!(solver.residual_norm(&a, &b) <= 1e-3);
}

#[test]
fn negative_rhs_gives_negative_solution() {
    let a = poisson_1d::<f64>(40);
    let b = DVector::from_element(40, -5.0);
    let x = solve_amg(&a, &b, 50, 1e-8, THETA).expect("should converge");
    assert!(x.iter().all(|&v| v < 0.0));
    assert!((&a * &x - &b).amax() <= 1e-8);
}

#[test]
fn zero_rhs_needs_no_cycle() {
    let a = poisson_1d::<f64>(60);
    let b = DVector::zeros(60);
    let (solver, converged) = run(&a, &b, 1e-8, THETA, 10);
    assert!(converged);
    assert!(solver.has_converged());
    assert_eq!(solver.iterations(), 0);
    assert!(solver.solution().iter().all(|&v| v == 0.0));
    assert_eq!(try_solve_amg(&a, &b, 0, 1e-8, THETA), Ok(b.clone()));
}

#[test]
fn warm_start_needs_fewer_cycles() {
    let n = 200;
    let a = poisson_1d::<f64>(n);
    let x_true = reference_solution::<f64>(n);
    let b = &a * &x_true;

    let (cold, converged) = run(&a, &b, 1e-8, THETA, 50);
    assert!(converged);

    let x0 = &x_true * 0.99;
    let mut warm = Amg::new(1e-8, THETA, 50);
    warm.init(&a, &b, Some(&x0));
    assert!(warm.solve_iterations(&a, &b, 50));
    assert!(warm.iterations() < cold.iterations());
    assert!((warm.solution() - &x_true).amax() < 1e-6);

    // The exact solution is recognized without any cycle.
    let mut exact = Amg::new(1e-8, THETA, 50);
    exact.init(&a, &b, Some(&x_true));
    assert!(exact.solve_iterations(&a, &b, 50));
    assert_eq!(exact.iterations(), 0);
}

#[test]
fn convenience_functions_solve_the_system() {
    let n = 100;
    let a = poisson_1d::<f64>(n);
    let x_true = reference_solution::<f64>(n);
    let b = &a * &x_true;

    let x = solve(a.clone(), &b, 50, 1e-8, THETA).expect("solve should converge");
    assert!((&x - &x_true).amax() < 1e-6);

    let mut x = &x_true * 0.5;
    assert!(solve_amg_with_initial_guess(&a, &b, &mut x, 50, 1e-8, THETA));
    assert!((&x - &x_true).amax() < 1e-6);

    // Not enough cycles: reported as non-convergence.
    assert!(solve_amg(&a, &b, 1, 1e-14, THETA).is_none());
}

#[test]
fn reset_reuses_the_hierarchy_for_a_second_rhs() {
    let n = 100;
    let a = poisson_1d::<f64>(n);
    let b1 = DVector::from_element(n, 1.0);
    let b2 = DVector::from_fn(n, |i, _| (0.3 * i as f64).cos());

    let mut solver = Amg::new(1e-8, THETA, 50);
    solver.init(&a, &b1, None);
    assert!(solver.solve_iterations(&a, &b1, 50));
    let levels = solver.num_levels();
    assert!(levels > 0);

    solver.reset();
    assert_eq!(solver.iterations(), 0);
    assert!(!solver.has_converged());
    assert_eq!(solver.num_levels(), levels);
    assert!(solver.solution().iter().all(|&v| v == 0.0));

    assert!(solver.solve_iterations(&a, &b2, 50));
    assert_eq!(solver.num_levels(), levels);
    let fresh = solve_amg(&a, &b2, 50, 1e-8, THETA).expect("fresh solve should converge");
    assert!((solver.solution() - &fresh).amax() < 1e-5);

    solver.soft_reset();
    assert_eq!(solver.num_levels(), levels);
    assert!(solver.solve_iterations(&a, &b1, 50));
    assert!(solver.residual_norm(&a, &b1) <= 1e-8);
}

#[test]
fn hard_reset_drops_the_hierarchy() {
    let n = 100;
    let a = poisson_1d::<f64>(n);
    let b = DVector::from_element(n, 1.0);

    let mut solver = Amg::new(1e-8, THETA, 50);
    solver.init(&a, &b, None);
    assert!(solver.solve_iterations(&a, &b, 50));
    assert!(solver.num_levels() > 0);

    solver.hard_reset();
    assert_eq!(solver.num_levels(), 0);
    assert_eq!(solver.iterations(), 0);
    assert_eq!(solver.solution().len(), 0);
    assert!(!solver.has_converged());
    // Without a hierarchy there is nothing to iterate.
    assert!(!solver.step(&a, &b));

    solver.init(&a, &b, None);
    assert!(solver.solve_iterations(&a, &b, 50));
    assert!(solver.residual_norm(&a, &b) <= 1e-8);
}

#[test]
fn parameters_can_be_changed() {
    let n = 100;
    let a = poisson_1d::<f64>(n);
    let b = DVector::from_element(n, 1.0);

    // Theta: changing it invalidates the hierarchy.
    let mut solver = Amg::new(1e-8, THETA, 60);
    solver.init(&a, &b, None);
    assert!(solver.num_levels() > 0);
    solver.set_theta(0.5);
    assert_eq!(solver.theta(), 0.5);
    assert_eq!(solver.num_levels(), 0);
    solver.init(&a, &b, None);
    assert!(solver.num_levels() > 0);
    assert!(solver.solve_iterations(&a, &b, 60));

    // Smoothing.
    let mut solver = Amg::new(1e-8, THETA, 60);
    solver.set_smoothing(2, 2);
    assert_eq!((solver.pre_smoothing(), solver.post_smoothing()), (2, 2));
    solver.init(&a, &b, None);
    assert!(solver.solve_iterations(&a, &b, 60));
    let heavy = solver.iterations();
    let (light, converged) = run(&a, &b, 1e-8, THETA, 60);
    assert!(converged);
    assert!(heavy <= light.iterations());

    let mut solver = Amg::with_smoothing(1e-8, THETA, 60, 2, 3);
    assert_eq!((solver.nu_pre, solver.nu_post), (2, 3));
    solver.init(&a, &b, None);
    assert!(solver.solve_iterations(&a, &b, 60));

    // Tolerance.
    solver.set_tolerance(1e-4);
    assert_eq!(solver.tolerance(), 1e-4);

    // Coarse size: a smaller coarsest level means a deeper hierarchy.
    let mut deep = Amg::new(1e-8, THETA, 60).with_coarse_size(8);
    assert_eq!(deep.coarse_size(), 8);
    deep.init(&a, &b, None);
    let (shallow, _) = run(&a, &b, 1e-8, THETA, 60);
    assert!(deep.num_levels() >= shallow.num_levels());
    assert!(deep.solve_iterations(&a, &b, 60));
    assert!(deep.residual_norm(&a, &b) <= 1e-8);
}

#[test]
fn diagonal_matrix_is_a_single_level_solved_in_one_cycle() {
    let n = 50;
    let mut coo = CooMatrix::new(n, n);
    for i in 0..n {
        coo.push(i, i, 1.0 + i as f64);
    }
    let a = CsrMatrix::from(&coo);
    let b = DVector::from_element(n, 1.0);

    let (solver, converged) = run(&a, &b, 1e-12, THETA, 5);
    assert!(converged);
    assert_eq!(solver.num_levels(), 1);
    assert_eq!(solver.iterations(), 1);
    for i in 0..n {
        assert_relative_eq!(solver.solution()[i], 1.0 / (1.0 + i as f64), epsilon = 1e-12);
    }
}

#[test]
fn try_solve_reports_errors() {
    let a = poisson_1d::<f64>(30);

    // Mismatched right-hand side.
    let short = DVector::from_element(29, 1.0);
    assert_eq!(
        try_solve_amg(&a, &short, 50, 1e-8, THETA),
        Err(LinAlgError::DimensionMismatch)
    );
    assert_eq!(
        try_solve(a.clone(), &short, 50, 1e-8, THETA),
        Err(LinAlgError::DimensionMismatch)
    );

    // Rectangular matrix.
    let rectangular = CsrMatrix::<f64>::zeros(3, 4);
    assert_eq!(
        try_solve_amg(&rectangular, &DVector::zeros(3), 50, 1e-8, THETA),
        Err(LinAlgError::DimensionMismatch)
    );

    // Success.
    let b = DVector::from_element(30, 1.0);
    let x = try_solve_amg(&a, &b, 50, 1e-8, THETA).expect("should converge");
    assert!((&a * &x - &b).amax() <= 1e-8);
    assert!(try_solve(a.clone(), &b, 50, 1e-8, THETA).is_ok());

    // Not enough cycles.
    let a_big = poisson_1d::<f64>(200);
    let b_big = DVector::from_element(200, 1.0);
    assert_eq!(
        try_solve_amg(&a_big, &b_big, 1, 1e-12, THETA),
        Err(LinAlgError::MaxIterationsReached)
    );

    // Non-finite input.
    let mut bad = DVector::from_element(30, 1.0);
    bad[3] = f64::NAN;
    assert_eq!(
        try_solve_amg(&a, &bad, 5, 1e-8, THETA),
        Err(LinAlgError::NonFinite)
    );
}

#[test]
fn step_ignores_mismatched_dimensions() {
    let a = poisson_1d::<f64>(40);
    let b = DVector::from_element(40, 1.0);
    let mut solver = Amg::new(1e-8, THETA, 10);
    solver.init(&a, &b, None);
    let wrong = DVector::from_element(39, 1.0);
    assert!(!solver.step(&a, &wrong));
    assert_eq!(solver.iterations(), 0);
}
