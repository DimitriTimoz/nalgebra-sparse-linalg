//! Deterministic regression tests for the CSR stationary solvers.

use nalgebra_sparse::{CooMatrix, CsrMatrix, na::DVector};
use nalgebra_sparse_linalg::iteratives::{
    IterativeSolver, SpMatVecMul, gauss_seidel, jacobi, relaxation,
};
use nalgebra_sparse_linalg::preconditioners::{LinAlgError, LinAlgResult};

type Solver = dyn IterativeSolver<CsrMatrix<f64>, DVector<f64>, f64>;
type Solve = fn(&CsrMatrix<f64>, &DVector<f64>, usize, f64) -> LinAlgResult<DVector<f64>>;
type WarmSolve =
    fn(&CsrMatrix<f64>, &DVector<f64>, &mut DVector<f64>, usize, f64) -> LinAlgResult<usize>;

fn solvers(tol: f64, max_iter: usize) -> [(&'static str, Box<Solver>); 3] {
    [
        ("Jacobi", Box::new(jacobi::Jacobi::new(tol, max_iter))),
        (
            "Gauss–Seidel",
            Box::new(gauss_seidel::GaussSeidel::new(tol, max_iter)),
        ),
        (
            "SOR",
            Box::new(relaxation::Relaxation::new(tol, 1.2, max_iter)),
        ),
    ]
}

fn fallible_entry_points() -> [(Solve, WarmSolve); 3] {
    [
        (jacobi::try_solve, jacobi::try_solve_with_initial_guess),
        (
            gauss_seidel::try_solve,
            gauss_seidel::try_solve_with_initial_guess,
        ),
        (
            |a, b, max_iter, tol| relaxation::try_solve(a, b, max_iter, 1.2, tol),
            |a, b, x, max_iter, tol| {
                relaxation::try_solve_with_initial_guess(a, b, x, max_iter, 1.2, tol)
            },
        ),
    ]
}

fn banded(
    n: usize,
    half_bandwidth: usize,
    diagonal: f64,
    off_diagonal: f64,
    missing_diagonal: Option<usize>,
) -> CsrMatrix<f64> {
    let mut coo = CooMatrix::new(n, n);
    for i in 0..n {
        for j in i.saturating_sub(half_bandwidth)..=(i + half_bandwidth).min(n - 1) {
            if i != j {
                coo.push(i, j, off_diagonal);
            } else if missing_diagonal != Some(i) {
                coo.push(i, i, diagonal);
            }
        }
    }
    CsrMatrix::from(&coo)
}

fn assert_residual(a: &CsrMatrix<f64>, x: &DVector<f64>, b: &DVector<f64>, tol: f64) {
    let residual = a.mul_vec(x) - b;
    assert!(
        residual.iter().all(|value| value.abs() <= tol),
        "residual infinity norm {} exceeds {tol}",
        residual.amax()
    );
}

#[test]
fn sor_unit_weight_uses_the_previous_sweeps_upper_entries() {
    let a = banded(3, 1, 4.0, 1.0, None);
    let b = DVector::from_vec(vec![1.0, 2.0, 3.0]);
    let expected = DVector::from_vec(vec![5.0 / 28.0, 2.0 / 7.0, 19.0 / 28.0]);
    let mut x = DVector::zeros(3);
    let sweeps =
        relaxation::try_solve_with_initial_guess(&a, &b, &mut x, 100, 1.0, 1e-10).unwrap();

    assert!(sweeps > 2);
    assert_residual(&a, &x, &b, 1e-10);
    assert!((x - expected).amax() < 1e-9);
}

#[test]
fn gauss_seidel_backward_sweep_uses_fresh_upper_entries() {
    let a = banded(3, 1, 4.0, 1.0, None);
    let b = DVector::from_vec(vec![1.0, 2.0, 3.0]);
    let mut solver = gauss_seidel::GaussSeidel::new(1e-10, 100);
    solver.init(&a, &b, None);

    assert!(!solver.step(&a, &b));
    assert_eq!(solver.solution().as_slice(), &[0.25, 0.4375, 0.640625]);
    assert!(!solver.step(&a, &b));
    assert_eq!(
        solver.solution().as_slice(),
        &[0.1806640625, 0.27734375, 0.640625]
    );
    assert_eq!(solver.iterations(), 2);
}

#[test]
fn over_relaxation_converges_and_weight_one_point_five_improves_poisson() {
    for n in [10, 50] {
        let a = banded(n, 1, 2.0, -1.0, None);
        let expected = DVector::from_element(n, 1.0);
        let b = a.mul_vec(&expected);
        let sweep_count = |weight| {
            let tol = 1e-12;
            let mut x = DVector::zeros(n);
            let sweeps =
                relaxation::try_solve_with_initial_guess(&a, &b, &mut x, 30_000, weight, tol)
                    .unwrap();
            assert_residual(&a, &x, &b, tol);
            assert!((x - &expected).amax() < 1e-8, "n={n}, weight={weight}");
            sweeps
        };

        let unit_weight = sweep_count(1.0);
        sweep_count(1.2);
        assert!(sweep_count(1.5) < unit_weight);
        sweep_count(1.6);
    }
}

#[test]
fn sor_rejects_invalid_weights() {
    let a = CsrMatrix::identity(3);
    let b = DVector::from_element(3, 1.0);
    for weight in [-1.0, 0.0, 2.0, 3.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut x = b.clone();
        let mut solver = relaxation::Relaxation::new(1e-10, weight, 10);
        solver.init(&a, &b, None);
        assert!(!solver.step(&a, &b));
        assert_eq!(solver.iterations(), 0);
        assert!(matches!(
            relaxation::try_solve(&a, &b, 10, weight, 1e-10),
            Err(LinAlgError::InvalidParameter(_))
        ));
        assert!(matches!(
            relaxation::try_solve_with_initial_guess(&a, &b, &mut x, 10, weight, 1e-10),
            Err(LinAlgError::InvalidParameter(_))
        ));
        assert_eq!(x, b);
        assert!(relaxation::solve(&a, &b, 10, weight, 1e-10).is_none());
    }
}

#[test]
fn stationary_solvers_reject_missing_and_invalid_pivots() {
    let b = DVector::from_element(3, 1.0);
    let missing = [Some(0), Some(1)].map(|row| banded(3, 1, 4.0, 1.0, row));
    let invalid = [0.0, f64::EPSILON, f64::NAN, f64::INFINITY]
        .map(|diagonal| banded(3, 1, diagonal, 1.0, None));
    for a in missing.iter().chain(&invalid) {
        for (solve, warm_solve) in fallible_entry_points() {
            assert_eq!(solve(a, &b, 10, 1e-10), Err(LinAlgError::Singular));
            let mut x = b.clone();
            assert_eq!(
                warm_solve(a, &b, &mut x, 10, 1e-10),
                Err(LinAlgError::Singular)
            );
            assert_eq!(x, b);
        }
        assert!(jacobi::solve(a, &b, 10, 1e-10).is_none());
    }
}

#[test]
fn jacobi_accepts_huge_diagonal_at_tight_tolerance() {
    let a = banded(3, 0, 1e12, 0.0, None);
    let b = DVector::from_vec(vec![1.0, -2.0, 3.0]);
    let x = jacobi::try_solve(&a, &b, 10, 1e-10).unwrap();
    assert_residual(&a, &x, &b, 1e-10);
    assert!((x - b / 1e12).amax() < 1e-24);
}

#[test]
fn stationary_solvers_accept_negative_diagonals() {
    for a in [banded(8, 0, -4.0, 0.0, None), banded(8, 1, -2.0, 1.0, None)] {
        let expected = DVector::from_fn(8, |i, _| (i + 1) as f64);
        let b = a.mul_vec(&expected);
        for (solve, _) in fallible_entry_points() {
            let x = solve(&a, &b, 1_000, 1e-10).unwrap();
            assert_residual(&a, &x, &b, 1e-10);
            assert!((x - &expected).amax() < 1e-8);
        }
    }
}

#[test]
fn pivot_threshold_is_independent_of_residual_tolerance() {
    let a = banded(3, 0, 0.5, 0.0, None);
    let b = DVector::from_element(3, 8.0);
    for (solve, _) in fallible_entry_points() {
        let x = solve(&a, &b, 10, 1.0).unwrap();
        assert_residual(&a, &x, &b, 1.0);
    }
}

#[test]
fn parallel_jacobi_converges_and_rejects_invalid_systems() {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    pool.install(|| {
        let n = 12_000;
        let a = banded(n, 2, 8.0, -1.0, None);
        assert!(a.nnz() >= 50_000);
        let expected = DVector::from_fn(n, |i, _| (i % 17) as f64 / 8.0 - 1.0);
        let mut b = a.mul_vec(&expected);
        let x = jacobi::try_solve(&a, &b, 100, 1e-10).unwrap();
        assert_residual(&a, &x, &b, 1e-10);
        assert!((x - expected).amax() < 1e-8);

        let missing = banded(n, 2, 8.0, -1.0, Some(5_000));
        assert!(missing.nnz() >= 50_000);
        assert_eq!(
            jacobi::try_solve(&missing, &b, 100, 1e-10),
            Err(LinAlgError::Singular)
        );
        assert!(jacobi::solve(&missing, &b, 100, 1e-10).is_none());
        assert_eq!(
            jacobi::try_solve(&a, &DVector::zeros(n - 1), 100, 1e-10),
            Err(LinAlgError::DimensionMismatch)
        );

        b[0] = f64::NAN;
        assert_eq!(
            jacobi::try_solve(&a, &b, 100, 1e-10),
            Err(LinAlgError::NonFinite)
        );
    });
}

#[test]
fn slowly_converging_solvers_reach_the_requested_residual() {
    let a = banded(20, 1, 1.001, -0.5, None);
    let b = DVector::from_element(20, 1.0);
    for (solve, _) in fallible_entry_points() {
        let x = solve(&a, &b, 10_000, 1e-6).unwrap();
        assert_residual(&a, &x, &b, 1e-6);
    }
}

#[test]
fn a_tiny_update_does_not_count_as_convergence() {
    let a = banded(2, 1, 1e12, 0.5e12, None);
    let b = DVector::from_element(2, 1.0);
    let tol = 1e-6;
    for (_, warm_solve) in fallible_entry_points() {
        let mut x = DVector::zeros(2);
        assert_eq!(
            warm_solve(&a, &b, &mut x, 1, tol),
            Err(LinAlgError::MaxIterationsReached)
        );
        assert!(x.amax() > 0.0);
        assert!(x.amax() < tol);
        assert!((a.mul_vec(&x) - &b).amax() > tol);
    }
}

#[test]
fn stationary_solvers_work_with_f32() {
    let a = CsrMatrix::try_from_csr_data(
        2,
        2,
        vec![0, 2, 4],
        vec![0, 1, 0, 1],
        vec![4.0_f32, -1.0, -1.0, 4.0],
    )
    .unwrap();
    let expected = DVector::from_vec(vec![1.0, -2.0]);
    let b = a.mul_vec(&expected);
    let solutions = [
        jacobi::try_solve(&a, &b, 100, 1e-5).unwrap(),
        gauss_seidel::try_solve(&a, &b, 100, 1e-5).unwrap(),
        relaxation::try_solve(&a, &b, 100, 1.2, 1e-5).unwrap(),
    ];
    for x in solutions {
        assert!((a.mul_vec(&x) - &b).amax() <= 1e-5);
        assert!((x - &expected).amax() < 1e-5);
    }
}

#[test]
fn warm_start_takes_fewer_sweeps() {
    let a = banded(12, 1, 4.0, -1.0, None);
    let expected = DVector::from_element(12, 2.0);
    let b = a.mul_vec(&expected);
    for (_, warm_solve) in fallible_entry_points() {
        let mut cold = DVector::zeros(12);
        let mut warm = DVector::from_element(12, 1.999);
        let cold_sweeps = warm_solve(&a, &b, &mut cold, 100, 1e-10).unwrap();
        let warm_sweeps = warm_solve(&a, &b, &mut warm, 100, 1e-10).unwrap();
        assert!(warm_sweeps > 0 && warm_sweeps < cold_sweeps);
        assert_residual(&a, &warm, &b, 1e-10);
    }
}

#[test]
fn stationary_solvers_honor_zero_budget_and_initial_convergence() {
    let a = CsrMatrix::identity(3);
    let zero = DVector::zeros(3);
    let b = DVector::from_element(3, 1.0);
    for (_, mut solver) in solvers(1e-10, 10) {
        solver.init(&a, &b, None);
        assert!(!solver.solve_iterations(&a, &b, 0));
        assert_eq!(solver.solution(), &zero);
        assert_eq!(solver.iterations(), 0);

        solver.init(&a, &zero, None);
        assert!(solver.solve_iterations(&a, &zero, 0));
        assert!(solver.step(&a, &zero));
        assert_eq!(solver.iterations(), 0);
    }

    for (solve, warm_solve) in fallible_entry_points() {
        assert_eq!(solve(&a, &zero, 0, 1e-10), Ok(zero.clone()));
        assert_eq!(
            solve(&a, &b, 0, 1e-10),
            Err(LinAlgError::MaxIterationsReached)
        );
        let mut exact = b.clone();
        assert_eq!(warm_solve(&a, &b, &mut exact, 0, 1e-10), Ok(0));
        assert_eq!(exact, b);
    }
}

#[test]
fn stationary_solvers_reset_and_reinitialize() {
    let a = banded(3, 1, 4.0, 1.0, None);
    let b = DVector::from_vec(vec![1.0, 2.0, 3.0]);
    for (name, mut solver) in solvers(1e-10, 100) {
        assert!(!solver.step(&a, &b), "{name}");
        solver.init(&a, &b, None);
        assert!(!solver.step(&a, &b), "{name}");
        let first = solver.solution().clone();
        assert!(solver.solve_iterations(&a, &b, 100), "{name}");
        assert!(solver.iterations() > 1, "{name}");
        solver.soft_reset();
        assert_eq!(solver.iterations(), 0, "{name}");
        assert_eq!(solver.solution(), &DVector::zeros(3), "{name}");
        assert!(!solver.step(&a, &b), "{name}");
        assert_eq!(solver.solution(), &first, "{name}");
        assert_eq!(solver.iterations(), 1, "{name}");

        solver.reset();
        assert_eq!(solver.iterations(), 0, "{name}");
        assert_eq!(solver.solution(), &DVector::zeros(3), "{name}");
        assert!(!solver.step(&a, &b), "{name}");
        assert_eq!(solver.iterations(), 0, "{name}");
        solver.init(&a, &b, None);
        assert!(solver.solve_iterations(&a, &b, 100), "{name}");

        solver.hard_reset();
        assert_eq!(solver.iterations(), 0, "{name}");
        assert!(solver.solution().is_empty(), "{name}");
        assert!(!solver.step(&a, &b), "{name}");
        solver.init(&a, &b, None);
        assert!(solver.solve_iterations(&a, &b, 100), "{name}");
    }
}

#[test]
fn stationary_solvers_report_iteration_exhaustion() {
    let a = banded(3, 1, 4.0, 1.0, None);
    let b = DVector::from_vec(vec![1.0, 2.0, 3.0]);
    for (solve, _) in fallible_entry_points() {
        assert_eq!(
            solve(&a, &b, 1, 1e-10),
            Err(LinAlgError::MaxIterationsReached)
        );
    }
    for (_, mut solver) in solvers(1e-10, 1) {
        solver.init(&a, &b, None);
        assert!(!solver.solve_iterations(&a, &b, 1));
        assert_eq!(solver.iterations(), 1);
    }
    assert!(jacobi::solve(&a, &b, 1, 1e-10).is_none());
    assert!(gauss_seidel::solve(&a, &b, 1, 1e-10).is_none());
    assert!(relaxation::solve(&a, &b, 1, 1.2, 1e-10).is_none());
}

#[test]
fn stationary_solvers_guard_dimension_mismatches() {
    let a = CsrMatrix::identity(3);
    let rectangular = CsrMatrix::zeros(3, 4);
    let b = DVector::from_element(3, 1.0);
    let mut short = DVector::from_element(2, 1.0);
    for (solve, warm_solve) in fallible_entry_points() {
        assert_eq!(
            solve(&rectangular, &b, 10, 1e-10),
            Err(LinAlgError::DimensionMismatch)
        );
        assert_eq!(
            solve(&a, &short, 10, 1e-10),
            Err(LinAlgError::DimensionMismatch)
        );
        assert_eq!(
            warm_solve(&a, &b, &mut short, 10, 1e-10),
            Err(LinAlgError::DimensionMismatch)
        );
        assert_eq!(short, DVector::from_element(2, 1.0));
    }
    for (_, mut solver) in solvers(1e-10, 10) {
        solver.init(&rectangular, &b, None);
        assert!(!solver.step(&rectangular, &b));
        solver.init(&a, &short, None);
        assert!(!solver.step(&a, &short));
        solver.init(&a, &b, Some(&short));
        assert!(!solver.step(&a, &b));
        solver.init(&a, &b, None);
        assert!(!solver.step(&a, &short));
        assert_eq!(solver.iterations(), 0);
    }
}

#[test]
fn stationary_solvers_reject_non_finite_iterates_and_residuals() {
    let a = banded(3, 0, 0.5, 0.0, None);
    let b = DVector::from_vec(vec![f64::MAX, 1.0, 1.0]);
    let nan_rhs = DVector::from_vec(vec![f64::NAN, 1.0, 1.0]);
    for (solve, warm_solve) in fallible_entry_points() {
        assert_eq!(solve(&a, &b, 10, 1e-10), Err(LinAlgError::NonFinite));
        assert_eq!(solve(&a, &nan_rhs, 10, 1e-10), Err(LinAlgError::NonFinite));
        let mut x = nan_rhs.clone();
        assert_eq!(
            warm_solve(&a, &b, &mut x, 10, 1e-10),
            Err(LinAlgError::NonFinite)
        );
        assert!(x[0].is_nan());
    }
}
