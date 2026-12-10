use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use nalgebra_sparse::{CooMatrix, CscMatrix, CsrMatrix, na::DVector};
use nalgebra_sparse_linalg::iteratives::{
    IterativeSolver, SpMatVecMul,
    biconjugate_gradient::{self as bicgstab, BiCGSTAB, PreconditionedBiCGSTAB},
    conjugate_gradient::{self as cg, ConjugateGradient, PreconditionedConjugateGradient},
};
use nalgebra_sparse_linalg::preconditioners::{
    IdentityPreconditioner, JacobiPreconditioner, LinAlgError, Preconditioner, SsorPreconditioner,
};

type CsrSolver = dyn IterativeSolver<CsrMatrix<f64>, DVector<f64>, f64>;

fn csr(n: usize, entries: &[(usize, usize, f64)]) -> CsrMatrix<f64> {
    let mut coo = CooMatrix::new(n, n);
    for &(i, j, value) in entries {
        coo.push(i, j, value);
    }
    CsrMatrix::from(&coo)
}

fn assert_solution<M: SpMatVecMul<f64>>(
    a: &M,
    b: &DVector<f64>,
    expected: &DVector<f64>,
    x: &DVector<f64>,
    residual_tol: f64,
    error_tol: f64,
) {
    let residual = (b - a.mul_vec(x)).norm();
    let error = (x - expected).norm();
    assert!(residual <= residual_tol, "residual was {residual}");
    assert!(error <= error_tol, "solution error was {error}");
}

#[test]
fn bicgstab_converges_on_negative_diagonal_system() {
    let a = csr(2, &[(0, 0, 1.0), (1, 1, 100.0)]);
    let b = DVector::from_vec(vec![-1.0, -100.0]);
    let expected = DVector::from_element(2, -1.0);
    let mut solver = BiCGSTAB::new(1e-10, 10);
    solver.init(&a, &b, None);

    assert!(!solver.step(&a, &b));
    assert_eq!(solver.iterations(), 1);
    assert!(solver.solve_iterations(&a, &b, 9));
    assert_solution(&a, &b, &expected, solver.solution(), 1e-10, 1e-9);
}

#[test]
fn bicgstab_converges_on_negative_nonsymmetric_systems() {
    for n in [4, 10] {
        let mut coo = CooMatrix::new(n, n);
        for i in 0..n {
            coo.push(i, i, 4.0 + i as f64 / 4.0);
            if i + 1 < n {
                coo.push(i, i + 1, 1.25);
                coo.push(i + 1, i, 0.5);
            }
        }
        let a = CsrMatrix::from(&coo);
        let expected = DVector::from_fn(n, |i, _| -(i as f64 + 1.0) / 2.0);
        let b = a.mul_vec(&expected);
        assert!(b.iter().all(|&value| value < 0.0));

        let x = bicgstab::try_solve(&a, &b, 100, 1e-10).unwrap();
        assert_solution(&a, &b, &expected, &x, 1e-10, 1e-8);
    }
}

#[test]
fn bicgstab_converges_on_negative_1d_poisson_rhs() {
    let n = 20;
    let mut coo = CooMatrix::new(n, n);
    for i in 0..n {
        coo.push(i, i, 2.0);
        if i + 1 < n {
            coo.push(i, i + 1, -1.0);
            coo.push(i + 1, i, -1.0);
        }
    }
    let a = CsrMatrix::from(&coo);
    let b = DVector::from_element(n, -1.0);
    let expected = DVector::from_fn(n, |i, _| -(((i + 1) * (n - i)) as f64) / 2.0);
    let x = bicgstab::solve(&a, &b, 100, 1e-10).unwrap();

    assert_solution(&a, &b, &expected, &x, 1e-10, 1e-8);
}

#[test]
fn bicgstab_reports_each_breakdown_and_stops() {
    let cases = [
        (
            csr(2, &[(0, 1, -1.0), (1, 0, 1.0)]),
            "BiCGSTAB step denominator vanished",
            0,
        ),
        (
            CsrMatrix::zeros(2, 2),
            "BiCGSTAB step denominator vanished",
            0,
        ),
        (
            csr(2, &[(0, 0, 1.0), (1, 0, 1.0)]),
            "BiCGSTAB stabilization direction vanished",
            0,
        ),
        (
            csr(2, &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0)]),
            "BiCGSTAB stabilization coefficient vanished",
            0,
        ),
        (
            csr(
                3,
                &[(0, 0, 1.0), (1, 0, 1.0), (1, 1, 1.0), (2, 1, 1.0), (2, 2, 1.0)],
            ),
            "BiCGSTAB residual and shadow residual are orthogonal",
            1,
        ),
    ];
    for (a, message, iterations) in cases {
        let b = DVector::from_fn(a.nrows(), |i, _| if i == 0 { 1.0 } else { 0.0 });
        let error = LinAlgError::Breakdown(message.into());
        assert_eq!(bicgstab::try_solve(&a, &b, 20, 1e-10), Err(error.clone()));
        assert!(bicgstab::solve(&a, &b, 20, 1e-10).is_none());
        let mut solver = BiCGSTAB::new(1e-10, 20);
        solver.init(&a, &b, None);
        assert!(!solver.solve_iterations(&a, &b, 20));
        assert_eq!(solver.error(), Some(error));
        assert_eq!(solver.iterations(), iterations);
        assert!(!solver.step(&a, &b));
        assert!(solver.solution().iter().all(|value| value.is_finite()));
    }
}

#[test]
fn cg_reports_negative_curvature_and_singular_systems() {
    let indefinite = csr(2, &[(0, 0, 1.0), (1, 1, -2.0)]);
    let singular = csr(2, &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.0)]);
    let b = DVector::from_vec(vec![1.0, 2.0]);
    for a in [indefinite, singular] {
        assert!(matches!(
            cg::try_solve(&a, &b, 20, 1e-10),
            Err(LinAlgError::NotSPD | LinAlgError::Breakdown(_))
        ));
        assert!(cg::solve(&a, &b, 20, 1e-10).is_none());
    }
}

#[test]
fn pcg_rejects_nonpositive_preconditioned_residual() {
    let a = CsrMatrix::identity(2);
    let negative_diagonal = csr(2, &[(0, 0, -1.0), (1, 1, -2.0)]);
    let preconditioner = JacobiPreconditioner::build(&negative_diagonal).unwrap();
    let b = DVector::from_element(2, 1.0);
    assert_eq!(
        cg::try_solve_preconditioned(&a, &b, 10, 1e-10, preconditioner),
        Err(LinAlgError::NotSPD)
    );
}

#[test]
fn krylov_reports_nonfinite_inputs_and_products() {
    let identity = CsrMatrix::identity(2);
    let nonfinite_matrix = csr(2, &[(0, 0, f64::INFINITY), (1, 1, 1.0)]);
    for (a, b) in [
        (identity, DVector::from_vec(vec![f64::NAN, 1.0])),
        (nonfinite_matrix, DVector::from_element(2, 1.0)),
    ] {
        assert_eq!(cg::try_solve(&a, &b, 10, 1e-10), Err(LinAlgError::NonFinite));
        assert_eq!(
            bicgstab::try_solve(&a, &b, 10, 1e-10),
            Err(LinAlgError::NonFinite)
        );
    }
}

fn scaled_spd(n: usize) -> CsrMatrix<f64> {
    let diagonal: Vec<_> = (0..n)
        .map(|i| 10.0_f64.powf(-3.0 + 8.0 * i as f64 / (n - 1) as f64))
        .collect();
    let mut coo = CooMatrix::new(n, n);
    for (i, &value) in diagonal.iter().enumerate() {
        coo.push(i, i, value);
        if i + 1 < n {
            let neighbor = 0.05 * (value * diagonal[i + 1]).sqrt();
            coo.push(i, i + 1, neighbor);
            coo.push(i + 1, i, neighbor);
        }
    }
    CsrMatrix::from(&coo)
}

fn poisson_2d(side: usize) -> CsrMatrix<f64> {
    let n = side * side;
    let mut coo = CooMatrix::new(n, n);
    for i in 0..n {
        coo.push(i, i, 4.0);
        if i % side + 1 < side {
            coo.push(i, i + 1, -1.0);
            coo.push(i + 1, i, -1.0);
        }
        if i + side < n {
            coo.push(i, i + side, -1.0);
            coo.push(i + side, i, -1.0);
        }
    }
    CsrMatrix::from(&coo)
}

fn solve_and_count(
    solver: &mut CsrSolver,
    a: &CsrMatrix<f64>,
    b: &DVector<f64>,
    expected: &DVector<f64>,
    tol: f64,
    error_tol: f64,
) -> usize {
    solver.init(a, b, None);
    assert!(solver.solve_iterations(a, b, 5_000));
    assert_solution(a, b, expected, solver.solution(), tol * 1.01, error_tol);
    solver.iterations()
}

#[test]
fn pcg_preconditioners_reduce_iterations_on_badly_scaled_spd_system() {
    let a = scaled_spd(40);
    let x = DVector::from_element(40, 1.0);
    let b = a.mul_vec(&x);
    let tol = 1e-8;
    let mut identity = PreconditionedConjugateGradient::with_preconditioner(
        tol,
        5_000,
        IdentityPreconditioner,
    );
    let mut jacobi = PreconditionedConjugateGradient::with_preconditioner(
        tol,
        5_000,
        JacobiPreconditioner::build(&a).unwrap(),
    );
    let mut ssor = PreconditionedConjugateGradient::with_preconditioner(
        tol,
        5_000,
        SsorPreconditioner::build(&a).unwrap(),
    );

    let baseline = solve_and_count(&mut identity, &a, &b, &x, tol, 1e-5);
    assert!(solve_and_count(&mut jacobi, &a, &b, &x, tol, 1e-5) < baseline);
    assert!(solve_and_count(&mut ssor, &a, &b, &x, tol, 1e-5) < baseline);
}

#[test]
fn cg_refreshes_true_residual_periodically() {
    let a = scaled_spd(40);
    let x = DVector::from_element(40, 1.0);
    let b = a.mul_vec(&x);
    let mut solver = ConjugateGradient::new(1e-8, 5_000);
    solver.init(&a, &b, None);
    assert!(!solver.solve_iterations(&a, &b, 50));
    assert_eq!(solver.iterations(), 50);

    let mut ax = DVector::zeros(40);
    a.mul_vec_into(solver.solution(), &mut ax);
    let true_residual = &b - ax;
    assert_eq!(solver.r, true_residual);
    assert_eq!(solver.residual_dot, true_residual.dot(&true_residual));
}

#[test]
fn ssor_reduces_cg_and_bicgstab_iterations_on_2d_poisson() {
    let a = poisson_2d(15);
    let x = DVector::from_fn(a.nrows(), |i, _| ((i * 37) % 101) as f64 / 50.0 - 1.0);
    let b = a.mul_vec(&x);
    let tol = 1e-9;
    let jacobi = JacobiPreconditioner::build(&a).unwrap();
    let ssor = SsorPreconditioner::build(&a).unwrap();

    let mut cg = ConjugateGradient::new(tol, 1_000);
    let mut cg_jacobi =
        PreconditionedConjugateGradient::with_preconditioner(tol, 1_000, jacobi.clone());
    let mut cg_ssor =
        PreconditionedConjugateGradient::with_preconditioner(tol, 1_000, ssor.clone());
    let mut bicgstab =
        PreconditionedBiCGSTAB::with_preconditioner(tol, 1_000, IdentityPreconditioner);
    let mut bicgstab_jacobi = PreconditionedBiCGSTAB::with_preconditioner(tol, 1_000, jacobi);
    let mut bicgstab_ssor = PreconditionedBiCGSTAB::with_preconditioner(tol, 1_000, ssor);

    let cg_iterations = solve_and_count(&mut cg, &a, &b, &x, tol, 1e-7);
    solve_and_count(&mut cg_jacobi, &a, &b, &x, tol, 1e-7);
    assert!(solve_and_count(&mut cg_ssor, &a, &b, &x, tol, 1e-7) < cg_iterations);

    let bicgstab_iterations = solve_and_count(&mut bicgstab, &a, &b, &x, tol, 1e-7);
    solve_and_count(&mut bicgstab_jacobi, &a, &b, &x, tol, 1e-7);
    assert!(solve_and_count(&mut bicgstab_ssor, &a, &b, &x, tol, 1e-7) < bicgstab_iterations);
}

fn check_format<M>(a: &M)
where
    M: SpMatVecMul<f64>,
    JacobiPreconditioner<f64>: Preconditioner<M, DVector<f64>>,
{
    let expected = DVector::from_vec(vec![-1.0, 2.0, -3.0]);
    let b = a.mul_vec(&expected);
    let tol = 1e-10;
    let jacobi = JacobiPreconditioner::build(a).unwrap();

    for x in [
        cg::solve(a, &b, 20, tol),
        bicgstab::solve(a, &b, 20, tol),
        cg::solve_preconditioned(a, &b, 20, tol, jacobi.clone()),
        bicgstab::solve_preconditioned(a, &b, 20, tol, jacobi.clone()),
    ] {
        assert_solution(a, &b, &expected, &x.unwrap(), tol, 1e-9);
    }

    let guess = DVector::from_element(3, 0.5);
    let mut x = guess.clone();
    assert!(cg::solve_with_initial_guess(a, &b, &mut x, 20, tol));
    assert_solution(a, &b, &expected, &x, tol, 1e-9);
    x.copy_from(&guess);
    assert!(bicgstab::solve_with_initial_guess(a, &b, &mut x, 20, tol));
    assert_solution(a, &b, &expected, &x, tol, 1e-9);

    x.copy_from(&guess);
    assert!(cg::solve_preconditioned_with_initial_guess(
        a, &b, &mut x, 20, tol, jacobi.clone(),
    ));
    assert_solution(a, &b, &expected, &x, tol, 1e-9);
    x.copy_from(&guess);
    assert!(bicgstab::solve_preconditioned_with_initial_guess(
        a, &b, &mut x, 20, tol, jacobi,
    ));
    assert_solution(a, &b, &expected, &x, tol, 1e-9);

    let x = cg::try_solve_with_initial_guess(a, &b, &guess, 20, tol).unwrap();
    assert_solution(a, &b, &expected, &x, tol, 1e-9);
    let x = bicgstab::try_solve_with_initial_guess(a, &b, &guess, 20, tol).unwrap();
    assert_solution(a, &b, &expected, &x, tol, 1e-9);
}

#[test]
fn all_krylov_variants_support_csr_and_csc() {
    let a = csr(
        3,
        &[
            (0, 0, 4.0),
            (0, 1, -1.0),
            (1, 0, -1.0),
            (1, 1, 5.0),
            (1, 2, 1.0),
            (2, 1, 1.0),
            (2, 2, 3.0),
        ],
    );
    check_format(&a);
    check_format(&CscMatrix::from(&a));
}

#[test]
fn f32_krylov_solvers_respect_absolute_residual_tolerance() {
    let mut coo = CooMatrix::new(3, 3);
    for (i, diagonal) in [2.0_f32, 5.0, 7.0].into_iter().enumerate() {
        coo.push(i, i, diagonal);
    }
    let a = CsrMatrix::from(&coo);
    let x = DVector::from_vec(vec![-1.0, 2.0, -3.0]);
    let b = a.mul_vec(&x);
    let jacobi = JacobiPreconditioner::build(&a).unwrap();
    let tol = 1e-5;

    for estimate in [
        cg::try_solve(&a, &b, 30, tol),
        cg::try_solve_preconditioned(&a, &b, 30, tol, jacobi.clone()),
        bicgstab::try_solve(&a, &b, 30, tol),
        bicgstab::try_solve_preconditioned(&a, &b, 30, tol, jacobi),
    ] {
        let estimate = estimate.unwrap();
        assert!((&x - &estimate).norm() <= tol);
        assert!((&b - a.mul_vec(&estimate)).norm() <= tol);
    }
}

#[test]
fn jacobi_is_applied_once_per_search_direction() {
    let a = csr(3, &[(0, 0, 0.25), (1, 1, 2.0), (2, 2, 16.0)]);
    let b = DVector::from_vec(vec![1.0, -1.0, 2.0]);
    let x = DVector::from_vec(vec![4.0, -0.5, 0.125]);
    let jacobi = JacobiPreconditioner::build(&a).unwrap();
    let mut cg = PreconditionedConjugateGradient::with_preconditioner(1e-12, 1, jacobi.clone());
    let mut bicgstab = PreconditionedBiCGSTAB::with_preconditioner(1e-12, 1, jacobi);

    for solver in [&mut cg as &mut CsrSolver, &mut bicgstab] {
        solver.init(&a, &b, None);
        assert!(solver.step(&a, &b));
        assert_eq!(solver.iterations(), 1);
        assert_eq!(solver.solution(), &x);
    }
}

#[test]
fn iteration_counts_and_resets() {
    let a = csr(2, &[(0, 0, 2.0), (1, 1, 2.0)]);
    let b = DVector::from_vec(vec![2.0, -4.0]);
    let exact = DVector::from_vec(vec![1.0, -2.0]);
    let zero = DVector::zeros(2);
    let mut cg = ConjugateGradient::new(1e-12, 5);
    let mut bicgstab = BiCGSTAB::new(1e-12, 5);

    for solver in [&mut cg as &mut CsrSolver, &mut bicgstab] {
        solver.init(&a, &zero, None);
        assert!(solver.solve_iterations(&a, &zero, 0));
        assert_eq!(solver.solution(), &zero);
        assert_eq!(solver.iterations(), 0);

        solver.init(&a, &b, Some(&exact));
        assert!(solver.step(&a, &b));
        assert_eq!(solver.iterations(), 0);

        solver.init(&a, &b, None);
        assert!(!solver.solve_iterations(&a, &b, 0));
        assert_eq!(solver.iterations(), 0);
        assert!(solver.solve_iterations(&a, &b, 1));
        assert_eq!(solver.iterations(), 1);
        assert_eq!(solver.solution(), &exact);

        solver.soft_reset();
        assert_eq!(solver.solution(), &exact);
        assert_eq!(solver.iterations(), 0);
        assert!(!solver.step(&a, &b));
        solver.init(&a, &b, Some(&exact));
        assert!(solver.solve_iterations(&a, &b, 0));

        solver.reset();
        assert_eq!(solver.solution(), &zero);
        assert!(!solver.step(&a, &b));
        solver.init(&a, &b, None);
        assert!(solver.step(&a, &b));

        solver.hard_reset();
        assert!(solver.solution().is_empty());
        assert!(!solver.step(&a, &b));
        solver.init(&a, &b, None);
        assert!(solver.step(&a, &b));
        assert_eq!(solver.iterations(), 1);
    }

    let mut cg = ConjugateGradient::new(1e-12, 0);
    let mut bicgstab = BiCGSTAB::new(1e-12, 0);
    for solver in [&mut cg as &mut CsrSolver, &mut bicgstab] {
        solver.init(&a, &b, None);
        assert!(!solver.step(&a, &b));
        assert!(!solver.solve_iterations(&a, &b, 5));
        assert_eq!(solver.iterations(), 0);
    }
    assert_eq!(
        cg::try_solve(&a, &b, 0, 1e-12),
        Err(LinAlgError::MaxIterationsReached)
    );
    assert_eq!(
        bicgstab::try_solve(&a, &b, 0, 1e-12),
        Err(LinAlgError::MaxIterationsReached)
    );
}

#[test]
fn rejects_dimension_mismatches_without_mutating_the_initial_guess() {
    let identity = CsrMatrix::identity(2);
    let rectangular = CsrMatrix::zeros(2, 3);
    let b = DVector::from_element(2, 1.0);
    let short = DVector::from_element(1, 1.0);
    let tol = 1e-10;

    for (a, rhs) in [(&rectangular, &b), (&identity, &short)] {
        for result in [
            cg::try_solve(a, rhs, 5, tol),
            bicgstab::try_solve(a, rhs, 5, tol),
            cg::try_solve_preconditioned(a, rhs, 5, tol, IdentityPreconditioner),
            bicgstab::try_solve_preconditioned(a, rhs, 5, tol, IdentityPreconditioner),
        ] {
            assert_eq!(result, Err(LinAlgError::DimensionMismatch));
        }
        assert!(cg::solve(a, rhs, 5, tol).is_none());
        assert!(bicgstab::solve(a, rhs, 5, tol).is_none());
    }

    for result in [
        cg::try_solve_with_initial_guess(&identity, &b, &short, 5, tol),
        bicgstab::try_solve_with_initial_guess(&identity, &b, &short, 5, tol),
    ] {
        assert_eq!(result, Err(LinAlgError::DimensionMismatch));
    }
    let mut guess = short.clone();
    assert!(!cg::solve_with_initial_guess(&identity, &b, &mut guess, 5, tol));
    assert!(!bicgstab::solve_with_initial_guess(
        &identity, &b, &mut guess, 5, tol,
    ));
    assert_eq!(guess, short);
}

// Allocation counting is confined to the thread running the measured step.
thread_local! {
    static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
}

struct CountingAllocator;

// SAFETY: Allocation and deallocation use the system allocator with the original layouts.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|count| {
            if let Some(value) = count.get() {
                count.set(Some(value + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[test]
fn krylov_steps_reuse_allocated_workspace() {
    let a = scaled_spd(8);
    let b = DVector::from_fn(8, |i, _| i as f64 + 1.0);
    let jacobi = JacobiPreconditioner::build(&a).unwrap();
    let mut cg = ConjugateGradient::new(1e-10, 50);
    let mut bicgstab = BiCGSTAB::new(1e-10, 50);
    let mut pcg = PreconditionedConjugateGradient::with_preconditioner(1e-10, 50, jacobi.clone());
    let mut pbicgstab = PreconditionedBiCGSTAB::with_preconditioner(1e-10, 50, jacobi);

    for solver in [&mut cg as &mut CsrSolver, &mut bicgstab, &mut pcg, &mut pbicgstab] {
        solver.init(&a, &b, None);
        ALLOCATIONS.set(Some(0));
        let converged = solver.solve_iterations(&a, &b, 2);
        let allocations = ALLOCATIONS.replace(None);
        assert!(!converged);
        assert_eq!(solver.iterations(), 2);
        assert_eq!(allocations, Some(0));
    }
}
