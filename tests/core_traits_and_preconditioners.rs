use approx::assert_relative_eq;
use nalgebra_sparse_linalg::iteratives::{IterativeSolver, SpMatVecMul};
use nalgebra_sparse_linalg::na_sparse::{SparseEntry, coo::CooMatrix, na::RealField};
use nalgebra_sparse_linalg::{
    CscMatrix, CsrMatrix, DMatrix, DVector, IdentityPreconditioner, JacobiPreconditioner,
    LinAlgError, LinAlgResult, Preconditioner, SsorPreconditioner,
};

fn coo<T: RealField>(rows: usize, cols: usize, entries: &[(usize, usize, f64)]) -> CooMatrix<T> {
    let mut matrix = CooMatrix::new(rows, cols);
    for &(i, j, value) in entries {
        matrix.push(i, j, T::from_f64(value).unwrap());
    }
    matrix
}

fn check_mul_vec<T: RealField + Copy, M: SpMatVecMul<T>>(
    a: &M,
    rows: usize,
    cols: usize,
    v: &DVector<T>,
    expected: DVector<T>,
) {
    assert_eq!(a.nrows(), rows);
    assert_eq!(a.ncols(), cols);
    assert_eq!(a.mul_vec(v), expected);

    let mut out = DVector::from_element(rows, T::one());
    let buffer = out.as_slice().as_ptr();
    a.mul_vec_into(v, &mut out);
    assert_eq!(out, expected);

    a.mul_vec_into(&DVector::zeros(cols), &mut out);
    assert_eq!(out, DVector::zeros(rows));
    assert_eq!(out.as_slice().as_ptr(), buffer);
}

fn check_sparse_products<T: RealField + Copy>() {
    for (rows, cols, entries) in [
        (3, 3, &[(0, 0, 2.0), (0, 2, -1.0), (2, 1, 4.0)][..]),
        (2, 4, &[(0, 3, 5.0), (1, 0, -2.0), (1, 3, 3.0)][..]),
        (4, 2, &[(0, 0, 1.0), (3, 0, 2.0), (3, 1, -3.0)][..]),
        (2, 3, &[][..]),
        (0, 0, &[][..]),
        (0, 3, &[][..]),
        (3, 0, &[][..]),
    ] {
        let coo = coo::<T>(rows, cols, entries);
        let csr = CsrMatrix::from(&coo);
        let csc = CscMatrix::from(&coo);
        let v = DVector::from_iterator(cols, (1..=cols).map(|i| T::from_usize(i).unwrap()));
        check_mul_vec(&csr, rows, cols, &v, &csr * &v);
        check_mul_vec(&csc, rows, cols, &v, &csc * &v);
    }
}

#[test]
fn sparse_matrix_vector_products_f32() {
    check_sparse_products::<f32>();
}

#[test]
fn sparse_matrix_vector_products_f64() {
    check_sparse_products::<f64>();
}

#[test]
fn default_mul_vec_into_uses_the_allocating_product() {
    struct Identity;

    impl SpMatVecMul<f64> for Identity {
        fn nrows(&self) -> usize {
            2
        }

        fn ncols(&self) -> usize {
            2
        }

        fn mul_vec(&self, v: &DVector<f64>) -> DVector<f64> {
            assert_eq!(v.len(), self.ncols());
            v.clone()
        }

        fn inv_diagonal(&self) -> Self {
            Self
        }
    }

    let input = DVector::from_vec(vec![2.0, -3.0]);
    let mut buffer = DVector::zeros(0);
    Identity.mul_vec_into(&input, &mut buffer);
    assert_eq!(buffer, input);
}

#[test]
fn sparse_products_reject_incorrect_input_and_output_lengths() {
    fn check_dimensions(a: &(impl SpMatVecMul<f64> + std::panic::RefUnwindSafe)) {
        let short = DVector::zeros(1);
        let full = DVector::zeros(2);
        let short_input = std::panic::catch_unwind(|| {
            a.mul_vec_into(&short, &mut DVector::zeros(2));
        });
        let short_output = std::panic::catch_unwind(|| {
            a.mul_vec_into(&full, &mut DVector::zeros(1));
        });
        assert!(short_input.is_err());
        assert!(short_output.is_err());
    }

    check_dimensions(&CsrMatrix::identity(2));
    check_dimensions(&CscMatrix::identity(2));
}

#[test]
fn sparse_inverse_diagonal_preserves_explicit_and_implicit_zeros() {
    let a = coo::<f64>(4, 4, &[(0, 0, 4.0), (1, 1, 0.0), (1, 2, 9.0), (3, 3, -2.0)]);
    let csr = CsrMatrix::from(&a).inv_diagonal();
    let csc = CscMatrix::from(&a).inv_diagonal();

    for (row, col, expected) in [
        (0, 0, SparseEntry::NonZero(&0.25)),
        (1, 1, SparseEntry::NonZero(&0.0)),
        (1, 2, SparseEntry::Zero),
        (2, 2, SparseEntry::Zero),
        (3, 3, SparseEntry::NonZero(&-0.5)),
    ] {
        assert_eq!(csr.get_entry(row, col).as_ref(), Some(&expected));
        assert_eq!(csc.get_entry(row, col), Some(expected));
    }
}

struct CountingSolver {
    steps: usize,
    converge_at: usize,
}

impl IterativeSolver<(), (), ()> for CountingSolver {
    fn init(&mut self, _: &(), _: &(), _: Option<&()>) {
        self.reset();
    }

    fn step(&mut self, _: &(), _: &()) -> bool {
        self.steps += 1;
        self.steps == self.converge_at
    }

    fn reset(&mut self) {
        self.steps = 0;
    }

    fn hard_reset(&mut self) {
        self.reset();
    }

    fn soft_reset(&mut self) {
        self.reset();
    }

    fn solution(&self) -> &() {
        &()
    }

    fn iterations(&self) -> usize {
        self.steps
    }
}

#[test]
fn solve_iterations_respects_budget_and_stops_at_convergence() {
    for (max_iter, converge_at, expected_steps, converged) in [
        (0, 1, 0, false),
        (1, 1, 1, true),
        (1, 2, 1, false),
        (10, 3, 3, true),
        (5, 6, 5, false),
    ] {
        let mut solver = CountingSolver {
            steps: 0,
            converge_at,
        };
        assert_eq!(solver.solve_iterations(&(), &(), max_iter), converged);
        assert_eq!(solver.iterations(), expected_steps);
    }
}

#[test]
fn linear_algebra_errors_implement_standard_error_traits() {
    fn assert_eq_trait<T: Eq>(_: &T) {}
    assert_eq_trait(&LinAlgError::Singular);

    for (error, message, debug_variant) in [
        (LinAlgError::Singular, "matrix is singular", "Singular"),
        (
            LinAlgError::NotSPD,
            "matrix is not symmetric positive definite",
            "NotSPD",
        ),
        (
            LinAlgError::DimensionMismatch,
            "matrix or vector dimensions do not match",
            "DimensionMismatch",
        ),
        (
            LinAlgError::Internal("details".into()),
            "internal error (details)",
            "Internal",
        ),
        (
            LinAlgError::InvalidParameter("omega".into()),
            "invalid parameter (omega)",
            "InvalidParameter",
        ),
        (
            LinAlgError::Breakdown("zero pivot".into()),
            "numerical breakdown (zero pivot)",
            "Breakdown",
        ),
        (
            LinAlgError::MaxIterationsReached,
            "maximum iterations reached",
            "MaxIterationsReached",
        ),
        (
            LinAlgError::NonFinite,
            "encountered a non-finite value",
            "NonFinite",
        ),
    ] {
        let standard_error: &dyn std::error::Error = &error;
        assert_eq!(standard_error.to_string(), message);
        assert!(standard_error.source().is_none());
        assert!(format!("{error:?}").starts_with(debug_variant));
        assert_eq!(error.clone(), error);
    }
    assert_ne!(LinAlgError::Singular, LinAlgError::NonFinite);
    assert_ne!(
        LinAlgError::InvalidParameter("alpha".into()),
        LinAlgError::InvalidParameter("omega".into())
    );
}

#[test]
fn identity_preconditioner_leaves_the_vector_unchanged() -> LinAlgResult<()> {
    let a = CsrMatrix::<f64>::identity(3);
    let identity = <IdentityPreconditioner as Preconditioner<_, DVector<f64>>>::build(&a)?;
    let preconditioner: &dyn Preconditioner<CsrMatrix<f64>, DVector<f64>> = &identity;
    let input = DVector::from_vec(vec![4.0, -2.0, 3.0]);
    let mut v = input.clone();
    preconditioner.apply_left(&mut v);
    assert_eq!(v, input);
    preconditioner.apply_right(&mut v);
    assert_eq!(v, input);
    Ok(())
}

#[test]
fn jacobi_scales_both_sides_by_the_inverse_diagonal() -> LinAlgResult<()> {
    fn check<M>(a: &M) -> LinAlgResult<()>
    where
        JacobiPreconditioner<f64>: Preconditioner<M, DVector<f64>>,
    {
        let jacobi = <JacobiPreconditioner<f64> as Preconditioner<M, DVector<f64>>>::build(a)?;
        assert_eq!(jacobi.inv_diagonal(), &[0.25, -0.5, 2.0]);
        let preconditioner: &dyn Preconditioner<M, DVector<f64>> = &jacobi;
        let input = DVector::from_vec(vec![8.0, 4.0, -3.0]);
        let expected = DVector::from_vec(vec![2.0, -2.0, -6.0]);
        let mut left = input.clone();
        let mut right = input;
        preconditioner.apply_left(&mut left);
        preconditioner.apply_right(&mut right);
        assert_eq!(left, expected);
        assert_eq!(right, expected);
        Ok(())
    }

    let a = coo::<f64>(3, 3, &[(0, 0, 4.0), (0, 2, 7.0), (1, 1, -2.0), (2, 2, 0.5)]);
    check(&CsrMatrix::from(&a))?;
    check(&CscMatrix::from(&a))
}

#[test]
fn jacobi_supports_f32() -> LinAlgResult<()> {
    let a = coo::<f32>(2, 2, &[(0, 0, 2.0), (1, 1, -4.0)]);
    let csr = JacobiPreconditioner::build(&CsrMatrix::from(&a))?;
    let csc = JacobiPreconditioner::build(&CscMatrix::from(&a))?;
    for jacobi in [csr, csc] {
        let mut v = DVector::from_vec(vec![6.0, 8.0]);
        jacobi.apply_left(&mut v);
        assert_eq!(v.as_slice(), &[3.0, -2.0]);
    }
    Ok(())
}

#[test]
fn jacobi_and_ssor_reject_invalid_shapes_and_diagonals() {
    fn check(a: &CooMatrix<f64>, expected: LinAlgError) {
        let csr = CsrMatrix::from(a);
        let csc = CscMatrix::from(a);
        assert_eq!(JacobiPreconditioner::build(&csr).unwrap_err(), expected);
        assert_eq!(JacobiPreconditioner::build(&csc).unwrap_err(), expected);
        assert_eq!(SsorPreconditioner::build(&csr).unwrap_err(), expected);
    }

    check(&coo(2, 3, &[]), LinAlgError::DimensionMismatch);
    check(&coo(2, 2, &[(0, 0, 2.0), (1, 0, 1.0)]), LinAlgError::Singular);
    for invalid in [
        0.0,
        f64::EPSILON / 2.0,
        -f64::EPSILON,
        f64::NAN,
        f64::INFINITY,
    ] {
        let a = coo(2, 2, &[(0, 0, 2.0), (1, 1, invalid)]);
        check(&a, LinAlgError::Singular);
    }
}

#[test]
fn ssor_rejects_invalid_relaxation_factors() {
    let a = CsrMatrix::<f64>::identity(2);
    for omega in [
        -1.0,
        0.0,
        2.0,
        3.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        assert!(matches!(
            SsorPreconditioner::build_with_omega(&a, omega),
            Err(LinAlgError::InvalidParameter(message)) if message.contains("omega")
        ));
    }
}

#[test]
fn ssor_has_normalized_action_on_diagonal_matrices() -> LinAlgResult<()> {
    let a = CsrMatrix::from(&coo::<f64>(2, 2, &[(0, 0, 4.0), (1, 1, 8.0)]));
    let input = DVector::from_vec(vec![8.0, -24.0]);
    let default = SsorPreconditioner::build(&a)?;
    let mut v = input.clone();
    default.apply_right(&mut v);
    assert_eq!(v, input);
    default.apply_left(&mut v);
    assert_eq!(v.as_slice(), &[2.0, -3.0]);

    for omega in [0.5, 1.5] {
        let preconditioner = SsorPreconditioner::build_with_omega(&a, omega)?;
        let mut v = input.clone();
        preconditioner.apply_left(&mut v);
        assert_eq!(v.as_slice(), &[1.5, -2.25]);
    }
    Ok(())
}

#[test]
fn ssor_matches_dense_factorization_and_is_symmetric() -> LinAlgResult<()> {
    let dense = DMatrix::from_row_slice(3, 3, &[4.0, -1.0, 0.0, -1.0, 5.0, 2.0, 0.0, 2.0, 6.0]);
    let a = CsrMatrix::from(&dense);
    let diagonal = DMatrix::from_diagonal(&dense.diagonal());
    let inverse_diagonal = DMatrix::from_diagonal(&dense.diagonal().map(|value| 1.0 / value));
    let lower = DMatrix::from_row_slice(3, 3, &[0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 2.0, 0.0]);
    let x = DVector::from_vec(vec![1.0, 2.0, -1.0]);
    let y = DVector::from_vec(vec![3.0, -2.0, 4.0]);

    for (omega, preconditioner) in [
        (1.0, SsorPreconditioner::build(&a)?),
        (0.6, SsorPreconditioner::build_with_omega(&a, 0.6)?),
        (1.5, SsorPreconditioner::build_with_omega(&a, 1.5)?),
    ] {
        let factor = &diagonal + &lower * omega;
        let m = (&factor * &inverse_diagonal * factor.transpose()) / (omega * (2.0 - omega));
        let expected = m.lu().solve(&x).unwrap();
        let mut mx = x.clone();
        let mut my = y.clone();
        preconditioner.apply_left(&mut mx);
        preconditioner.apply_left(&mut my);
        assert_relative_eq!(mx, expected, epsilon = 1e-12);
        assert_relative_eq!(x.dot(&my), mx.dot(&y), epsilon = 1e-12);
        assert!(x.dot(&mx) > 0.0);
    }
    Ok(())
}
