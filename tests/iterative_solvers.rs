//! Tests for all iterative solvers in nalgebra-sparse-linalg

use nalgebra_sparse::{na::DVector, CscMatrix, CsrMatrix};
use nalgebra_sparse_linalg::iteratives::{
    biconjugate_gradient, conjugate_gradient, gauss_seidel, jacobi, relaxation,
};

fn get_identity_and_rhs(n: usize, rhs_val: f64) -> (CsrMatrix<f64>, DVector<f64>) {
    (CsrMatrix::identity(n), DVector::from_vec(vec![rhs_val; n]))
}

fn get_simple_csr() -> (CsrMatrix<f64>, DVector<f64>, DVector<f64>) {
    // Matrix: [4 1 0; 1 3 1; 0 1 2]
    let n = 3;
    let rows = vec![0, 2, 5, 7];
    let cols = vec![0, 1, 0, 1, 2, 1, 2];
    let vals = vec![4.0, 1.0, 1.0, 3.0, 1.0, 1.0, 2.0];
    let a = CsrMatrix::try_from_csr_data(n, n, rows, cols, vals).unwrap();
    let x_true = DVector::from_vec(vec![1.0, 2.0, 3.0]);
    let b = &a * &x_true;
    (a, b, x_true)
}

fn get_diagonal_dominant() -> (CsrMatrix<f64>, DVector<f64>, DVector<f64>) {
    // Matrix: [10 2 0; 3 15 4; 0 1 8]
    let n = 3;
    let rows = vec![0, 2, 5, 7];
    let cols = vec![0, 1, 0, 1, 2, 1, 2];
    let vals = vec![10.0, 2.0, 3.0, 15.0, 4.0, 1.0, 8.0];
    let a = CsrMatrix::try_from_csr_data(n, n, rows, cols, vals).unwrap();
    let x_true = DVector::from_vec(vec![2.0, -1.0, 3.0]);
    let b = &a * &x_true;
    (a, b, x_true)
}

fn get_sparse_large() -> (CsrMatrix<f64>, DVector<f64>, DVector<f64>) {
    // 5x5 sparse matrix with known solution
    let n = 5;
    let rows = vec![0, 2, 4, 7, 9, 11];
    let cols = vec![0, 1, 0, 2, 1, 2, 3, 2, 4, 3, 4];
    let vals = vec![5.0, 1.0, 1.0, 4.0, 2.0, 7.0, 1.0, 3.0, 8.0, 2.0, 6.0];
    let a = CsrMatrix::try_from_csr_data(n, n, rows, cols, vals).unwrap();
    let x_true = DVector::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let b = &a * &x_true;
    (a, b, x_true)
}

fn get_sdp_matrix() -> (CsrMatrix<f64>, DVector<f64>, DVector<f64>) {
    // Symmetric positive definite: [6 2 1; 2 5 2; 1 2 4]
    let n = 3;
    let rows = vec![0, 3, 6, 9];
    let cols = vec![0, 1, 2, 0, 1, 2, 0, 1, 2];
    let vals = vec![6.0, 2.0, 1.0, 2.0, 5.0, 2.0, 1.0, 2.0, 4.0];
    
    let a = CsrMatrix::try_from_csr_data(n, n, rows, cols, vals).unwrap();
    let x_true = DVector::from_vec(vec![1.0, 2.0, 3.0]);
    let b = &a * &x_true;
    (a, b, x_true)
}

#[test]
fn test_jacobi() {
    let (a, b) = get_identity_and_rhs(3, 1.0);
    let result = jacobi::solve(&a, &b, 100, 1e-10);
    assert!(result.is_some());
    assert!((result.unwrap() - b).amax() < 1e-8);
}

#[test]
fn test_gauss_seidel() {
    let (a, b) = get_identity_and_rhs(3, 1.0);
    let result = gauss_seidel::solve(&a, &b, 100, 1e-10);
    assert!(result.is_some());
    assert!((result.unwrap() - b).amax() < 1e-8);
}

#[test]
fn test_relaxation() {
    let (a, b) = get_identity_and_rhs(3, 1.0);
    let result = relaxation::solve(&a, &b, 100, 0.8, 1e-10);
    assert!(result.is_some());
    assert!((result.unwrap() - b).amax() < 1e-8);
}

#[test]
fn test_conjugate_gradient() {
    let (a, b) = get_identity_and_rhs(3, 2.0);
    let result = conjugate_gradient::solve(&a, &b, 100, 1e-10);
    assert!(result.is_some());
    assert!((result.unwrap() - b).amax() < 1e-8);
}

#[test]
fn test_biconjugate_gradient() {
    let (a, b) = get_identity_and_rhs(3, 2.0);
    let result = biconjugate_gradient::solve(&a, &b, 100, 1e-10);
    assert!(result.is_some());
    assert!((result.unwrap() - b).amax() < 1e-8);
}

#[test]
fn test_jacobi_nontrivial() {
    let (a, b, x_true) = get_simple_csr();
    let result = jacobi::solve(&a, &b, 500, 1e-8);
    assert!(result.is_some());
    assert!((result.unwrap() - x_true).amax() < 1e-6);
}

#[test]
fn test_gauss_seidel_nontrivial() {
    let (a, b, x_true) = get_simple_csr();
    let result = gauss_seidel::solve(&a, &b, 500, 1e-8);
    assert!(result.is_some());
    assert!((result.unwrap() - x_true).amax() < 1e-6);
}

#[test]
fn test_relaxation_nontrivial() {
    let (a, b, x_true) = get_simple_csr();
    let result = relaxation::solve(&a, &b, 500, 0.8, 1e-8);
    assert!(result.is_some());
    assert!((result.unwrap() - x_true).amax() < 1e-6);
}

#[test]
fn test_conjugate_gradient_nontrivial() {
    let (a, b, x_true) = get_simple_csr();
    let result = conjugate_gradient::solve(&a, &b, 500, 1e-8);
    assert!(result.is_some());
    assert!((result.unwrap() - x_true).amax() < 1e-6);
}

#[test]
fn test_biconjugate_gradient_nontrivial() {
    let (a, b, x_true) = get_simple_csr();
    let result = biconjugate_gradient::solve(&a, &b, 500, 1e-8);
    assert!(result.is_some());
    assert!((result.unwrap() - x_true).amax() < 1e-6);
}

#[test]
fn test_jacobi_diagonal_dominant() {
    let (a, b, x_true) = get_diagonal_dominant();
    let result = jacobi::solve(&a, &b, 1000, 1e-8);
    assert!(result.is_some());
    assert!((result.unwrap() - x_true).amax() < 1e-6);
}

#[test]
fn test_gauss_seidel_diagonal_dominant() {
    let (a, b, x_true) = get_diagonal_dominant();
    let result = gauss_seidel::solve(&a, &b, 1000, 1e-8);
    assert!(result.is_some());
    assert!((result.unwrap() - x_true).amax() < 1e-6);
}

#[test]
fn test_relaxation_diagonal_dominant() {
    let (a, b, x_true) = get_diagonal_dominant();
    let result = relaxation::solve(&a, &b, 1000, 0.8, 1e-8);
    assert!(result.is_some());
    assert!((result.unwrap() - x_true).amax() < 1e-6);
}


#[test]
fn test_biconjugate_gradient_diagonal_dominant() {
    let (a, b, x_true) = get_diagonal_dominant();
    let result = biconjugate_gradient::solve(&a, &b, 1000, 1e-8);
    assert!(result.is_some());
    assert!((result.unwrap() - x_true).amax() < 1e-6);
}

#[test]
fn test_conjugate_gradient_csc() {
    // The SPD matrix is symmetric, so its CSC arrays equal its CSR arrays.
    let a = CscMatrix::try_from_csc_data(
        3,
        3,
        vec![0, 3, 6, 9],
        vec![0, 1, 2, 0, 1, 2, 0, 1, 2],
        vec![6.0, 2.0, 1.0, 2.0, 5.0, 2.0, 1.0, 2.0, 4.0],
    )
    .unwrap();
    let x_true = DVector::<f64>::from_vec(vec![1.0, 2.0, 3.0]);
    let b = &a * &x_true;
    let result = conjugate_gradient::solve(&a, &b, 1000, 1e-8);
    assert!(result.is_some());
    assert!((result.unwrap() - x_true).amax() < 1e-6);
}

#[test]
fn test_biconjugate_gradient_csc() {
    // Non-symmetric matrix [10 2 0; 3 15 4; 0 1 8] stored column by column.
    let a = CscMatrix::try_from_csc_data(
        3,
        3,
        vec![0, 2, 5, 7],
        vec![0, 1, 0, 1, 2, 1, 2],
        vec![10.0, 3.0, 2.0, 15.0, 1.0, 4.0, 8.0],
    )
    .unwrap();
    let x_true = DVector::<f64>::from_vec(vec![2.0, -1.0, 3.0]);
    let b = &a * &x_true;
    let result = biconjugate_gradient::solve(&a, &b, 1000, 1e-8);
    assert!(result.is_some());
    assert!((result.unwrap() - x_true).amax() < 1e-6);
}

#[test]
fn test_conjugate_gradient_with_initial_guess() {
    let (a, b, x_true) = get_sdp_matrix();
    let mut x = DVector::from_vec(vec![0.5, 0.5, 0.5]);
    let converged = conjugate_gradient::solve_with_initial_guess(&a, &b, &mut x, 1000, 1e-8);
    assert!(converged);
    assert!((x - x_true).amax() < 1e-6);
}

#[test]
fn test_jacobi_with_initial_guess() {
    let (a, b, x_true) = get_diagonal_dominant();
    let mut x = DVector::from_vec(vec![1.0, 1.0, 1.0]);
    let converged = jacobi::solve_with_initial_guess(&a, &b, &mut x, 1000, 1e-8);
    assert!(converged);
    assert!((x - x_true).amax() < 1e-6);
}

#[test]
fn test_f32_solvers() {
    // SPD system for CG
    let rows = vec![0, 3, 6, 9];
    let cols = vec![0, 1, 2, 0, 1, 2, 0, 1, 2];
    let vals: Vec<f32> = vec![6.0, 2.0, 1.0, 2.0, 5.0, 2.0, 1.0, 2.0, 4.0];
    let a_spd = CsrMatrix::try_from_csr_data(3, 3, rows, cols, vals).unwrap();
    let x_spd = DVector::<f32>::from_vec(vec![1.0, 2.0, 3.0]);
    let b_spd = &a_spd * &x_spd;
    let result = conjugate_gradient::solve(&a_spd, &b_spd, 1000, 1e-4f32);
    assert!(result.is_some());
    assert!((result.unwrap() - &x_spd).amax() < 1e-3);

    // Diagonally dominant system for Jacobi and Gauss-Seidel
    let rows = vec![0, 2, 5, 7];
    let cols = vec![0, 1, 0, 1, 2, 1, 2];
    let vals: Vec<f32> = vec![10.0, 2.0, 3.0, 15.0, 4.0, 1.0, 8.0];
    let a_dd = CsrMatrix::try_from_csr_data(3, 3, rows, cols, vals).unwrap();
    let x_dd = DVector::<f32>::from_vec(vec![2.0, -1.0, 3.0]);
    let b_dd = &a_dd * &x_dd;

    let result = jacobi::solve(&a_dd, &b_dd, 1000, 1e-4f32);
    assert!(result.is_some());
    assert!((result.unwrap() - &x_dd).amax() < 1e-3);

    let result = gauss_seidel::solve(&a_dd, &b_dd, 1000, 1e-4f32);
    assert!(result.is_some());
    assert!((result.unwrap() - &x_dd).amax() < 1e-3);
}


#[test]
fn test_biconjugate_gradient_sparse_large() {
    let (a, b, x_true) = get_sparse_large();
    let result = biconjugate_gradient::solve(&a, &b, 2000, 1e-8);
    assert!(result.is_some());
    assert!((result.unwrap() - x_true).amax() < 1e-6);
}

#[test]
fn test_conjugate_gradient_sdp() {
    let (a, b, x_true) = get_sdp_matrix();
    let result = conjugate_gradient::solve(&a, &b, 1000, 1e-8);
    assert!(result.is_some());
    assert!((result.unwrap() - x_true).amax() < 1e-6);
}

#[cfg(feature = "amg")]
mod amg {
    use super::*;
    use nalgebra_sparse_linalg::iteratives::amg::solve_with_initial_guess;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    /// 1000x1000 tridiagonal (-1, 3, -1) matrix with a deterministic random solution.
    fn get_very_large_sparse_matrix() -> (CsrMatrix<f64>, DVector<f64>, DVector<f64>) {
        let n = 1000; // Size of the matrix
        let mut row_offsets = Vec::with_capacity(n + 1);
        let mut col_indices = Vec::new();
        let mut values = Vec::new();

        row_offsets.push(0);
        let mut nnz = 0;

        for i in 0..n {
            // Add elements for row i
            if i > 0 {
                // Element (i, i-1)
                col_indices.push(i - 1);
                values.push(-1.0);
                nnz += 1;
            }

            // Element (i, i) - Diagonal
            col_indices.push(i);
            values.push(3.0); // Ensure diagonal dominance for stability
            nnz += 1;

            if i < n - 1 {
                // Element (i, i+1)
                col_indices.push(i + 1);
                values.push(-1.0);
                nnz += 1;
            }
            row_offsets.push(nnz);
        }
        let mut rng = StdRng::seed_from_u64(42);
        let a = CsrMatrix::try_from_csr_data(n, n, row_offsets, col_indices, values).unwrap();
        let x_true = DVector::<f64>::from_fn(n, |_, _| rng.random_range(-1.0..1.0));
        let b = &a * &x_true; // Calculate RHS vector b = A * x_true
        (a, b, x_true)
    }

    #[test]
    fn test_amg() {
        let (a_orig, b, x_true) = get_very_large_sparse_matrix();
        let n = a_orig.nrows();
        let mut x = DVector::zeros(n);
        let tol = 1e-8;

        let converged = solve_with_initial_guess(a_orig, &b, &mut x, 10000, tol, 0.8);
        assert!(converged);

        assert!((x - &x_true).amax() < tol);
    }

    #[test]
    fn test_amg_with_zero_rhs() {
        let (a, _, _) = get_very_large_sparse_matrix();
        let n = a.nrows();
        let b = DVector::<f64>::zeros(n);
        let mut x = DVector::<f64>::zeros(n);
        let tol = 1e-8;

        let converged = solve_with_initial_guess(a, &b, &mut x, 100, tol, 0.8);
        assert!(converged);
        assert!(x.amax() < tol);
    }
}
