use nalgebra_sparse::{
    CsrMatrix,
    na::{DMatrix, DVector, linalg::SVD},
};
use nalgebra_sparse_linalg::svd::{TruncatedSVD, TruncatedSVDConfig};
use rand::{Rng, SeedableRng, rngs::StdRng};

fn assert_relative_spectrum(svd: &TruncatedSVD<f64>, expected: &[f64], tolerance: f64) {
    assert_eq!(svd.rank(), expected.len());
    for (i, (&actual, &expected)) in svd.singular_values.iter().zip(expected).enumerate() {
        let relative_error = (actual - expected).abs() / expected;
        assert!(
            relative_error < tolerance,
            "singular value {i}: expected {expected}, got {actual} (relative error {relative_error})",
        );
    }
}

fn reciprocal_diagonal(size: usize) -> DMatrix<f64> {
    let diagonal = DVector::from_iterator(size, (1..=size).map(|i| 1.0 / i as f64));
    DMatrix::from_diagonal(&diagonal)
}

// Each residue class contributes one outer product with sparse row and column supports.
fn sparse_signal(nrows: usize, ncols: usize, rank: usize) -> DMatrix<f64> {
    DMatrix::from_fn(nrows, ncols, |i, j| {
        if i % rank == j % rank && (i / rank).is_multiple_of(4) && (j / rank).is_multiple_of(3) {
            let weight = (rank - i % rank) as f64;
            let left = 1.0 + (i % 7) as f64 / 8.0;
            let right = 0.5 + (j % 11) as f64 / 12.0;
            weight * left * right
        } else {
            0.0
        }
    })
}

#[test]
fn randomized_svd_recovers_separated_singular_values() {
    let mut diagonal = DVector::from_element(60, 0.1);
    let expected = [10.0, 5.0, 2.0];
    diagonal.rows_mut(0, 3).copy_from_slice(&expected);
    let a = CsrMatrix::from(&DMatrix::from_diagonal(&diagonal));

    let svd = TruncatedSVD::with_seed(&a, 3, 42);

    assert_relative_spectrum(&svd, &expected, 1e-3);
    assert_eq!(svd.u.shape(), (60, 3));
    assert_eq!(svd.v_t.shape(), (3, 60));
}

#[test]
fn randomized_svd_recovers_slowly_decaying_singular_values() {
    let a = CsrMatrix::from(&reciprocal_diagonal(100));

    let svd = TruncatedSVD::with_seed(&a, 5, 42);

    assert_relative_spectrum(&svd, &[1.0, 0.5, 1.0 / 3.0, 0.25, 0.2], 1e-3);
}

#[test]
fn randomized_svd_reconstructs_tall_and_wide_rank_five_matrices() {
    for (nrows, ncols) in [(120, 80), (80, 120)] {
        let dense = sparse_signal(nrows, ncols, 5);
        let a = CsrMatrix::from(&dense);

        let svd = TruncatedSVD::with_seed(&a, 5, 42);

        assert_eq!(svd.u.shape(), (nrows, 5));
        assert_eq!(svd.v_t.shape(), (5, ncols));
        assert!((dense - svd.reconstruct()).norm() < 1e-8);
    }
}

#[test]
fn randomized_svd_is_orthonormal_and_near_optimal_with_noise() {
    let rank = 4;
    let mut dense = sparse_signal(200, 150, rank);
    let mut rng = StdRng::seed_from_u64(7);
    for row in 0..dense.nrows() {
        let col = rng.random_range(0..dense.ncols());
        dense[(row, col)] += rng.random_range(-0.02..0.02);
    }
    let a = CsrMatrix::from(&dense);

    let svd = TruncatedSVD::with_seed(&a, rank, 42);

    let identity = DMatrix::identity(rank, rank);
    assert!((svd.u.transpose() * &svd.u - &identity).norm() < 1e-10);
    assert!((&svd.v_t * svd.v_t.transpose() - identity).norm() < 1e-10);
    assert!(
        svd.singular_values
            .as_slice()
            .windows(2)
            .all(|pair| pair[0] > pair[1])
    );
    let optimal_residual = SVD::new(dense.clone(), false, false)
        .singular_values
        .iter()
        .skip(rank)
        .map(|s| s * s)
        .sum::<f64>()
        .sqrt();
    let residual = (dense - svd.reconstruct()).norm();
    assert!(
        (residual - optimal_residual).abs() < 1e-6 * optimal_residual,
        "residual {residual} differs from optimal {optimal_residual}",
    );
}

#[test]
fn same_seed_reproduces_all_factors_bit_for_bit() {
    let a = CsrMatrix::from(&reciprocal_diagonal(100));

    let first = TruncatedSVD::with_seed(&a, 5, 42);
    let second = TruncatedSVD::with_seed(&a, 5, 42);

    for (first, second) in [
        (first.u.as_slice(), second.u.as_slice()),
        (
            first.singular_values.as_slice(),
            second.singular_values.as_slice(),
        ),
        (first.v_t.as_slice(), second.v_t.as_slice()),
    ] {
        assert_eq!(first.len(), second.len());
        for (&first, &second) in first.iter().zip(second) {
            assert_eq!(first.to_bits(), second.to_bits());
        }
    }
}

#[test]
fn oversampling_and_power_iterations_improve_the_spectrum() {
    let a = CsrMatrix::from(&reciprocal_diagonal(100));
    let rank = 5;
    let baseline = TruncatedSVDConfig::new()
        .with_seed(42)
        .with_oversampling(0)
        .with_power_iterations(0);
    let improved = baseline.with_oversampling(12).with_power_iterations(3);

    let baseline_svd = TruncatedSVD::with_config(&a, rank, baseline);
    let improved_svd = TruncatedSVD::with_config(&a, rank, improved);

    let expected = [1.0, 0.5, 1.0 / 3.0, 0.25, 0.2];
    let expected_vector = DVector::from_column_slice(&expected);
    let baseline_error = (&baseline_svd.singular_values - &expected_vector).norm();
    let improved_error = (&improved_svd.singular_values - &expected_vector).norm();
    assert!(improved_error < 0.1 * baseline_error);
    assert_relative_spectrum(&improved_svd, &expected, 1e-3);

    let q = TruncatedSVD::range_random_with_config(&a, rank, improved);
    assert_eq!(q.shape(), (100, 17));
    assert!((q.transpose() * q - DMatrix::identity(17, 17)).norm() < 1e-10);
    assert_eq!(TruncatedSVD::range_random(&a, rank).shape(), (100, rank));
}

#[test]
fn empty_inputs_and_zero_rank_preserve_factor_shapes() {
    let config = TruncatedSVDConfig::new().with_seed(42);
    for (nrows, ncols, k) in [
        (0, 0, 0),
        (0, 0, 3),
        (0, 5, 0),
        (0, 5, 3),
        (5, 0, 0),
        (5, 0, 3),
        (5, 7, 0),
    ] {
        let a = CsrMatrix::from(&DMatrix::<f64>::identity(nrows, ncols));

        let svd = TruncatedSVD::new(&a, k);

        assert_eq!(svd.rank(), 0);
        assert!(svd.singular_values.is_empty());
        assert_eq!(svd.u.shape(), (nrows, 0));
        assert_eq!(svd.v_t.shape(), (0, ncols));
        assert_eq!(svd.reconstruct(), DMatrix::zeros(nrows, ncols));
        assert_eq!(TruncatedSVD::range_random(&a, k).shape(), (nrows, 0));
        assert_eq!(
            TruncatedSVD::range_random_with_config(&a, k, config).shape(),
            (nrows, 0)
        );
    }
}

#[test]
fn components_are_capped_by_the_smaller_dimension() {
    let dense = DMatrix::from_fn(100, 60, |i, j| if i == j { (60 - j) as f64 } else { 0.0 });
    let a = CsrMatrix::from(&dense);

    let svd = TruncatedSVD::with_seed(&a, 80, 42);

    assert_eq!(svd.rank(), 60);
    assert_eq!(svd.u.shape(), (100, 60));
    assert_eq!(svd.v_t.shape(), (60, 60));
    assert!((dense - svd.reconstruct()).norm() < 1e-8);
}

#[test]
fn oversampling_is_capped_even_when_the_requested_width_overflows() {
    let a = CsrMatrix::<f64>::zeros(80, 60);
    let config = TruncatedSVDConfig::new()
        .with_oversampling(usize::MAX)
        .with_power_iterations(0)
        .with_seed(42);

    assert_eq!(
        TruncatedSVD::range_random_with_config(&a, 3, config).shape(),
        (80, 60)
    );
    assert_eq!(TruncatedSVD::with_config(&a, 3, config).rank(), 3);
}

#[test]
fn randomized_svd_of_a_zero_matrix_has_finite_factors() {
    let a = CsrMatrix::<f64>::zeros(80, 80);

    let svd = TruncatedSVD::with_seed(&a, 5, 42);

    assert_eq!(svd.singular_values, DVector::zeros(5));
    assert!(svd.u.iter().chain(svd.v_t.iter()).all(|x| x.is_finite()));
    assert_eq!(svd.reconstruct(), DMatrix::zeros(80, 80));
}

#[test]
fn dense_fallback_reconstructs_very_tall_and_very_wide_sparse_inputs() {
    let rank = 3;
    let config = TruncatedSVDConfig::new()
        .with_oversampling(0)
        .with_power_iterations(0)
        .with_seed(42);
    for (nrows, ncols) in [(500, 4), (4, 500)] {
        let dense = sparse_signal(nrows, ncols, rank);
        let a = CsrMatrix::from(&dense);

        let svd = TruncatedSVD::with_config(&a, rank, config);

        assert_eq!(svd.u.shape(), (nrows, rank));
        assert_eq!(svd.v_t.shape(), (rank, ncols));
        assert!((dense - svd.reconstruct()).norm() < 1e-8);
    }
}

#[test]
fn f32_svd_works_on_both_paths() {
    let expected = [10.0_f32, 5.0, 2.0];
    for (nrows, ncols) in [(12, 8), (80, 60)] {
        let retained = DMatrix::from_fn(nrows, ncols, |i, j| {
            if i == j {
                expected.get(i).copied().unwrap_or(0.0)
            } else {
                0.0
            }
        });
        let dense = &retained
            + DMatrix::from_fn(nrows, ncols, |i, j| {
                if i == j && i >= expected.len() { 0.05 } else { 0.0 }
            });
        let a = CsrMatrix::from(&dense);

        let svd = TruncatedSVD::with_seed(&a, expected.len(), 42);

        assert_eq!(svd.singular_values.len(), expected.len());
        for (&value, expected) in svd.singular_values.iter().zip(expected) {
            assert!((value - expected).abs() < 1e-4);
        }
        assert!((svd.reconstruct() - retained).norm() < 1e-3);
    }
}
