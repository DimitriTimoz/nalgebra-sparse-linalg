use nalgebra_sparse::{
    CsrMatrix,
    convert::serial::convert_csr_dense,
    na::{
        ComplexField, DMatrix, DVector, convert,
        linalg::{QR, SVD},
    },
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Normal, num_traits::Float};

/// Options for the randomized range finder used by [`TruncatedSVD`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TruncatedSVDConfig {
    /// Number of extra Gaussian samples beyond the requested rank.
    pub oversampling: usize,
    /// Number of subspace iterations, with two sparse matrix products per iteration.
    pub power_iterations: usize,
    /// Seed for repeatable results. `None` uses the thread-local RNG.
    pub seed: Option<u64>,
}

impl Default for TruncatedSVDConfig {
    fn default() -> Self {
        Self {
            oversampling: 10,
            power_iterations: 2,
            seed: None,
        }
    }
}

impl TruncatedSVDConfig {
    /// Uses ten extra samples, two power iterations, and the thread-local RNG.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the number of extra samples. The basis width is capped by the smaller matrix dimension.
    #[must_use]
    pub fn with_oversampling(mut self, oversampling: usize) -> Self {
        self.oversampling = oversampling;
        self
    }

    /// Sets the number of re-orthogonalized power iterations. Zero skips subspace iteration.
    #[must_use]
    pub fn with_power_iterations(mut self, power_iterations: usize) -> Self {
        self.power_iterations = power_iterations;
        self
    }

    /// Seeds the randomized range finder.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    fn sample_count(self, rank: usize, min_dim: usize) -> usize {
        rank.saturating_add(self.oversampling).min(min_dim)
    }
}

/// The leading singular components of a sparse matrix.
///
/// For an input with shape `m × n` and `r` retained components, `u` has shape
/// `m × r`, `singular_values` has length `r`, and `v_t` has shape `r × n`.
///
/// ```
/// use nalgebra_sparse::{CsrMatrix, na::DMatrix};
/// use nalgebra_sparse_linalg::svd::TruncatedSVD;
///
/// let dense = DMatrix::from_row_slice(2, 2, &[3.0_f64, 0.0, 0.0, 1.0]);
/// let sparse = CsrMatrix::from(&dense);
/// let svd = TruncatedSVD::new(&sparse, 1);
///
/// assert_eq!(svd.rank(), 1);
/// assert_eq!(svd.v_t.shape(), (1, 2));
/// assert!((svd.reconstruct()[(0, 0)] - 3.0).abs() < 1e-12);
/// ```
#[derive(Debug, Clone)]
pub struct TruncatedSVD<T: ComplexField> {
    /// Left singular vectors stored as columns.
    pub u: DMatrix<T>,
    /// Singular values in descending order.
    pub singular_values: DVector<T::RealField>,
    /// Right singular vectors stored as rows.
    pub v_t: DMatrix<T>,
}

impl<T: ComplexField> TruncatedSVD<T> {
    /// Returns the number of retained singular components, including zero singular values.
    pub fn rank(&self) -> usize {
        self.singular_values.len()
    }

    /// Forms the dense approximation `U Σ Vᵀ` with the shape of the input matrix.
    pub fn reconstruct(&self) -> DMatrix<T> {
        let mut scaled_u = self.u.clone();
        for (mut column, value) in scaled_u.column_iter_mut().zip(self.singular_values.iter()) {
            column *= T::from_real(value.clone());
        }
        scaled_u * &self.v_t
    }
}

impl<T: Copy + ComplexField + Float> TruncatedSVD<T> {
    /// Estimates a basis for the range of `a` using the default configuration.
    ///
    /// Returns the first `min(k, a.nrows(), a.ncols())` orthonormal basis columns.
    /// Use [`Self::range_random_with_config`] to retain the oversampled columns.
    pub fn range_random(a: &CsrMatrix<T>, k: usize) -> DMatrix<T> {
        let q = Self::range_random_with_config(a, k, TruncatedSVDConfig::default());
        let rank = k.min(q.ncols());
        q.resize_horizontally(rank, T::zero())
    }

    /// Estimates an orthonormal basis for the range of `a` by Gaussian sampling
    /// and re-orthogonalized power iterations (Halko, Martinsson, and Tropp, Algorithm 4.4).
    ///
    /// Returns up to `k + config.oversampling` columns, capped by the smaller
    /// matrix dimension. A zero target rank or empty input returns zero columns.
    pub fn range_random_with_config(
        a: &CsrMatrix<T>,
        k: usize,
        config: TruncatedSVDConfig,
    ) -> DMatrix<T> {
        let min_dim = a.nrows().min(a.ncols());
        if k == 0 || min_dim == 0 {
            return DMatrix::zeros(a.nrows(), 0);
        }

        let samples = config.sample_count(k, min_dim);
        let omega = match config.seed {
            Some(seed) => Self::gaussian_matrix(a.ncols(), samples, &mut StdRng::seed_from_u64(seed)),
            None => Self::gaussian_matrix(a.ncols(), samples, &mut rand::rng()),
        };
        let mut q = QR::new(a * &omega).q();

        for _ in 0..config.power_iterations {
            // Gather Aᵀ Q from the CSR rows without building a sparse transpose.
            let mut z = DMatrix::<T>::zeros(a.ncols(), samples);
            for (i, row) in a.row_iter().enumerate() {
                for (&j, &value) in row.col_indices().iter().zip(row.values()) {
                    for component in 0..samples {
                        z[(j, component)] += value * q[(i, component)];
                    }
                }
            }
            let qz = QR::new(z).q();
            q = QR::new(a * &qz).q();
        }

        q
    }

    fn gaussian_matrix(nrows: usize, ncols: usize, rng: &mut impl Rng) -> DMatrix<T> {
        let normal = Normal::new(0.0_f64, 1.0).unwrap();
        DMatrix::from_fn(nrows, ncols, |_, _| convert(normal.sample(rng)))
    }

    /// Computes the leading `k` singular components using the default configuration.
    pub fn new(matrix: &CsrMatrix<T>, k: usize) -> Self {
        Self::with_config(matrix, k, TruncatedSVDConfig::default())
    }

    /// Computes the leading `k` singular components with a reproducible random sample.
    pub fn with_seed(matrix: &CsrMatrix<T>, k: usize, seed: u64) -> Self {
        Self::with_config(matrix, k, TruncatedSVDConfig::new().with_seed(seed))
    }

    /// Computes the leading `k` singular components with the specified range finder options.
    ///
    /// Matrices with a smaller dimension of at most 50 and at most 25,000
    /// entries use a dense SVD, as do requests whose oversampled basis reaches
    /// the smaller dimension. Other requests compute the SVD of `Qᵀ A` and
    /// lift its left singular vectors back to the original row space (Halko,
    /// Martinsson, and Tropp, Algorithm 5.1).
    ///
    /// The number of retained components is `min(k, nrows, ncols)`. A zero
    /// target rank or empty input returns empty factors with the corresponding shapes.
    pub fn with_config(matrix: &CsrMatrix<T>, k: usize, config: TruncatedSVDConfig) -> Self {
        let (nrows, ncols) = (matrix.nrows(), matrix.ncols());
        let min_dim = nrows.min(ncols);
        let k = k.min(min_dim);
        if k == 0 {
            return Self {
                u: DMatrix::zeros(nrows, 0),
                singular_values: DVector::zeros(0),
                v_t: DMatrix::zeros(0, ncols),
            };
        }

        let samples = config.sample_count(k, min_dim);
        let small_matrix = min_dim <= 50 && nrows.saturating_mul(ncols) <= 25_000;
        let (svd, q) = if small_matrix || samples == min_dim {
            (SVD::new(convert_csr_dense(matrix), true, true), None)
        } else {
            let q = Self::range_random_with_config(matrix, k, config);
            // Accumulate Qᵀ A directly into the reduced matrix.
            let mut b = DMatrix::zeros(samples, ncols);
            for (i, row) in matrix.row_iter().enumerate() {
                for (&j, &value) in row.col_indices().iter().zip(row.values()) {
                    for component in 0..samples {
                        b[(component, j)] += q[(i, component)] * value;
                    }
                }
            }
            (SVD::new(b, true, true), Some(q))
        };

        let u_small = svd.u.expect("SVD computed left singular vectors");
        let u = u_small.columns(0, k);
        Self {
            u: match q {
                Some(q) => q * u,
                None => u.into_owned(),
            },
            singular_values: svd.singular_values.rows(0, k).into_owned(),
            v_t: svd
                .v_t
                .expect("SVD computed right singular vectors")
                .rows(0, k)
                .into_owned(),
        }
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn test_truncated_svd() {
        use nalgebra_sparse::CsrMatrix;
        use nalgebra_sparse::na::DMatrix;

        let dense_matrix = DMatrix::from_row_slice(3, 3, &[
            1.0, 2.0, 0.0,
            0.0, 3.0, 4.0,
            5.0, 6.0, 7.0,
        ]);
        let a = CsrMatrix::from(&dense_matrix);

        let svd = super::TruncatedSVD::new(&a, 2);
        assert_eq!(svd.u.nrows(), 3);
        assert_eq!(svd.u.ncols(), 2);
        assert_eq!(svd.singular_values.len(), 2);
        assert_eq!(svd.v_t.shape(), (2, 3));
        
        // Check that singular values are in descending order
        assert!(svd.singular_values[0] >= svd.singular_values[1]);
        assert!(svd.singular_values[1] > 0.0);
    }

    #[test]
    fn test_truncated_svd_single_rank() {
        use nalgebra_sparse::CsrMatrix;
        use nalgebra_sparse::na::DMatrix;

        // Create a rank-1 matrix
        let dense_matrix = DMatrix::from_row_slice(3, 2, &[
            1.0, 2.0,
            2.0, 4.0,
            3.0, 6.0,
        ]);
        let a = CsrMatrix::from(&dense_matrix);

        let svd = super::TruncatedSVD::new(&a, 1);
        assert_eq!(svd.u.nrows(), 3);
        assert_eq!(svd.u.ncols(), 1);
        assert_eq!(svd.singular_values.len(), 1);
        assert!(svd.singular_values[0] > 0.0);
    }

    #[test]
    fn test_truncated_svd_zero_rank() {
        use nalgebra_sparse::CsrMatrix;
        use nalgebra_sparse::na::DMatrix;

        let dense_matrix = DMatrix::from_row_slice(3, 3, &[
            1.0, 2.0, 0.0,
            0.0, 3.0, 4.0,
            5.0, 6.0, 7.0,
        ]);
        let a = CsrMatrix::from(&dense_matrix);

        let svd = super::TruncatedSVD::new(&a, 0);
        assert_eq!(svd.u.nrows(), 3);
        assert_eq!(svd.u.ncols(), 0);
        assert_eq!(svd.singular_values.len(), 0);
        assert_eq!(svd.v_t.shape(), (0, 3));
    }

    #[test]
    fn test_truncated_svd_identity_matrix() {
        use nalgebra_sparse::CsrMatrix;
        use nalgebra_sparse::na::DMatrix;

        // Identity matrix has known singular values: all 1.0
        let dense_matrix = DMatrix::<f64>::identity(4, 4);
        let a = CsrMatrix::from(&dense_matrix);

        let svd = super::TruncatedSVD::new(&a, 3);
        assert_eq!(svd.u.nrows(), 4);
        assert_eq!(svd.u.ncols(), 3);
        assert_eq!(svd.singular_values.len(), 3);
        
        // All singular values should be approximately 1.0
        for &val in svd.singular_values.iter() {
            assert!((val - 1.0f64).abs() < 1e-10f64, "Singular value {} should be close to 1.0", val);
        }
        
        // Check that singular values are in descending order
        for i in 1..svd.singular_values.len() {
            assert!(svd.singular_values[i-1] >= svd.singular_values[i]);
        }
    }

    #[test]
    fn test_truncated_svd_diagonal_matrix() {
        use nalgebra_sparse::CsrMatrix;
        use nalgebra_sparse::na::DMatrix;

        // Create a diagonal matrix with known singular values
        let mut dense_matrix = DMatrix::<f64>::zeros(4, 4);
        dense_matrix[(0, 0)] = 5.0;
        dense_matrix[(1, 1)] = 3.0;
        dense_matrix[(2, 2)] = 2.0;
        dense_matrix[(3, 3)] = 1.0;
        
        let a = CsrMatrix::from(&dense_matrix);

        let svd = super::TruncatedSVD::new(&a, 3);
        assert_eq!(svd.u.nrows(), 4);
        assert_eq!(svd.u.ncols(), 3);
        assert_eq!(svd.singular_values.len(), 3);
        
        // Check that singular values are approximately correct and in descending order
        let expected = [5.0, 3.0, 2.0];
        for (i, &expected_val) in expected.iter().enumerate() {
            assert!(
                (svd.singular_values[i] - expected_val).abs() < 1e-10f64,
                "Singular value {} should be close to {}, got {}",
                i, expected_val, svd.singular_values[i]
            );
        }
    }

    #[test]
    fn test_truncated_svd_rank_deficient_matrix() {
        use nalgebra_sparse::CsrMatrix;
        use nalgebra_sparse::na::DMatrix;

        // Create a rank-2 matrix (two identical rows)
        let dense_matrix = DMatrix::from_row_slice(4, 3, &[
            1.0, 2.0, 3.0,
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0,
            7.0, 8.0, 9.0,
        ]);
        let a = CsrMatrix::from(&dense_matrix);

        let svd = super::TruncatedSVD::new(&a, 3);
        assert_eq!(svd.u.nrows(), 4);
        assert_eq!(svd.u.ncols(), 3);
        assert_eq!(svd.singular_values.len(), 3);
        
        // The third singular value should be much smaller than the first two
        // due to rank deficiency
        assert!(svd.singular_values[0] > svd.singular_values[1]);
        assert!(svd.singular_values[2] < svd.singular_values[1] * 0.1);
    }

    #[test]
    fn test_truncated_svd_orthogonality() {
        use nalgebra_sparse::CsrMatrix;
        use nalgebra_sparse::na::DMatrix;

        // Create a random-like matrix for testing orthogonality
        let dense_matrix = DMatrix::from_row_slice(5, 4, &[
            1.0, 2.0, 0.0, 1.0,
            0.0, 3.0, 4.0, 2.0,
            5.0, 6.0, 7.0, 0.0,
            2.0, 1.0, 3.0, 4.0,
            1.0, 0.0, 2.0, 5.0,
        ]);
        let a = CsrMatrix::from(&dense_matrix);

        let svd = super::TruncatedSVD::new(&a, 3);
        
        // Check that U columns are orthonormal (U^T * U should be identity)
        let u_t_u = svd.u.transpose() * &svd.u;
        
        // Check diagonal elements are close to 1
        for i in 0..u_t_u.nrows() {
            assert!(
                (u_t_u[(i, i)] - 1.0f64).abs() < 1e-10,
                "Diagonal element ({}, {}) should be close to 1.0, got {}",
                i, i, u_t_u[(i, i)]
            );
        }
        
        // Check off-diagonal elements are close to 0
        for i in 0..u_t_u.nrows() {
            for j in 0..u_t_u.ncols() {
                if i != j {
                    assert!(
                        u_t_u[(i, j)].abs() < 1e-10f64,
                        "Off-diagonal element ({}, {}) should be close to 0.0, got {}",
                        i, j, u_t_u[(i, j)]
                    );
                }
            }
        }
    }

    #[test]
    fn test_truncated_svd_reconstruction_approximation() {
        use nalgebra_sparse::CsrMatrix;
        use nalgebra_sparse::na::DMatrix;

        let dense_matrix = DMatrix::from_row_slice(3, 3, &[
            4.0, 0.0, 0.0,
            0.0, 3.0, 0.0,
            0.0, 0.0, 2.0,
        ]);
        let a = CsrMatrix::from(&dense_matrix);

        let svd = super::TruncatedSVD::new(&a, 2);
        let mut expected = dense_matrix;
        expected[(2, 2)] = 0.0;
        assert!((svd.reconstruct() - expected).norm() < 1e-10);
    }

    #[test]
    fn test_truncated_svd_larger_k_than_rank() {
        use nalgebra_sparse::CsrMatrix;
        use nalgebra_sparse::na::DMatrix;

        // Create a 4x3 matrix (rank at most 3)
        let dense_matrix = DMatrix::from_row_slice(4, 3, &[
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0,
            7.0, 8.0, 9.0,
            10.0, 11.0, 12.0,
        ]);
        let a = CsrMatrix::from(&dense_matrix);

        // Request more singular values than the rank
        let svd = super::TruncatedSVD::new(&a, 5);
        
        // Should return at most min(m, n) singular values
        assert!(svd.u.ncols() <= 3);
        assert!(svd.singular_values.len() <= 3);
        assert_eq!(svd.u.nrows(), 4);
        
        // All returned singular values should be positive
        for &val in svd.singular_values.iter() {
            assert!(val > -0.01f64, "Singular value {} should be positive", val);
        }
    }
}
