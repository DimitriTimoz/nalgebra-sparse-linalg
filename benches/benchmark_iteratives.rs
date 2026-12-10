//! Criterion benchmarks for the iterative solvers and the truncated SVD.
//!
//! Every system is generated from a fixed seed so that all Criterion
//! iterations (and all runs) measure exactly the same problems.
//!
//! Set the `BENCH_METHOD` environment variable (case-insensitive) to run a
//! single benchmark, e.g. `BENCH_METHOD=jacobi cargo bench` or
//! `BENCH_METHOD=truncatedsvd cargo bench`.

use criterion::measurement::WallTime;
use criterion::{
    criterion_group, criterion_main, BatchSize, BenchmarkGroup, BenchmarkId, Criterion,
    PlotConfiguration,
};
use nalgebra_sparse::na::DVector;
use nalgebra_sparse::CsrMatrix;
use nalgebra_sparse_linalg::iteratives::{
    biconjugate_gradient, conjugate_gradient, gauss_seidel, jacobi, relaxation, SpMatVecMul,
};
use nalgebra_sparse_linalg::svd::TruncatedSVD;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::HashSet;
use std::env;
use std::hint::black_box;
use std::time::Duration;

/// Base seed shared by all generators.
const SEED: u64 = 0x5EED_CAFE;
/// Salt mixed into the seed used for the exact solution (and thus the right-hand side).
const RHS_SALT: u64 = 0x9E37_79B9;

/// Signature shared by all the matrix generators below.
type Generator = fn(usize, usize, u64) -> CsrMatrix<f64>;

/// Number of non-zeros per row used for the square systems of size `n`.
fn nnz_per_row_for(n: usize) -> usize {
    (n.min(40) / 10).max(2)
}

/// Random sparse CSR parts with **unique, sorted** column indices in every row.
///
/// Floyd's algorithm uses one random draw per sampled column. Each row stores
/// between one and `ncols` entries when the matrix has columns. When
/// `force_diagonal` is set and a row has a diagonal entry, that entry is reserved
/// and gets a strictly positive value.
fn random_csr_parts(
    nrows: usize,
    ncols: usize,
    nnz_per_row: usize,
    seed: u64,
    force_diagonal: bool,
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let per_row = nnz_per_row.max(1).min(ncols);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut rows = Vec::with_capacity(nrows + 1);
    let mut cols = Vec::with_capacity(nrows * per_row);
    let mut vals = Vec::with_capacity(nrows * per_row);

    rows.push(0);
    for r in 0..nrows {
        let has_diagonal = force_diagonal && r < ncols;
        let reserved = usize::from(has_diagonal);
        let population = ncols - reserved;
        let sample_count = per_row - reserved;
        let mut chosen = HashSet::with_capacity(sample_count);

        // A repeated draw selects the upper bound, which has yet to be visited.
        for upper in (population - sample_count)..population {
            let j = rng.random_range(0..=upper);
            if !chosen.insert(j) {
                chosen.insert(upper);
            }
        }

        let row_start = cols.len();
        // Map the sampled indices back to columns, skipping the reserved diagonal.
        cols.extend(
            chosen
                .into_iter()
                .map(|j| j + usize::from(has_diagonal && j >= r)),
        );
        if has_diagonal {
            cols.push(r);
        }
        cols[row_start..].sort_unstable();
        for &j in &cols[row_start..] {
            // The diagonal gets a positive magnitude to aid convergence.
            let v = if has_diagonal && j == r {
                rng.random_range(1.1..3.0)
            } else {
                rng.random_range(-1.0..1.0)
            };
            vals.push(v);
        }
        rows.push(cols.len());
    }
    (rows, cols, vals)
}

/// Random sparse triplet (CSR parts) of a square matrix, diagonal always present.
fn random_sparse_triplet(
    size: usize,
    nnz_per_row: usize,
    seed: u64,
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    random_csr_parts(size, size, nnz_per_row, seed, true)
}

/// Random rectangular sparse matrix (no forced diagonal).
fn random_sparse_matrix(nrows: usize, ncols: usize, nnz_per_row: usize, seed: u64) -> CsrMatrix<f64> {
    let (rows, cols, vals) = random_csr_parts(nrows, ncols, nnz_per_row, seed, false);
    CsrMatrix::try_from_csr_data(nrows, ncols, rows, cols, vals).unwrap()
}

/// Strictly diagonally dominant nonsymmetric matrix (good for Jacobi, Gauss-Seidel, SOR).
fn generate_diag_dominant(size: usize, nnz_per_row: usize, seed: u64) -> CsrMatrix<f64> {
    let (indptr, indices, mut data) = random_sparse_triplet(size, nnz_per_row, seed);
    for (i, window) in indptr.windows(2).enumerate() {
        let (start, end) = (window[0], window[1]);
        let row_sum: f64 = indices[start..end]
            .iter()
            .zip(&data[start..end])
            .filter(|(j, _)| **j != i)
            .map(|(_, v)| v.abs())
            .sum();
        if let Ok(pos) = indices[start..end].binary_search(&i) {
            data[start + pos] = row_sum + 1.0;
        }
    }
    CsrMatrix::try_from_csr_data(size, size, indptr, indices, data).unwrap()
}

/// Symmetric positive-definite matrix `BᵀB + 5I` (Conjugate Gradient, AMG).
fn generate_spd(size: usize, nnz_per_row: usize, seed: u64) -> CsrMatrix<f64> {
    let base = {
        // `nnz_per_row / 2` is clamped to at least one entry per row.
        let (rows, cols, vals) = random_sparse_triplet(size, nnz_per_row / 2, seed);
        CsrMatrix::try_from_csr_data(size, size, rows, cols, vals).unwrap()
    };
    let at = base.transpose();
    let ata = &at * &base;
    let alpha: f64 = 5.0;
    let identity = CsrMatrix::identity(size) * alpha;
    &ata + &identity
}

/// Nonsymmetric but well-conditioned matrix (BiConjugate Gradient).
fn generate_nonsymmetric(size: usize, nnz_per_row: usize, seed: u64) -> CsrMatrix<f64> {
    // Re-use the strictly diagonally dominant generator (with a different
    // pattern) to ensure convergence while keeping the lack of symmetry.
    generate_diag_dominant(size, nnz_per_row, seed.wrapping_add(1))
}

/// Deterministic right-hand side `b = A * x` for a seeded random `x`.
fn make_rhs(a: &CsrMatrix<f64>, seed: u64) -> DVector<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    let x = DVector::<f64>::from_fn(a.nrows(), |_, _| rng.random_range(-1.0..1.0));
    a.mul_vec(&x)
}

/// Whether the benchmark `name` is selected by the `BENCH_METHOD` filter.
fn is_selected(filter: Option<&str>, name: &str) -> bool {
    filter.is_none_or(|m| m.eq_ignore_ascii_case(name))
}

/// Benchmarks one solver on freshly (but deterministically) generated systems of size `n`.
fn bench_solver<S>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    filter: Option<&str>,
    name: &str,
    n: usize,
    generate: Generator,
    solve: S,
) where
    S: Fn(CsrMatrix<f64>, &DVector<f64>) -> bool,
{
    if !is_selected(filter, name) {
        return;
    }
    let nnz = nnz_per_row_for(n);
    let seed = SEED.wrapping_add(n as u64);
    group.bench_with_input(BenchmarkId::new(name, n), &n, |bencher, &size| {
        bencher.iter_batched(
            || {
                let a = generate(size, nnz, seed);
                let b = make_rhs(&a, seed ^ RHS_SALT);
                (a, b)
            },
            |(a, b)| {
                assert!(solve(a, &b), "{name} did not converge for n = {size}");
            },
            BatchSize::LargeInput,
        );
    });
}

// Benchmarks ---------------------------------------------------------------

fn bench_methods(c: &mut Criterion) {
    // Allow filtering which method to run via the BENCH_METHOD env variable.
    let filter = env::var("BENCH_METHOD").ok();
    let filter = filter.as_deref();
    let mut group = c.benchmark_group("IterativeSolvers");
    group.plot_config(PlotConfiguration::default().summary_scale(criterion::AxisScale::Logarithmic));
    let sizes = [100usize, 1_000, 10_000];
    for &n in &sizes {
        bench_solver(&mut group, filter, "Jacobi", n, generate_diag_dominant, |a, b| {
            jacobi::solve(&a, b, 100_000, 1e-10).is_some()
        });
        bench_solver(&mut group, filter, "GaussSeidel", n, generate_diag_dominant, |a, b| {
            gauss_seidel::solve(&a, b, 100_000, 1e-10).is_some()
        });
        bench_solver(&mut group, filter, "Relaxation", n, generate_diag_dominant, |a, b| {
            relaxation::solve(&a, b, 100_000, 0.66, 1e-10).is_some()
        });
        bench_solver(&mut group, filter, "ConjugateGradient", n, generate_spd, |a, b| {
            conjugate_gradient::solve(&a, b, 100_000, 1e-10).is_some()
        });
        bench_solver(&mut group, filter, "BiConjugateGradient", n, generate_nonsymmetric, |a, b| {
            biconjugate_gradient::solve(&a, b, 100_000, 1e-10).is_some()
        });
        #[cfg(feature = "amg")]
        bench_solver(&mut group, filter, "AMG", n, generate_spd, |a, b| {
            nalgebra_sparse_linalg::iteratives::amg::solve(a, b, 100_000, 1e-10, 0.8).is_some()
        });
    }
    group.finish();
}

fn bench_truncated_svd(c: &mut Criterion) {
    let filter = env::var("BENCH_METHOD").ok();
    if !is_selected(filter.as_deref(), "TruncatedSVD") {
        return;
    }
    let (nrows, ncols, k) = (500, 200, 10);
    let matrix = random_sparse_matrix(nrows, ncols, 8, SEED);
    let mut group = c.benchmark_group("TruncatedSVD");
    group.bench_function(format!("{nrows}x{ncols}_k{k}"), |bencher| {
        bencher.iter(|| black_box(TruncatedSVD::<f64>::new(black_box(&matrix), k)));
    });
    group.finish();
}

fn config() -> Criterion {
    Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_millis(200))
        .nresamples(1000)
}

criterion_group! {
    name = benches;
    config = config();
    targets = bench_methods, bench_truncated_svd
}

criterion_main!(benches);
