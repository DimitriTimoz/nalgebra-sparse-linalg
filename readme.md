# nalgebra-sparse-linalg

[![Crates.io](https://img.shields.io/crates/v/nalgebra-sparse-linalg.svg)](https://crates.io/crates/nalgebra-sparse-linalg)
[![Documentation](https://docs.rs/nalgebra-sparse-linalg/badge.svg)](https://docs.rs/nalgebra-sparse-linalg)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE-MIT)

**High-performance sparse linear algebra algorithms for Rust** - Iterative solvers, matrix decompositions, and numerical methods for large-scale sparse matrices using [nalgebra_sparse](https://crates.io/crates/nalgebra-sparse).

## Overview

`nalgebra-sparse-linalg` provides efficient numerical algorithms for sparse linear algebra computations in Rust. Built on top of `nalgebra_sparse`, this library offers:

- **Fast iterative solvers** for large sparse linear systems
- **Matrix decompositions** including truncated SVD for dimensionality reduction
- **Compact sparse storage** - iterative solvers operate directly on `CsrMatrix` or `CscMatrix` without densifying the system (AMG uses a small dense LU factorization only on its coarsest level). `TruncatedSVD` falls back to dense SVD for small matrices (`min(m, n) <= 50` and `m * n <= 25_000`) or when the oversampled basis spans the smaller dimension.
- **Generic implementations** over real scalar types (`f32`, `f64`)
- **Well tested** with unit tests, integration tests and doctests run in CI

Perfect for scientific computing, machine learning, data analysis, and numerical simulation applications.

## Features

### Iterative Linear System Solvers
- **Jacobi** - Simple iterative solver, parallelized with Rayon for large matrices
- **Gauss-Seidel** - Usually converges faster than Jacobi on diagonally dominant systems
- **Successive Over-Relaxation (SOR)** - Relaxation parameter `omega` to tune convergence
- **Conjugate Gradient (CG / PCG)** - For symmetric positive-definite matrices (CSR and CSC), including `PreconditionedConjugateGradient` with `JacobiPreconditioner` and `SsorPreconditioner`
- **BiConjugate Gradient Stabilized (BiCGSTAB / PBiCGSTAB)** - For general non-symmetric systems (CSR and CSC), including `PreconditionedBiCGSTAB`
- **Algebraic Multigrid (AMG)** - Optional, behind the `amg` feature (see below)

### Matrix Decompositions
- **Truncated SVD** - Randomized algorithm for efficient singular value decomposition
- **Dimensionality reduction** for large-scale data analysis
- **Low-rank approximations** for matrix compression

### ⚡ Performance Features
- **CSR and CSC matrix support** - Conjugate Gradient and BiConjugate Gradient accept both formats; Jacobi, Gauss-Seidel, SOR and AMG take CSR matrices
- **Parallel computation** - Jacobi uses [Rayon](https://crates.io/crates/rayon) for large matrices; smaller systems run sequentially
- **Generic real scalar types** - `f32` and `f64` (complex numbers are not supported)

## Quick Start

Add this to your `Cargo.toml`:

```toml
[dependencies]
nalgebra-sparse-linalg = "0.2"
nalgebra-sparse = "0.10"
```

`nalgebra_sparse` is also re-exported as `nalgebra_sparse_linalg::na_sparse`, so
you can skip the direct `nalgebra-sparse` dependency and write
`use nalgebra_sparse_linalg::na_sparse::{CsrMatrix, na::DVector};` instead. If you do
depend on `nalgebra-sparse` directly, keep it on the same `0.10` version so that
matrix types are shared.

### Optional features

| Feature | Description |
|---------|-------------|
| `amg`   | Enables the Algebraic Multigrid solver in `nalgebra_sparse_linalg::iteratives::amg` |

```toml
[dependencies]
nalgebra-sparse-linalg = { version = "0.2", features = ["amg"] }
```

### Solving Linear Systems

```rust
use nalgebra_sparse::{na::DVector, CsrMatrix};
use nalgebra_sparse_linalg::iteratives::conjugate_gradient::solve;

// Create a sparse matrix and right-hand side
let a = CsrMatrix::identity(1000);
let b = DVector::from_vec(vec![1.0; 1000]);

// Solve Ax = b
let solution = solve(&a, &b, 1000, 1e-10).unwrap();
```

### Truncated SVD for Dimensionality Reduction

```rust
use nalgebra_sparse::CsrMatrix;
use nalgebra_sparse_linalg::svd::TruncatedSVD;

// Create or load your data matrix (a `CsrMatrix<f64>`)
let matrix: CsrMatrix<f64> = /* your sparse matrix */;

// Compute the top 50 singular components
let svd = TruncatedSVD::new(&matrix, 50);

// Access results
println!("Singular values: {:?}", svd.singular_values);
println!("Left singular vectors shape: {:?}", svd.u.shape());
println!("Right singular vectors (V^T) shape: {:?}", svd.v_t.shape());
```

## Examples

### Linear System Solvers

#### Jacobi Method
```rust
use nalgebra_sparse::{na::DVector, CsrMatrix};
use nalgebra_sparse_linalg::iteratives::jacobi::solve;

let a = CsrMatrix::identity(3);
let b = DVector::from_vec(vec![1.0, 2.0, 3.0]);
let result = solve(&a, &b, 100, 1e-10);
assert!(result.is_some());
```

#### Gauss-Seidel Method
```rust
use nalgebra_sparse::{na::DVector, CsrMatrix};
use nalgebra_sparse_linalg::iteratives::gauss_seidel::solve;

let a = CsrMatrix::identity(3);
let b = DVector::from_vec(vec![1.0, 2.0, 3.0]);
let result = solve(&a, &b, 100, 1e-10);
assert!(result.is_some());
```

#### Successive Over-Relaxation (SOR)
```rust
use nalgebra_sparse::{na::DVector, CsrMatrix};
use nalgebra_sparse_linalg::iteratives::relaxation::solve;

let a = CsrMatrix::identity(3);
let b = DVector::from_vec(vec![1.0, 2.0, 3.0]);
let omega = 0.8; // Relaxation parameter
let result = solve(&a, &b, 100, omega, 1e-10);
assert!(result.is_some());
```

#### Conjugate Gradient
```rust
use nalgebra_sparse::{na::DVector, CsrMatrix};
use nalgebra_sparse_linalg::iteratives::conjugate_gradient::solve;

// Works with both CSR and CSC matrices
let a = CsrMatrix::identity(3);
let b = DVector::from_vec(vec![2.0, 4.0, 6.0]);
let result = solve(&a, &b, 100, 1e-10);
assert!(result.is_some());
```

#### BiConjugate Gradient
```rust
use nalgebra_sparse::{na::DVector, CsrMatrix};
use nalgebra_sparse_linalg::iteratives::biconjugate_gradient::solve;

// Suitable for non-symmetric matrices
let a = CsrMatrix::identity(3);
let b = DVector::from_vec(vec![2.0, 4.0, 6.0]);
let result = solve(&a, &b, 100, 1e-10);
assert!(result.is_some());
```

### Matrix Decompositions

#### Truncated SVD for Large Matrices
```rust
use nalgebra_sparse::{CsrMatrix, na::DMatrix};
use nalgebra_sparse_linalg::svd::TruncatedSVD;

// Create a large data matrix (e.g., document-term matrix)
let dense_matrix = DMatrix::from_row_slice(1000, 500, &[/* your data */]);
let sparse_matrix = CsrMatrix::from(&dense_matrix);

// Compute the top 100 components for dimensionality reduction
let svd = TruncatedSVD::new(&sparse_matrix, 100);

// The result contains:
// - svd.u: Left singular vectors (1000 x 100)
// - svd.singular_values: Singular values in descending order (100)
// - svd.v_t: Right singular vectors stored as rows (100 x 500)
// - svd.reconstruct(): Dense low-rank approximation U * Sigma * V^T
```

#### Principal Component Analysis (PCA) Example
```rust
use nalgebra_sparse::{CsrMatrix, na::DMatrix};
use nalgebra_sparse_linalg::svd::TruncatedSVD;

// Data matrix with one row per sample and one column per feature,
// with the column means already subtracted
let centered_data: DMatrix<f64> = /* your centered data matrix */;
let sparse_data = CsrMatrix::from(&centered_data);

// Compute the leading components
let n_components = 10;
let svd = TruncatedSVD::new(&sparse_data, n_components);

// svd.u holds the *left* singular vectors (one row per sample): each column is
// a unit-norm direction in sample space. Multiplying column `i` by
// `svd.singular_values[i]` gives the scores (projections) of the samples on the
// i-th principal axis.
// svd.singular_values[i]^2 / (n_samples - 1) gives the explained variance for
// component `i` for the exact SVD.
// For larger matrices, the randomized SVD uses a low-rank approximation.
// `svd.u` approximates the leading left singular vectors, and
// `svd.singular_values` gives estimates of the leading singular values.
// The component scores and explained variance computed from them are estimates.
// svd.v_t holds the right singular vectors (feature loadings) as rows.
```

## Use Cases

### 🔬 Scientific Computing
- Finite element analysis
- Computational fluid dynamics
- Structural analysis
- Physics simulations

### 🤖 Machine Learning & Data Science
- Large-scale linear regression
- Principal component analysis (PCA)
- Recommendation systems
- Natural language processing (LSA/LSI)
- Image processing and computer vision

### 📈 Numerical Analysis
- Solving partial differential equations
- Optimization problems
- Signal processing
- Graph algorithms

## Performance

This library is optimized for:
- **Large sparse matrices** - work is proportional to the number of stored entries
- **Moderate memory overhead** - a few work vectors of the system size per solver
- **Parallel computation** - Jacobi uses Rayon on large matrices

Convergence depends on the matrix (see the guide below). Criterion benchmarks live in
[`benches/benchmark_iteratives.rs`](benches/benchmark_iteratives.rs); run them with
`cargo bench`, or select one method with e.g. `BENCH_METHOD=jacobi cargo bench`
(`truncatedsvd` selects the SVD benchmark).

## Algorithm Selection Guide

| Problem Type | Recommended Solver | Notes |
|--------------|-------------------|-------|
| Symmetric positive-definite | Conjugate Gradient | Fastest convergence |
| General square matrices | BiConjugate Gradient | Good for non-symmetric |
| Diagonally dominant | Jacobi or Gauss-Seidel | Simple and robust |
| Large-scale PCA/SVD | Truncated SVD | Memory efficient |
| Slowly converging Gauss-Seidel | SOR (`relaxation`) | Tune `omega` (typically in `(0, 2)`) |

## Documentation

See [API Documentation](https://docs.rs/nalgebra-sparse-linalg) - Complete API reference

## Contributing

Contributions are welcome! Please open an issue or a pull request on
[GitHub](https://github.com/DimitriTimoz/nalgebra-sparse-linalg). Before submitting, run
`cargo fmt`, `cargo clippy --all-targets --all-features` and
`cargo test --all-features`.

## Roadmap

- [x] Preconditioned iterative methods (Jacobi and SSOR preconditioners for CG and BiCGSTAB)
- [ ] Additional matrix decompositions (QR, LU)
- [ ] GPU acceleration support
- [ ] Distributed computing capabilities

## License

Licensed under the [MIT License](LICENSE-MIT).

## Related Crates

- [`nalgebra`](https://crates.io/crates/nalgebra) - Dense linear algebra
- [`nalgebra-sparse`](https://crates.io/crates/nalgebra-sparse) - Sparse matrix formats
