//! Iterative solvers and decompositions for sparse matrices from [`na_sparse`].
//!
//! - [`iteratives`] solves sparse linear systems and provides matrix-vector operations.
//! - [`preconditioners`] provides identity, Jacobi, and SSOR preconditioners.
//! - [`svd`] computes truncated singular value decompositions.
//!
//! Enable the optional `amg` feature to use the algebraic multigrid solver.
//!
//! # Solve a sparse linear system
//!
//! ```
//! use nalgebra_sparse_linalg::{CsrMatrix, DVector, iteratives::solve_conjugate_gradient};
//!
//! let a = CsrMatrix::<f64>::identity(3);
//! let b = DVector::from_element(3, 2.0);
//! let x = solve_conjugate_gradient(&a, &b, 10, 1e-12).unwrap();
//! assert_eq!(x, b);
//! ```
//!
//! # Multiply into a reusable buffer
//!
//! ```
//! use nalgebra_sparse_linalg::{CscMatrix, DVector, iteratives::SpMatVecMul};
//!
//! let a = CscMatrix::identity(3);
//! let v = DVector::from_vec(vec![1.0, 2.0, 3.0]);
//! let mut out = DVector::zeros(3);
//! a.mul_vec_into(&v, &mut out);
//! assert_eq!(out, v);
//! ```

pub mod iteratives;
pub mod preconditioners;
pub mod svd;

/// Re-export of nalgebra-sparse.
pub use nalgebra_sparse as na_sparse;
pub use na_sparse::na::{DMatrix, DVector};
pub use na_sparse::{CscMatrix, CsrMatrix};
pub use preconditioners::{
    IdentityPreconditioner, JacobiPreconditioner, LinAlgError, LinAlgResult, Preconditioner,
    SsorPreconditioner,
};
