//! AMG hierarchy construction and the multigrid V-cycle.

use log::warn;
use nalgebra_sparse::{
    convert::serial::convert_csr_dense,
    na::{Dyn, linalg::LU},
};

use super::{
    CsrMatrix, DVector, RealField, SpMatVecMul,
    coarsen::{Mark, coarsen_with_graphs},
    graph::build_strength_graphs,
    interpolate::build_p,
    rap,
    restrict::build_r,
};

/// Number of symmetric sweeps used when the coarsest level has no usable LU.
const COARSEST_SWEEPS: usize = 10;

/// One level of the AMG hierarchy.
pub struct Level<N: RealField> {
    /// System matrix of this level.
    pub a: CsrMatrix<N>,
    /// Prolongation to this level from the next coarser one
    /// (`a.nrows() x n_coarse`). Empty on the coarsest level.
    pub p: CsrMatrix<N>,
    /// Restriction from this level to the next coarser one
    /// (`n_coarse x a.nrows()`). Empty on the coarsest level.
    pub r: CsrMatrix<N>,
    /// Reciprocal of the diagonal of `a`. Unusable entries are stored as zero.
    pub inv_diag: Vec<N>,
    /// Dense LU factorization of `a`, only present on the coarsest level.
    pub coarsest_lu: Option<LU<N, Dyn, Dyn>>,
}

/// The multigrid hierarchy, finest level first.
pub struct Hierarchy<N: RealField> {
    pub levels: Vec<Level<N>>,
}

/// Number of pre- and post-smoothing sweeps of a V-cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Smoothing {
    pub nu_pre: usize,
    pub nu_post: usize,
}

/// Scratch vectors for transferring data between levels.
pub struct Workspace<N> {
    buffers: Vec<LevelBuffers<N>>,
}

struct LevelBuffers<N> {
    residual: DVector<N>,
    correction: DVector<N>,
    coarse_rhs: DVector<N>,
    coarse_x: DVector<N>,
}

/// Returns the reciprocal diagonal of `a`, with `0` for missing, zero or
/// non-finite diagonal entries.
fn inverse_diagonal<N>(a: &CsrMatrix<N>) -> Vec<N>
where
    N: RealField + Copy,
{
    a.row_iter()
        .enumerate()
        .map(|(i, row)| {
            let Ok(pos) = row.col_indices().binary_search(&i) else {
                return N::zero();
            };
            let diag = row.values()[pos];
            if diag == N::zero() || !diag.is_finite() {
                return N::zero();
            }
            let inv = N::one() / diag;
            if inv.is_finite() { inv } else { N::zero() }
        })
        .collect()
}

/// Builds the AMG hierarchy of `a_fin`.
///
/// Coarsening stops when the current matrix has at most `n_min` rows or
/// the coarse/fine split stalls. The last matrix is factorized with dense LU.
pub fn setup<N>(a_fin: CsrMatrix<N>, theta: N, n_min: usize) -> Hierarchy<N>
where
    N: RealField + Copy,
{
    let mut levels = Vec::new();
    let mut a = a_fin;

    while a.nrows() > n_min {
        let n = a.nrows();

        // Strength graphs are computed once and shared by coarsening and
        // interpolation.
        let (s, s_t) = build_strength_graphs(&a, theta);
        let (marks, coarse_of) = coarsen_with_graphs(&s, &s_t);
        let n_coarse = marks.iter().filter(|&&m| m == Mark::C).count();

        if n_coarse == 0 || n_coarse >= n || (n > 2 && n_coarse >= n * 9 / 10) {
            warn!("AMG coarsening stalled at {n} rows ({n_coarse} coarse points), stopping.");
            break;
        }

        let p = build_p(&a, &marks, &coarse_of, &s);
        let r = build_r(&a, &p);
        let a_coarse = rap(&r, &a, &p);
        let inv_diag = inverse_diagonal(&a);

        levels.push(Level {
            a,
            p,
            r,
            inv_diag,
            coarsest_lu: None,
        });
        a = a_coarse;
    }

    let inv_diag = inverse_diagonal(&a);
    let coarsest_lu = (a.nrows() > 0).then(|| convert_csr_dense(&a).lu());
    levels.push(Level {
        a,
        p: CsrMatrix::zeros(0, 0),
        r: CsrMatrix::zeros(0, 0),
        inv_diag,
        coarsest_lu,
    });

    Hierarchy { levels }
}

/// Updates `x[i]` with a Gauss-Seidel step when its diagonal is usable.
#[inline]
fn gauss_seidel_row<N>(a: &CsrMatrix<N>, inv_diag: &[N], b: &[N], x: &mut [N], i: usize)
where
    N: RealField + Copy,
{
    let inv = inv_diag[i];
    if inv == N::zero() {
        return;
    }
    let row = a.row(i);
    let mut sum = b[i];
    for (&j, &v) in row.col_indices().iter().zip(row.values()) {
        if j != i {
            sum -= v * x[j];
        }
    }
    x[i] = sum * inv;
}

/// Performs exactly `sweeps` in-place forward Gauss-Seidel sweeps on `A x = b`.
pub fn smooth_forward<N>(
    a: &CsrMatrix<N>,
    inv_diag: &[N],
    b: &DVector<N>,
    x: &mut DVector<N>,
    sweeps: usize,
) where
    N: RealField + Copy,
{
    debug_assert_eq!(a.nrows(), x.len());
    debug_assert_eq!(a.nrows(), b.len());
    let b = b.as_slice();
    let x = x.as_mut_slice();
    for _ in 0..sweeps {
        for i in 0..x.len() {
            gauss_seidel_row(a, inv_diag, b, x, i);
        }
    }
}

/// Performs exactly `sweeps` in-place backward Gauss-Seidel sweeps on `A x = b`.
///
/// Paired with an equal number of [`smooth_forward`] sweeps, this yields
/// symmetric smoothing for symmetric matrices.
pub fn smooth_backward<N>(
    a: &CsrMatrix<N>,
    inv_diag: &[N],
    b: &DVector<N>,
    x: &mut DVector<N>,
    sweeps: usize,
) where
    N: RealField + Copy,
{
    debug_assert_eq!(a.nrows(), x.len());
    debug_assert_eq!(a.nrows(), b.len());
    let b = b.as_slice();
    let x = x.as_mut_slice();
    for _ in 0..sweeps {
        for i in (0..x.len()).rev() {
            gauss_seidel_row(a, inv_diag, b, x, i);
        }
    }
}

impl<N: RealField + Copy> Hierarchy<N> {
    /// Allocates the scratch vectors needed by [`Hierarchy::vcycle`].
    pub fn workspace(&self) -> Workspace<N> {
        let buffers = self
            .levels
            .windows(2)
            .map(|pair| {
                let n_fine = pair[0].a.nrows();
                let n_coarse = pair[1].a.nrows();
                LevelBuffers {
                    residual: DVector::zeros(n_fine),
                    correction: DVector::zeros(n_fine),
                    coarse_rhs: DVector::zeros(n_coarse),
                    coarse_x: DVector::zeros(n_coarse),
                }
            })
            .collect();
        Workspace { buffers }
    }

    /// Performs one V-cycle on `A x = b`, starting at the finest level.
    ///
    /// `workspace` must come from [`Hierarchy::workspace`] of this hierarchy.
    pub fn vcycle(
        &self,
        b: &DVector<N>,
        x: &mut DVector<N>,
        workspace: &mut Workspace<N>,
        smoothing: Smoothing,
    ) {
        self.cycle(0, b, x, &mut workspace.buffers, smoothing);
    }

    /// `buffers` holds the scratch vectors of level `l` and all coarser levels
    /// except the coarsest one, which is solved directly.
    fn cycle(
        &self,
        l: usize,
        b: &DVector<N>,
        x: &mut DVector<N>,
        buffers: &mut [LevelBuffers<N>],
        smoothing: Smoothing,
    ) {
        let lev = &self.levels[l];

        let Some((cur, rest)) = buffers.split_first_mut() else {
            Self::solve_coarsest(lev, b, x);
            return;
        };

        // Pre-smoothing.
        smooth_forward(&lev.a, &lev.inv_diag, b, x, smoothing.nu_pre);

        // Residual r = b - A x, restricted to the coarse level.
        lev.a.mul_vec_into(x, &mut cur.residual);
        for (r, &bi) in cur.residual.iter_mut().zip(b.iter()) {
            *r = bi - *r;
        }
        lev.r.mul_vec_into(&cur.residual, &mut cur.coarse_rhs);

        // Coarse-grid correction.
        cur.coarse_x.fill(N::zero());
        self.cycle(l + 1, &cur.coarse_rhs, &mut cur.coarse_x, rest, smoothing);
        lev.p.mul_vec_into(&cur.coarse_x, &mut cur.correction);
        x.axpy(N::one(), &cur.correction, N::one());

        // Post-smoothing.
        smooth_backward(&lev.a, &lev.inv_diag, b, x, smoothing.nu_post);
    }

    /// Solves the coarsest-level system, directly when an LU is available and
    /// with symmetric Gauss-Seidel sweeps otherwise.
    fn solve_coarsest(lev: &Level<N>, b: &DVector<N>, x: &mut DVector<N>) {
        let direct = lev
            .coarsest_lu
            .as_ref()
            .and_then(|lu| lu.solve(b))
            .filter(|solution| solution.iter().all(|v| v.is_finite()));
        if let Some(solution) = direct {
            x.copy_from(&solution);
            return;
        }
        for _ in 0..COARSEST_SWEEPS {
            smooth_forward(&lev.a, &lev.inv_diag, b, x, 1);
            smooth_backward(&lev.a, &lev.inv_diag, b, x, 1);
        }
    }
}
