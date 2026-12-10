//! Classical Ruge-Stüben (direct/standard) interpolation.

use nalgebra_sparse::CooMatrix;

use super::{CsrMatrix, RealField, coarsen::Mark};

/// Builds the prolongation operator `P` (`n x n_coarse`).
///
/// * Coarse points are injected (`P_{i, c(i)} = 1`).
/// * A fine point `i` is interpolated from its strong coarse neighbors `C_i`:
///   weak connections are lumped onto the diagonal,
///   `d_i = a_ii + sum_{weak n} a_in`, and every strong fine neighbor `m` is
///   distributed onto the coarse points it shares with `i`:
///   `w_k = a_ik + sum_{m} a_im * a_mk / sum_{l in C_i} a_ml`.
///   The weights are `P_{i, c(k)} = -w_k / d_i`. A strong fine neighbor without
///   coupling to `C_i` is lumped onto the diagonal instead.
/// * A fine point without usable coarse support (no strong coarse neighbor or a
///   vanishing modified diagonal) gets an empty row.
///
/// Lumping weak connections preserves the Dirichlet boundary weights.
/// For the 1D Poisson matrix an interior fine point has two weights of `0.5`
/// and a boundary fine point has one weight of `0.5`.
///
/// `s` is the strength graph produced by
/// [`build_strength_graphs`](super::graph::build_strength_graphs); each `s[i]`
/// must be sorted.
pub fn build_p<N>(
    a: &CsrMatrix<N>,
    marks: &[Mark],
    coarse_of: &[usize],
    s: &[Vec<usize>],
) -> CsrMatrix<N>
where
    N: RealField + Copy,
{
    let n = a.nrows();
    let n_coarse = marks.iter().filter(|&&m| m == Mark::C).count();

    let mut coo = CooMatrix::new(n, n_coarse);
    coo.reserve(n_coarse + 2 * (n - n_coarse));

    let eps = N::default_epsilon();

    // `position[j]` is the slot of `j` in `c_list` while row `i` is processed.
    let mut position = vec![usize::MAX; n];
    let mut c_list: Vec<(usize, N)> = Vec::with_capacity(8);
    let mut f_list: Vec<(usize, N)> = Vec::with_capacity(8);
    let mut coarse_entries = Vec::with_capacity(8);

    for (i, &mark) in marks.iter().enumerate() {
        if mark == Mark::C {
            coo.push(i, coarse_of[i], N::one());
            continue;
        }
        if mark != Mark::F {
            continue;
        }

        c_list.clear();
        f_list.clear();

        // Single scan of row i: diagonal, weak sum, strong C and strong F.
        let mut strong = s[i].iter().peekable();
        let row = a.row(i);
        let mut a_ii = N::zero();
        let mut weak_sum = N::zero();
        let mut scale = N::zero();
        for (&j, &v) in row.col_indices().iter().zip(row.values()) {
            let abs = v.abs();
            if abs > scale {
                scale = abs;
            }
            if j == i {
                a_ii = v;
                continue;
            }
            let is_strong = strong.next_if(|&&col| col == j).is_some();
            if is_strong && marks[j] == Mark::C {
                position[j] = c_list.len();
                c_list.push((j, v));
            } else if is_strong && marks[j] == Mark::F {
                f_list.push((j, v));
            } else {
                weak_sum += v;
            }
        }

        if c_list.is_empty() {
            // Decoupled point: nothing to interpolate from, leave the row empty.
            continue;
        }

        let mut diag_mod = a_ii + weak_sum;

        for &(m, a_im) in &f_list {
            coarse_entries.clear();
            let row_m = a.row(m);
            let mut sum_mk = N::zero();
            let mut scale_m = N::zero();
            for (&k, &v) in row_m.col_indices().iter().zip(row_m.values()) {
                let slot = position[k];
                if slot != usize::MAX {
                    sum_mk += v;
                    let abs = v.abs();
                    if abs > scale_m {
                        scale_m = abs;
                    }
                    coarse_entries.push((slot, v));
                }
            }

            if sum_mk.abs() > eps * scale_m {
                for &(slot, v) in &coarse_entries {
                    c_list[slot].1 += a_im * (v / sum_mk);
                }
            } else {
                diag_mod += a_im;
            }
        }

        for &(j, _) in &c_list {
            position[j] = usize::MAX;
        }

        if diag_mod.abs() > eps * scale {
            for &(j, w) in &c_list {
                let value = -w / diag_mod;
                if value != N::zero() && value.is_finite() {
                    coo.push(i, coarse_of[j], value);
                }
            }
        }
    }

    CsrMatrix::from(&coo)
}
