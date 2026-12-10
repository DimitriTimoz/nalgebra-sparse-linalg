//! Strength-of-connection graphs for classical Ruge-Stüben AMG.

use super::{CsrMatrix, RealField};

/// Builds the strength-of-connection graph `S` of `a`.
///
/// `S[i]` lists, in increasing order, the points `j != i` that point `i`
/// strongly depends on.
///
/// For a row with at least one negative off-diagonal entry the classical
/// M-matrix criterion is used: `j` is strong when
/// `-a_ij >= theta * max_{k != i} (-a_ik)`. Positive off-diagonal entries are
/// never strong in that case. A row without negative off-diagonal entries falls
/// back to `|a_ij| >= theta * max_{k != i} |a_ik|`.
///
/// `NaN` entries never become the row maximum, so they cannot poison the
/// threshold (and they are never strong).
pub fn strength_graph<T>(a: &CsrMatrix<T>, theta: T) -> Vec<Vec<usize>>
where
    T: RealField + Copy,
{
    let n = a.nrows();
    let mut result = Vec::with_capacity(n);

    for (i, row) in a.row_iter().enumerate() {
        let cols = row.col_indices();
        let vals = row.values();

        let mut max_neg = T::zero();
        let mut max_abs = T::zero();
        for (&j, &v) in cols.iter().zip(vals) {
            if j == i {
                continue;
            }
            let neg = -v;
            if neg > max_neg {
                max_neg = neg;
            }
            let abs = v.abs();
            if abs > max_abs {
                max_abs = abs;
            }
        }

        let mut strong = Vec::new();
        if max_neg > T::zero() {
            let threshold = theta * max_neg;
            for (&j, &v) in cols.iter().zip(vals) {
                if j != i && v < T::zero() && -v >= threshold {
                    strong.push(j);
                }
            }
        } else if max_abs > T::zero() {
            let threshold = theta * max_abs;
            for (&j, &v) in cols.iter().zip(vals) {
                if j != i && v != T::zero() && v.abs() >= threshold {
                    strong.push(j);
                }
            }
        }
        result.push(strong);
    }

    result
}

/// Builds the strength graph `S` together with its transpose `S^T`.
///
/// `S^T[j]` lists, in increasing order, the points that `j` strongly
/// influences, i.e. all `i` with `j` in `S[i]`.
pub fn build_strength_graphs<T>(a: &CsrMatrix<T>, theta: T) -> (Vec<Vec<usize>>, Vec<Vec<usize>>)
where
    T: RealField + Copy,
{
    let s = strength_graph(a, theta);
    let mut s_t = vec![Vec::new(); a.ncols()];
    // Rows are visited in increasing order, so every `s_t[j]` is sorted and,
    // because each `s[i]` has unique entries, free of duplicates.
    for (i, strong) in s.iter().enumerate() {
        for &j in strong {
            s_t[j].push(i);
        }
    }
    (s, s_t)
}
