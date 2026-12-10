//! Ruge-Stüben coarse/fine splitting.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

#[cfg(test)]
use super::{CsrMatrix, RealField, graph::build_strength_graphs};

/// Classification of a point in the coarse/fine splitting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    /// Not classified yet. Never present in a finished splitting.
    Unmarked,
    /// Coarse point, kept on the next level.
    C,
    /// Fine point, interpolated from its strong coarse neighbors.
    F,
}

/// Computes the coarse/fine splitting of `a`.
///
/// Convenience wrapper that builds the strength graphs and calls
/// [`coarsen_with_graphs`]. Prefer the latter when the graphs are needed
/// elsewhere, e.g. for interpolation.
#[cfg(test)]
pub(crate) fn coarsen<T>(a: &CsrMatrix<T>, theta: T) -> (Vec<Mark>, Vec<usize>)
where
    T: RealField + Copy,
{
    let (s, s_t) = build_strength_graphs(a, theta);
    coarsen_with_graphs(&s, &s_t)
}

/// Computes the coarse/fine splitting from precomputed strength graphs.
///
/// `s[i]` holds the points `i` strongly depends on and `s_t[j]` the points
/// strongly influenced by `j`.
///
/// Returns the marks and, for every coarse point, its index on the coarse
/// level (`usize::MAX` for fine points).
///
/// * Pass 1 repeatedly selects the unmarked point with the largest measure
///   `lambda_i = |S_i^T ∩ U| + 2 |S_i^T ∩ F|` as coarse point and turns the
///   unmarked points it strongly influences into fine points. Points without
///   any strong connection are made coarse so that they stay represented on
///   the coarse level.
/// * Pass 2 promotes one of each pair of strongly coupled fine points that
///   lacks a shared strong coarse neighbor.
pub fn coarsen_with_graphs(s: &[Vec<usize>], s_t: &[Vec<usize>]) -> (Vec<Mark>, Vec<usize>) {
    let n = s.len();
    let mut marks = vec![Mark::Unmarked; n];
    let mut coarse_of = vec![usize::MAX; n];
    let mut next_coarse = 0usize;

    // Pass 1: measures are kept in a max-heap with lazy deletion. Every change
    // of a measure pushes a fresh entry; entries that no longer match the
    // current measure are skipped. Ties go to the smallest index.
    let mut lambda: Vec<usize> = s_t.iter().map(Vec::len).collect();
    let mut heap: BinaryHeap<(usize, Reverse<usize>)> = lambda
        .iter()
        .enumerate()
        .map(|(i, &l)| (l, Reverse(i)))
        .collect();

    while let Some((priority, Reverse(i))) = heap.pop() {
        if marks[i] != Mark::Unmarked || priority != lambda[i] {
            continue;
        }

        marks[i] = Mark::C;
        coarse_of[i] = next_coarse;
        next_coarse += 1;

        // Points strongly influenced by the new coarse point become fine.
        for &j in &s_t[i] {
            if marks[j] != Mark::Unmarked {
                continue;
            }
            marks[j] = Mark::F;
            // `j` moved from U to F inside `S_k^T` for every `k` in `S_j`:
            // lambda_k gains `2 - 1`.
            for &k in &s[j] {
                if marks[k] == Mark::Unmarked {
                    lambda[k] += 1;
                    heap.push((lambda[k], Reverse(k)));
                }
            }
        }

        // `i` left U inside `S_m^T` for every `m` in `S_i`: lambda_m loses 1.
        for &m in &s[i] {
            if marks[m] == Mark::Unmarked {
                lambda[m] -= 1;
                heap.push((lambda[m], Reverse(m)));
            }
        }
    }

    // Pass 2: every strong F-F coupling must share a strong coarse neighbor so
    // that both points can be interpolated consistently.
    let mut stamp = vec![usize::MAX; n];
    for i in 0..n {
        if marks[i] != Mark::F {
            continue;
        }
        for &c in &s[i] {
            if marks[c] == Mark::C {
                stamp[c] = i;
            }
        }
        for &j in &s[i] {
            if marks[j] != Mark::F {
                continue;
            }
            let shares_coarse_neighbor = s[j].iter().any(|&c| marks[c] == Mark::C && stamp[c] == i);
            if !shares_coarse_neighbor {
                marks[j] = Mark::C;
                coarse_of[j] = next_coarse;
                next_coarse += 1;
                // `j` is now a strong coarse neighbor of `i`.
                stamp[j] = i;
            }
        }
    }

    (marks, coarse_of)
}
