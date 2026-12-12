//! Bounded best-k selection with a deterministic tie-break.

use std::cmp::Ordering;

use crate::store::ContentHash;

/// A score comparable in a total order (higher is better).
pub(super) trait Score: Copy {
    fn cmp_score(self, other: Self) -> Ordering;
}

impl Score for i32 {
    #[inline]
    fn cmp_score(self, other: Self) -> Ordering {
        self.cmp(&other)
    }
}

impl Score for f32 {
    #[inline]
    fn cmp_score(self, other: Self) -> Ordering {
        self.total_cmp(&other)
    }
}

/// Returns `true` when `a` is strictly worse than `b`: lower score is worse,
/// and on equal scores the higher content hash is worse (so the lower content
/// hash wins ties, independent of row numbering or load order).
#[inline]
fn is_worse<S: Score>(a: (S, u32), b: (S, u32), hashes: &[ContentHash]) -> bool {
    match a.0.cmp_score(b.0) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => hashes[a.1 as usize] > hashes[b.1 as usize],
    }
}

/// The `k` best-scoring rows seen so far.
///
/// Entries are compact `(score, row)` pairs (8 bytes each) stored in a binary
/// heap with the *worst* retained entry at index 0. `hashes[row]` is only read
/// on exact score ties, so the scan's hot path pays a single scalar comparison
/// for rejected rows and replaces the root in place without popping.
pub(super) struct TopK<S: Score> {
    k: usize,
    heap: Vec<(S, u32)>,
}

impl<S: Score> TopK<S> {
    pub(super) fn new(k: usize) -> Self {
        assert!(k > 0, "top-k needs k > 0");
        Self {
            k,
            heap: Vec::with_capacity(k),
        }
    }

    /// Considers `(score, row)`. `hashes[row]` keys the tie-break and is read
    /// only on exact score ties.
    #[inline]
    pub(super) fn push(&mut self, score: S, row: u32, hashes: &[ContentHash]) {
        let candidate = (score, row);
        if self.heap.len() < self.k {
            let idx = self.heap.len();
            self.heap.push(candidate);
            self.sift_up(idx, hashes);
            return;
        }
        let worst = self.heap[0];
        match score.cmp_score(worst.0) {
            Ordering::Less => return,
            Ordering::Equal if hashes[row as usize] >= hashes[worst.1 as usize] => return,
            _ => {}
        }
        // Replace the root directly instead of pop + push.
        self.heap[0] = candidate;
        self.sift_down(0, hashes);
    }

    fn sift_up(&mut self, mut idx: usize, hashes: &[ContentHash]) {
        let entry = self.heap[idx];
        while idx > 0 {
            let parent = (idx - 1) / 2;
            if is_worse(entry, self.heap[parent], hashes) {
                self.heap[idx] = self.heap[parent];
                idx = parent;
            } else {
                break;
            }
        }
        self.heap[idx] = entry;
    }

    fn sift_down(&mut self, mut idx: usize, hashes: &[ContentHash]) {
        let len = self.heap.len();
        let entry = self.heap[idx];
        loop {
            let left = idx * 2 + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let worst_child = if right < len && is_worse(self.heap[right], self.heap[left], hashes)
            {
                right
            } else {
                left
            };
            if is_worse(self.heap[worst_child], entry, hashes) {
                self.heap[idx] = self.heap[worst_child];
                idx = worst_child;
            } else {
                break;
            }
        }
        self.heap[idx] = entry;
    }

    pub(super) fn merge(mut self, other: Self, hashes: &[ContentHash]) -> Self {
        for (score, row) in other.heap {
            self.push(score, row, hashes);
        }
        self
    }

    /// `(row, score)`, best first.
    pub(super) fn into_best_first(mut self, hashes: &[ContentHash]) -> Vec<(u32, S)> {
        self.heap.sort_unstable_by(|a, b| {
            b.0.cmp_score(a.0)
                .then_with(|| hashes[a.1 as usize].cmp(&hashes[b.1 as usize]))
        });
        self.heap.into_iter().map(|(s, r)| (r, s)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::TopK;
    use crate::store::ContentHash;

    /// A distinct content hash per row: `hashes[row]`.
    fn hashes(n: u32) -> Vec<ContentHash> {
        (0..n)
            .map(|row| ContentHash::of_chunk("t", &row.to_string()))
            .collect()
    }

    #[test]
    fn keeps_the_best_k_best_first() {
        let hashes = hashes(5);
        let mut top = TopK::new(3);
        for (row, score) in [(0, 1.0_f32), (1, 5.0), (2, 3.0), (3, 4.0), (4, 2.0)] {
            top.push(score, row, &hashes);
        }
        assert_eq!(top.into_best_first(&hashes), [(1, 5.0), (3, 4.0), (2, 3.0)]);
    }

    #[test]
    fn equal_scores_prefer_the_lower_hash() {
        // The push order is not the hashes': the two kept are the two lowest
        // content hashes, whatever rows they sit on.
        let rows = [7, 3, 9, 1, 5];
        let hashes = hashes(10);
        let mut top = TopK::new(2);
        for row in rows {
            top.push(1_i32, row, &hashes);
        }
        let mut want: Vec<(u32, i32)> = rows.iter().map(|&row| (row, 1)).collect();
        want.sort_by_key(|&(row, _)| hashes[row as usize]);
        want.truncate(2);
        assert_eq!(top.into_best_first(&hashes), want);
    }

    #[test]
    fn merge_matches_one_pass_over_all_rows() {
        let scores = [2_i32, 9, 9, 1, 9, 4, 4, 0];
        let hashes = hashes(8);
        let mut whole = TopK::new(4);
        let mut left = TopK::new(4);
        let mut right = TopK::new(4);
        for (row, &score) in scores.iter().enumerate() {
            whole.push(score, row as u32, &hashes);
            if row < 3 { &mut left } else { &mut right }.push(score, row as u32, &hashes);
        }
        assert_eq!(
            left.merge(right, &hashes).into_best_first(&hashes),
            whole.into_best_first(&hashes)
        );
    }
}
