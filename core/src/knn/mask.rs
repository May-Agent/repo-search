//! A per-query bitset over the rows of one [`KnnIndex`](super::KnnIndex).

use std::ops::Range;

/// The rows of an index a scan may return. Built for one query from the
/// index's current row numbering (see [`KnnIndex::mask`](super::KnnIndex::mask));
/// a removal reorders rows, so a mask is never kept across updates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowMask {
    rows: usize,
    words: Vec<u64>,
}

impl RowMask {
    /// A mask over `rows` rows that admits none of them.
    #[must_use]
    pub fn none(rows: usize) -> Self {
        Self {
            rows,
            words: vec![0; rows.div_ceil(64)],
        }
    }

    /// The number of rows the mask spans.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Admits `row`.
    ///
    /// # Panics
    ///
    /// When `row` is outside the mask.
    pub fn insert(&mut self, row: usize) {
        assert!(row < self.rows, "row {row} is outside {} rows", self.rows);
        self.words[row / 64] |= 1 << (row % 64);
    }

    /// Whether `row` is admitted.
    #[must_use]
    pub fn contains(&self, row: usize) -> bool {
        self.words[row / 64] >> (row % 64) & 1 == 1
    }

    /// How many rows are admitted.
    #[must_use]
    pub fn count(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Iterates admitted row indices within `range` in ascending order,
    /// skipping zero 64-bit words in a single branch.
    pub(super) fn iter_range(&self, range: Range<usize>) -> RowMaskRange<'_> {
        let start = range.start.min(self.rows);
        let end = range.end.min(self.rows);
        if start >= end {
            return RowMaskRange {
                words: &self.words,
                word_idx: 1,
                last_word: 0,
                end_mask: 0,
                current: 0,
            };
        }
        let first_word = start / 64;
        let last_word = (end - 1) / 64;
        let start_mask = !0u64 << (start % 64);
        let end_bits = end % 64;
        let end_mask = if end_bits == 0 {
            !0u64
        } else {
            (1u64 << end_bits) - 1
        };
        let mut current = self.words[first_word] & start_mask;
        if first_word == last_word {
            current &= end_mask;
        }
        RowMaskRange {
            words: &self.words,
            word_idx: first_word,
            last_word,
            end_mask,
            current,
        }
    }
}

/// Iterator over set bits in a [`RowMask`] slice.
pub(super) struct RowMaskRange<'a> {
    words: &'a [u64],
    word_idx: usize,
    last_word: usize,
    end_mask: u64,
    current: u64,
}

impl Iterator for RowMaskRange<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        while self.current == 0 {
            if self.word_idx >= self.last_word {
                return None;
            }
            self.word_idx += 1;
            let mut w = self.words[self.word_idx];
            if self.word_idx == self.last_word {
                w &= self.end_mask;
            }
            self.current = w;
        }
        let bit = self.current.trailing_zeros() as usize;
        self.current &= self.current - 1;
        Some(self.word_idx * 64 + bit)
    }
}

#[cfg(test)]
mod tests {
    use super::RowMask;

    #[test]
    fn iter_range_matches_contains_across_word_boundaries() {
        let mut mask = RowMask::none(200);
        for row in [0, 1, 63, 64, 65, 127, 128, 199] {
            mask.insert(row);
        }
        for range in [
            0..200,
            0..0,
            200..200,
            1..64,
            63..65,
            64..128,
            65..199,
            10..20,
            128..200,
        ] {
            let got: Vec<usize> = mask.iter_range(range.clone()).collect();
            let want: Vec<usize> = range.clone().filter(|&r| mask.contains(r)).collect();
            assert_eq!(got, want, "range {range:?}");
        }
    }
}
