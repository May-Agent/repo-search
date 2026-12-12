//! The in-memory index: int8 codes of the vectors present in one worktree.

use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, RwLock};
use std::thread;

use numkong::{Dot, f16};

use crate::UnitVector;
use crate::qos::{QosClass, set_current_thread};
use crate::store::ContentHash;

use super::calibration::Calibration;
use super::fp16::Fp16File;
use super::mask::RowMask;
use super::topk::TopK;
use super::{Error, FIRST_PASS, RESULTS};

/// Minimum admitted rows before spawning parallel scan threads beats scanning
/// directly on the calling thread (each thread spawn + QoS syscall costs ~20µs,
/// while scanning 4096 int8 rows takes roughly the same order of magnitude).
const PARALLEL_THRESHOLD: usize = 4096;

/// Int8 codes of distinct content hashes, searchable by cosine similarity.
///
/// Rows are numbered densely; [`remove`](Self::remove) swaps the last row into
/// the hole, so row order is not stable across updates. Equal scores resolve to
/// the lower content hash: a result is a function of the index's contents, not
/// of the order its rows were loaded in.
pub struct KnnIndex {
    calibration: Calibration,
    /// `rows * dim` codes.
    codes: Vec<i8>,
    hashes: Vec<ContentHash>,
    slots: Vec<u64>,
    rows: HashMap<ContentHash, u32>,
    file: Arc<RwLock<Fp16File>>,
}

impl KnnIndex {
    /// Builds an index over `rows` — `(content hash, fp16 slot)` pairs — whose
    /// vectors are read from the fp16 file at `file`.
    ///
    /// # Errors
    ///
    /// When the file cannot be mapped or a slot lies beyond its end.
    ///
    /// # Panics
    ///
    /// When `rows` repeats a content hash.
    pub fn build(
        calibration: Calibration,
        file: &Path,
        rows: impl IntoIterator<Item = (ContentHash, u64)>,
    ) -> Result<Self, Error> {
        let file = Arc::new(RwLock::new(Fp16File::open(file, calibration.dim())?));
        let mut index = Self::empty_with_file(calibration, file);
        index.insert_many(rows)?;
        Ok(index)
    }

    /// Builds two empty indexes (e.g. code and docs) sharing one read-only
    /// [`Fp16File`] mapping so the model's `.f16` file is opened and mapped
    /// once.
    pub(crate) fn build_pair(calibration: Calibration, file: &Path) -> Result<[Self; 2], Error> {
        let shared = Arc::new(RwLock::new(Fp16File::open(file, calibration.dim())?));
        Ok([
            Self::empty_with_file(calibration.clone(), Arc::clone(&shared)),
            Self::empty_with_file(calibration, shared),
        ])
    }

    fn empty_with_file(calibration: Calibration, file: Arc<RwLock<Fp16File>>) -> Self {
        Self {
            calibration,
            codes: Vec::new(),
            hashes: Vec::new(),
            slots: Vec::new(),
            rows: HashMap::new(),
            file,
        }
    }

    /// The number of indexed rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.hashes.len()
    }

    /// Whether the index holds no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.hashes.is_empty()
    }

    /// Whether `hash` is indexed.
    #[must_use]
    pub fn contains(&self, hash: &ContentHash) -> bool {
        self.rows.contains_key(hash)
    }

    /// Adds the vector at `slot`, encoded from the fp16 file, which is
    /// remapped when it grew past the current map.
    ///
    /// # Errors
    ///
    /// When the file cannot be remapped or `slot` lies beyond its end.
    ///
    /// # Panics
    ///
    /// When `hash` is already indexed: rows are distinct content hashes.
    pub fn insert(&mut self, hash: ContentHash, slot: u64) -> Result<(), Error> {
        assert!(!self.rows.contains_key(&hash), "{hash} is already indexed");
        self.ensure_covered(slot)?;
        let dim = self.calibration.dim();
        let mut wide = vec![0.0f32; dim];
        let file = self.file.read().expect("fp16 lock poisoned");
        self.codes.reserve(dim);
        self.calibration
            .encode_push(file.row(slot), &mut wide, &mut self.codes);
        let row = u32::try_from(self.hashes.len()).expect("fewer than 2^32 rows");
        self.hashes.push(hash);
        self.slots.push(slot);
        self.rows.insert(hash, row);
        Ok(())
    }

    /// Adds every `(hash, slot)` pair in `rows`, reserving storage once,
    /// remapping the fp16 file at most once for the batch, and reusing a
    /// single fp32 conversion buffer.
    pub(crate) fn insert_many(
        &mut self,
        rows: impl IntoIterator<Item = (ContentHash, u64)>,
    ) -> Result<(), Error> {
        let iter = rows.into_iter();
        let (low, _) = iter.size_hint();
        let batch: Vec<(ContentHash, u64)> = if low > 0 {
            let mut v = Vec::with_capacity(low);
            v.extend(iter);
            v
        } else {
            iter.collect()
        };
        if batch.is_empty() {
            return Ok(());
        }
        if let Some(max_slot) = batch.iter().map(|&(_, slot)| slot).max() {
            self.ensure_covered(max_slot)?;
        }
        let dim = self.calibration.dim();
        self.codes.reserve(batch.len() * dim);
        self.hashes.reserve(batch.len());
        self.slots.reserve(batch.len());
        self.rows.reserve(batch.len());

        let mut wide = vec![0.0f32; dim];
        let file = self.file.read().expect("fp16 lock poisoned");
        for (hash, slot) in batch {
            assert!(!self.rows.contains_key(&hash), "{hash} is already indexed");
            self.calibration
                .encode_push(file.row(slot), &mut wide, &mut self.codes);
            let row = u32::try_from(self.hashes.len()).expect("fewer than 2^32 rows");
            self.hashes.push(hash);
            self.slots.push(slot);
            self.rows.insert(hash, row);
        }
        Ok(())
    }

    fn ensure_covered(&self, slot: u64) -> Result<(), Error> {
        if self.file.read().expect("fp16 lock poisoned").has_row(slot) {
            return Ok(());
        }
        self.file.write().expect("fp16 lock poisoned").cover(slot)
    }

    /// Removes `hash`, returning whether it was indexed. The last row moves
    /// into its place.
    pub fn remove(&mut self, hash: &ContentHash) -> bool {
        let Some(row) = self.rows.remove(hash) else {
            return false;
        };
        let row = row as usize;
        let dim = self.calibration.dim();
        let last = self.hashes.len() - 1;
        if row != last {
            self.codes
                .copy_within(last * dim..(last + 1) * dim, row * dim);
        }
        self.codes.truncate(last * dim);
        self.hashes.swap_remove(row);
        self.slots.swap_remove(row);
        if row != last {
            self.rows.insert(self.hashes[row], row as u32);
        }
        true
    }

    /// The mask admitting the rows of `hashes`; a hash the index does not
    /// hold is ignored. Rows are renumbered by [`remove`](Self::remove), so
    /// build the mask after the last update and use it for one search.
    #[must_use]
    pub fn mask<'a>(&self, hashes: impl IntoIterator<Item = &'a ContentHash>) -> RowMask {
        let mut mask = RowMask::none(self.len());
        for hash in hashes {
            if let Some(&row) = self.rows.get(hash) {
                mask.insert(row as usize);
            }
        }
        mask
    }

    /// The [`RESULTS`] vectors most similar to `query`, best first, with their
    /// fp16 dot product against it. With a `mask`, only the rows it admits are
    /// scanned and returned; without one the whole index is.
    ///
    /// The query is quantized and every admitted code scanned on `threads`
    /// threads (the calling thread when 1 or below the parallel cutoff), each
    /// keeping its [`FIRST_PASS`] best; the merged candidates are re-ranked
    /// with the fp16 rows. Equal scores resolve to the lower content hash, so
    /// the result depends neither on `threads` nor on the order rows were
    /// loaded in.
    ///
    /// # Panics
    ///
    /// When `threads` is 0, the query's dimension differs from the index's, or
    /// `mask` was built for a different number of rows.
    #[must_use]
    pub fn search(
        &self,
        query: &UnitVector,
        threads: usize,
        mask: Option<&RowMask>,
    ) -> Vec<(ContentHash, f32)> {
        assert!(threads > 0, "search needs at least one thread");
        if let Some(mask) = mask {
            assert_eq!(mask.rows(), self.len(), "the mask spans another row count");
        }
        let dim = self.calibration.dim();
        assert_eq!(query.as_slice().len(), dim, "query dimension");
        let admitted = match mask {
            Some(m) => m.count(),
            None => self.hashes.len(),
        };
        if admitted == 0 {
            return Vec::new();
        }

        let mut weights = vec![0i8; dim];
        self.calibration.query_weights(query, &mut weights);

        let first_pass = self.first_pass(&weights, threads, mask, admitted);

        let mut query16 = vec![f16(0); dim];
        numkong::cast(query.as_slice(), &mut query16).expect("same dimension");
        let mut best = TopK::new(RESULTS);
        {
            let file = self.file.read().expect("fp16 lock poisoned");
            for (row, _) in first_pass.into_best_first(&self.hashes) {
                let fp16 = file.row(self.slots[row as usize]);
                best.push(
                    f16::dot(fp16, &query16).expect("same dimension"),
                    row,
                    &self.hashes,
                );
            }
        }
        best.into_best_first(&self.hashes)
            .into_iter()
            .map(|(row, score)| (self.hashes[row as usize], score))
            .collect()
    }

    fn first_pass(
        &self,
        weights: &[i8],
        threads: usize,
        mask: Option<&RowMask>,
        admitted: usize,
    ) -> TopK<i32> {
        let rows = self.hashes.len();
        if threads == 1 || admitted < PARALLEL_THRESHOLD {
            return self.scan(weights, 0..rows, mask);
        }
        let workers = threads.min((admitted / (PARALLEL_THRESHOLD / 2)).max(1));
        if workers == 1 {
            return self.scan(weights, 0..rows, mask);
        }
        let per_thread = rows.div_ceil(workers);
        thread::scope(|scope| {
            (0..workers)
                .map(|t| {
                    let range = (t * per_thread).min(rows)..((t + 1) * per_thread).min(rows);
                    scope.spawn(move || {
                        set_current_thread(QosClass::UserInteractive);
                        self.scan(weights, range, mask)
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|h| h.join().expect("scan thread panicked"))
                .reduce(|a, b| a.merge(b, &self.hashes))
                .expect("workers > 0")
        })
    }

    fn scan(&self, weights: &[i8], rows: Range<usize>, mask: Option<&RowMask>) -> TopK<i32> {
        let dim = self.calibration.dim();
        let mut top = TopK::new(FIRST_PASS);
        if let Some(m) = mask {
            for row in m.iter_range(rows) {
                let codes = &self.codes[row * dim..(row + 1) * dim];
                let score = i8::dot(codes, weights).expect("same dimension");
                top.push(score, row as u32, &self.hashes);
            }
        } else {
            let start = rows.start;
            let slice = &self.codes[start * dim..rows.end * dim];
            for (offset, codes) in slice.chunks_exact(dim).enumerate() {
                let score = i8::dot(codes, weights).expect("same dimension");
                top.push(score, (start + offset) as u32, &self.hashes);
            }
        }
        top
    }
}
