//! The query pipeline: candidates, on-the-spot embedding, fusion, ranking,
//! text and budget.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{self, Read};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::thread;

use tokio::sync::oneshot;

use crate::chunk::Language;
use crate::qos::{QosClass, set_current_thread};
use crate::reconcile::{PendingChunk, Presence};
use crate::store::{
    ChunkFilter, ChunkId, ChunkRow, ContentHash, FileState, Index, Side, VectorCache,
};
use crate::{QueryTask, UnitVector};

use super::EmbedService;
use super::fuse::{Fused, fuse};
use super::output::{
    self, Freshness, RankedChunk, ReadError, ReadFailure, Reconciliation, Results, Selector, Step,
    VectorReads,
};
use super::scope::Scope;
use super::terms::{QueryTerms, SymbolName};
use super::vectors::Vectors;
use super::{CANDIDATES, Error, Mode, ON_THE_SPOT, Request, TokenCounter};

/// Chunk texts read per request once the selection needs one: the next few
/// units of the list are read together so that a file shared by neighbours is
/// read once.
const TEXT_WINDOW: usize = 8;

/// Ranked chunk rows fetched and freshness-checked per batch as the selector
/// advances: covers the default 4000-token budget in a single round-trip while
/// avoiding fetching and stat'ing hundreds of unreached candidates.
const ROW_BATCH: usize = 32;

/// Per-search cache of a file's freshness and text so no file is stat'ed,
/// read, or BLAKE3-hashed twice across batches or text windows in one search.
enum CachedFile {
    /// `stat_matches` succeeded; bytes have not been read yet.
    StatCurrent,
    /// File was read from disk and verified current; holds its UTF-8 text.
    ReadCurrent(String),
    /// File is gone, not a regular file, or its bytes no longer match.
    Stale,
}

type FileCache = HashMap<String, CachedFile>;

/// Candidates not yet checked for freshness and handed to [`Selector`].
enum PendingSide {
    /// Ordinary query without symbol promotion: fused ids fetched lazily in
    /// batches from SQLite.
    Unfetched { fused: Vec<Fused>, next: usize },
    /// Query with symbol promotion: all rows fetched and reordered by
    /// `place_definitions`, drained lazily for freshness checks.
    Ordered(VecDeque<RankedChunk>),
}

impl PendingSide {
    fn is_exhausted(&self) -> bool {
        match self {
            Self::Unfetched { fused, next } => *next >= fused.len(),
            Self::Ordered(chunks) => chunks.is_empty(),
        }
    }
}

/// Member kinds that never define their symbol: an `impl` block names a type
/// without defining it.
const NON_DEFINITION_KINDS: &[&str] = &["impl_item"];

/// Answers queries against one worktree.
///
/// Embeds through the caller's [`EmbedService`] and owns the in-memory vector
/// indexes of the worktree's chunks, one per list (on a thread of its own).
/// They follow the worktree's `(hash, side)` pairs as the caller's
/// [`Reconciler`](crate::reconcile::Reconciler) reports them, never reading
/// the index for that, and every search brings them in step with the cache.
/// The thread does not block the executor, and a search dropped half way
/// leaves it usable.
pub struct Retriever<S: EmbedService> {
    index: Index,
    cache: VectorCache,
    service: S,
    worktree: PathBuf,
    threads: NonZeroUsize,
    vectors: Vectors,
}

impl<S: EmbedService> Retriever<S> {
    /// A retriever over `worktree`, whose chunks `index` stores, extending
    /// `cache` through `service`. `pairs` are the `(hash, side)` pairs the
    /// index holds, [`Books::pairs`](crate::reconcile::Books::pairs) of the
    /// reconciler whose every later pass's presence is passed to
    /// [`Self::follow`]. KNN scans run on `knn_threads` threads (the
    /// host's [`std::thread::available_parallelism`]).
    ///
    /// # Errors
    ///
    /// When a worker thread cannot be spawned.
    pub fn new(
        index: Index,
        cache: VectorCache,
        service: S,
        worktree: PathBuf,
        knn_threads: NonZeroUsize,
        pairs: Vec<(ContentHash, Side)>,
    ) -> io::Result<Self> {
        Ok(Self {
            index,
            cache,
            service,
            worktree,
            threads: knn_threads,
            vectors: Vectors::spawn(pairs)?,
        })
    }

    /// Follows a reconcile pass: the vector indexes drop the pairs that
    /// vanished and look up those that appeared at the next search. Every
    /// pass of the reconciler the retriever was seeded from must be
    /// followed, in order, before the next search.
    ///
    /// # Errors
    ///
    /// When the vector index thread is gone.
    pub async fn follow(&self, presence: Presence) -> Result<(), Error<S::Error>> {
        self.vectors.follow(presence).await
    }

    /// Answers `request`. `reconciliation` is what the caller's last
    /// reconcile pass did, and whether one is still running. A chunk is
    /// returned only while its file has the bytes the chunk was cut from:
    /// a ranked file whose stat moved since it was indexed is hashed, and
    /// one whose bytes changed or that is gone is left out, as is a chunk
    /// whose file changes before its text is read; the answer then reports
    /// indexing in progress. Results may be missing, never stale. Searches
    /// are one at a time (`&mut self`): each brings the vector indexes up
    /// to date first.
    ///
    /// # Errors
    ///
    /// When the query is empty, a filter is invalid, or the index, cache,
    /// embedder or filesystem fails.
    pub async fn search(
        &mut self,
        request: &Request,
        reconciliation: Reconciliation,
        counter: &impl TokenCounter,
    ) -> Result<Results, Error<S::Error>> {
        let query = request.query.trim();
        if query.is_empty() {
            return Err(Error::EmptyQuery);
        }
        let terms = QueryTerms::parse(query);
        let use_bm25 = request.mode != Mode::Semantic;
        let use_vector = request.mode != Mode::Lexical;

        let (files, kinds) = tokio::join!(
            async {
                if request.filters.paths.is_empty() {
                    Ok(Vec::new())
                } else {
                    self.index.file_states().await
                }
            },
            async {
                if request.filters.kinds.is_empty() {
                    Ok(Vec::new())
                } else {
                    self.index.kinds().await
                }
            },
        );
        let files = files?;
        let kinds = kinds?;
        let scope = Scope::resolve(&request.filters, &files, &kinds)?;
        // The barrier counted the rows of each side in the request's scope, and
        // a `--path` filter whose matched files all belong to the other side
        // leaves this side empty too.
        let code_present = reconciliation.chunks_total > reconciliation.doc_chunks
            && scope.code.as_ref().is_some_and(|f| {
                f.paths.as_ref().is_none_or(|paths| {
                    paths
                        .iter()
                        .any(|p| !Language::of_path(Path::new(p)).is_some_and(Language::is_doc))
                })
            });
        let docs_present = reconciliation.doc_chunks > 0
            && scope.docs.as_ref().is_some_and(|f| {
                f.paths.as_ref().is_none_or(|paths| {
                    paths
                        .iter()
                        .any(|p| Language::of_path(Path::new(p)).is_some_and(Language::is_doc))
                })
            });
        let filters = [
            scope.code.filter(|_| code_present),
            scope.docs.filter(|_| docs_present),
        ];

        let model = self.service.model_id().to_owned();
        let bm25_expr = terms.fts_match().filter(|_| use_bm25);
        let (bm25_lists, query_vectors, vector_reads) = if use_vector
            && !use_bm25
            && reconciliation.chunks_with_vector < reconciliation.chunks_total
        {
            // Semantic-only over a partially indexed worktree: sync first so we
            // skip embedding a query for any side that has zero loaded vectors.
            let (vector_reads, has_vectors) =
                self.vectors.sync::<S::Error>(&self.cache, &model).await?;
            let want = [0, 1].map(|s| filters[s].is_some() && has_vectors[s]);
            let query_vectors = self.query_vectors(query, want).await?;
            ([Vec::new(), Vec::new()], query_vectors, vector_reads)
        } else {
            // Lexical candidates, batched query vectors and the in-memory index
            // sync are independent; query vectors settle before any on-the-spot
            // `Documents` job is sent.
            let want = [
                use_vector && filters[0].is_some(),
                use_vector && filters[1].is_some(),
            ];
            let (bm25_code, bm25_docs, query_vectors, synced) = tokio::join!(
                bm25::<S::Error>(&self.index, bm25_expr.as_deref(), filters[0].as_ref()),
                bm25::<S::Error>(&self.index, bm25_expr.as_deref(), filters[1].as_ref()),
                self.query_vectors(query, want),
                async {
                    if use_vector {
                        self.vectors.sync::<S::Error>(&self.cache, &model).await
                    } else {
                        Ok((VectorReads::default(), [false, false]))
                    }
                },
            );
            let (vector_reads, _) = synced?;
            ([bm25_code?, bm25_docs?], query_vectors?, vector_reads)
        };

        // Lexical candidates without a vector are embedded now, so the vector
        // channel does not miss the chunks BM25 found.
        let mut file_cache = FileCache::new();
        let mut embedded = 0;
        if use_vector && use_bm25 && reconciliation.chunks_with_vector < reconciliation.chunks_total
        {
            embedded = self
                .embed_on_the_spot(&bm25_lists, &model, &mut file_cache)
                .await?;
        }

        let (vector_code, vector_docs) = tokio::join!(
            self.vector_candidates(Side::Code, query_vectors[0].as_ref(), filters[0].as_ref()),
            self.vector_candidates(Side::Docs, query_vectors[1].as_ref(), filters[1].as_ref()),
        );
        let fused = [
            fuse(&bm25_lists[0], &vector_code?),
            fuse(&bm25_lists[1], &vector_docs?),
        ];

        let mut pending = if terms.symbols().is_empty() {
            let [code, docs] = fused;
            [
                PendingSide::Unfetched {
                    fused: code,
                    next: 0,
                },
                PendingSide::Unfetched {
                    fused: docs,
                    next: 0,
                },
            ]
        } else {
            let [code, docs] = self.rank_with_symbols(fused, terms.symbols()).await?;
            [
                PendingSide::Ordered(VecDeque::from(code)),
                PendingSide::Ordered(VecDeque::from(docs)),
            ]
        };
        let mut ranked: [Vec<RankedChunk>; 2] = [Vec::new(), Vec::new()];
        let mut changed = false;

        let mut selector = Selector::new(request.budget, request.files_only);
        loop {
            let exhausted = [pending[0].is_exhausted(), pending[1].is_exhausted()];
            match selector.advance([&ranked[0], &ranked[1]], exhausted, counter)? {
                Step::Done => break,
                Step::NeedsRows { side } => {
                    let s = side as usize;
                    self.load_row_batch(
                        &mut pending[s],
                        &mut ranked[s],
                        &mut file_cache,
                        &mut changed,
                    )
                    .await?;
                }
                Step::Needs { side, from } => {
                    self.read_window(&mut ranked[side as usize], from, &mut file_cache)
                        .await?;
                }
            }
        }
        let freshness = Freshness::new(reconciliation, embedded, changed || selector.left_out());
        let [code_groups, doc_groups] = selector.finish();
        Ok(Results {
            code: output::code_hits(&ranked[0], code_groups),
            docs: output::doc_hits(&ranked[1], doc_groups),
            freshness,
            embedded_on_the_spot: embedded,
            vector_reads,
        })
    }

    async fn query_vectors(
        &self,
        query: &str,
        wanted: [bool; 2],
    ) -> Result<[Option<UnitVector>; 2], Error<S::Error>> {
        let mut requests = Vec::with_capacity(2);
        if wanted[0] {
            requests.push((QueryTask::CodeRetrieval, query.to_owned()));
        }
        if wanted[1] {
            requests.push((QueryTask::QuestionAnswering, query.to_owned()));
        }
        if requests.is_empty() {
            return Ok([None, None]);
        }
        let mut vectors = self
            .service
            .queries(requests)
            .await
            .map_err(Error::Embed)?
            .into_iter();
        let code = wanted[0].then(|| {
            vectors
                .next()
                .expect("EmbedService::queries returned one vector per request")
        });
        let docs = wanted[1].then(|| {
            vectors
                .next()
                .expect("EmbedService::queries returned one vector per request")
        });
        Ok([code, docs])
    }

    /// Embeds the lexical candidates that have no vector among the first
    /// [`ON_THE_SPOT`] of each list through the service, which commits
    /// them, and adds them to the in-memory indexes. Returns how many
    /// chunk rows gained a vector.
    ///
    /// The window is taken first and filtered second: it is the best
    /// candidates, however many of them already have a vector. A candidate
    /// whose file changed since the barrier is left out of the batch — it
    /// stays lexical-only and the output reports it only if it is reached.
    async fn embed_on_the_spot(
        &self,
        bm25_lists: &[Vec<ChunkId>; 2],
        model: &str,
        file_cache: &mut FileCache,
    ) -> Result<u64, Error<S::Error>> {
        let mut missing: Vec<ChunkRow> = Vec::new();
        let mut seen: HashSet<ContentHash> = HashSet::new();
        // The two lists' reads are independent, on the index and the vectors
        // actors alike: the rows are fetched together, then what is missing.
        let (code_rows, doc_rows) = tokio::join!(
            self.index
                .chunks(bm25_lists[0].iter().copied().take(ON_THE_SPOT).collect()),
            self.index
                .chunks(bm25_lists[1].iter().copied().take(ON_THE_SPOT).collect()),
        );
        let rows = [code_rows?, doc_rows?];
        let [code_hashes, doc_hashes] = rows
            .each_ref()
            .map(|rows| rows.iter().map(|row| row.content_hash).collect::<Vec<_>>());
        let (code_lacking, doc_lacking) = tokio::join!(
            self.vectors.lacking::<S::Error>(code_hashes),
            self.vectors.lacking::<S::Error>(doc_hashes),
        );
        let lacking = [
            code_lacking?.into_iter().collect::<HashSet<_>>(),
            doc_lacking?.into_iter().collect::<HashSet<_>>(),
        ];
        for (rows, lacking) in rows.into_iter().zip(lacking) {
            missing.extend(
                rows.into_iter()
                    .filter(|row| lacking.contains(&row.content_hash))
                    .filter(|row| seen.insert(row.content_hash)),
            );
        }
        if missing.is_empty() {
            return Ok(0);
        }
        let texts = read_texts::<S::Error>(&self.worktree, missing.clone(), file_cache).await?;
        let pending: Vec<PendingChunk> = missing
            .iter()
            .zip(texts)
            .filter_map(|(row, text)| match text {
                Ok(text) => Some(PendingChunk {
                    path: row.path.clone(),
                    title: row.title.clone(),
                    text,
                    lines: row.lines.clone(),
                    content_hash: row.content_hash,
                }),
                Err(error) => {
                    tracing::debug!(
                        path = %row.path,
                        ?error,
                        "on-the-spot embedding skipped an unreadable chunk"
                    );
                    None
                }
            })
            .collect();
        if pending.is_empty() {
            return Ok(0);
        }
        let hashes: Vec<ContentHash> = pending.iter().map(|p| p.content_hash).collect();
        self.service
            .documents(pending)
            .await
            .map_err(Error::Embed)?;
        let stored = self.cache.slots_for(model, &hashes).await?;
        // A refused input keeps no vector: the stored set can be smaller
        // than the requested one, and those chunks simply do not match.
        // Each vector is loaded on every side the worktree holds its hash on.
        self.vectors
            .adopt::<S::Error>(
                &self.cache,
                model,
                stored
                    .into_iter()
                    .map(|v| (v.content_hash, v.slot))
                    .collect(),
            )
            .await?;
        // The coverage figure counts chunk rows: every row holding one of the
        // embedded hashes, on either side, gained a vector.
        let unrestricted = |side| ChunkFilter {
            side,
            paths: None,
            extensions: Vec::new(),
            kinds: Vec::new(),
            symbol: None,
        };
        let (code, docs) = tokio::join!(
            self.index
                .chunks_with_hashes(hashes.clone(), unrestricted(Side::Code)),
            self.index
                .chunks_with_hashes(hashes.clone(), unrestricted(Side::Docs)),
        );
        let covered = code?.iter().map(Vec::len).sum::<usize>() as u64
            + docs?.iter().map(Vec::len).sum::<usize>() as u64;
        Ok(covered)
    }

    /// The chunks of `side` nearest to `query` among those that pass
    /// `filter`, best first; empty when the side is out of scope, the mode
    /// has no vector channel, or no vector exists yet.
    ///
    /// The filter is applied inside the scan, so a restrictive filter still
    /// yields the best vectors within it, not the filter's share of the best
    /// vectors overall.
    async fn vector_candidates(
        &self,
        side: Side,
        query: Option<&UnitVector>,
        filter: Option<&ChunkFilter>,
    ) -> Result<Vec<ChunkId>, Error<S::Error>> {
        let (Some(query), Some(filter)) = (query, filter) else {
            return Ok(Vec::new());
        };
        let restrict = if filter.is_unrestricted() {
            None
        } else {
            Some(self.index.hashes_matching(filter.clone()).await?)
        };
        let hashes = self
            .vectors
            .search::<S::Error>(side, query.clone(), self.threads.get(), restrict)
            .await?;
        // Hits are mapped to this worktree's chunks of the side that pass the
        // filter (a content hash can be shared with a chunk outside it).
        let per_hash = self
            .index
            .chunks_with_hashes(hashes, filter.clone())
            .await?;
        let mut seen = HashSet::new();
        Ok(per_hash
            .into_iter()
            .flatten()
            .filter(|id| seen.insert(*id))
            .collect())
    }

    /// Loads the rows of the fused chunks and places definitions of the
    /// symbols the query names (see [`place_definitions`]). Texts stay
    /// unread until the selection reaches them.
    async fn rank_with_symbols(
        &self,
        fused: [Vec<Fused>; 2],
        symbols: &[SymbolName],
    ) -> Result<[Vec<RankedChunk>; 2], Error<S::Error>> {
        let ids: Vec<ChunkId> = fused.iter().flatten().map(|f| f.id).collect();
        let mut rows: HashMap<ChunkId, ChunkRow> = self
            .index
            .chunks(ids)
            .await?
            .into_iter()
            .map(|row| (row.id, row))
            .collect();

        let mut lists: [Vec<RankedChunk>; 2] = [Vec::new(), Vec::new()];
        for (list, fused) in lists.iter_mut().zip(fused) {
            // A row missing here was removed after the candidates were read.
            *list = fused
                .into_iter()
                .filter_map(|f| {
                    Some(RankedChunk {
                        row: rows.remove(&f.id)?,
                        score: f.score,
                        channels: f.channels,
                        text: None,
                    })
                })
                .collect();
            let ids: Vec<ChunkId> = list.iter().map(|c| c.row.id).collect();
            for symbol in symbols {
                // `place_definitions` is a no-op unless the list holds at least
                // one definition of `symbol`, so skip the FTS query otherwise
                // (notably always on the docs side).
                if !list.iter().any(|c| is_definition(c, symbol)) {
                    continue;
                }
                let mentions: HashSet<ChunkId> = match symbol.mention_expr() {
                    Some(expr) => self
                        .index
                        .matching(expr, ids.clone())
                        .await?
                        .into_iter()
                        .collect(),
                    None => HashSet::new(),
                };
                place_definitions(list, symbol, &mentions);
            }
        }
        Ok(lists)
    }

    /// Loads the next batch of ranked chunks from `pending`, leaves out any
    /// whose file no longer holds the bytes the chunk was cut from (caching
    /// each file's freshness and bytes in `file_cache`), and appends the
    /// current ones to `ranked`.
    async fn load_row_batch(
        &self,
        pending: &mut PendingSide,
        ranked: &mut Vec<RankedChunk>,
        file_cache: &mut FileCache,
        changed: &mut bool,
    ) -> Result<(), Error<S::Error>> {
        let candidates: Vec<RankedChunk> = match pending {
            PendingSide::Unfetched { fused, next } => {
                let end = (*next + ROW_BATCH).min(fused.len());
                let slice = &fused[*next..end];
                *next = end;
                if slice.is_empty() {
                    return Ok(());
                }
                let ids: Vec<ChunkId> = slice.iter().map(|f| f.id).collect();
                let mut rows: HashMap<ChunkId, ChunkRow> = self
                    .index
                    .chunks(ids)
                    .await?
                    .into_iter()
                    .map(|row| (row.id, row))
                    .collect();
                slice
                    .iter()
                    .filter_map(|f| {
                        Some(RankedChunk {
                            row: rows.remove(&f.id)?,
                            score: f.score,
                            channels: f.channels.clone(),
                            text: None,
                        })
                    })
                    .collect()
            }
            PendingSide::Ordered(queue) => {
                let take = ROW_BATCH.min(queue.len());
                queue.drain(..take).collect()
            }
        };
        if candidates.is_empty() {
            return Ok(());
        }

        // Only stat/hash files not already checked earlier in this search.
        let mut to_check: HashMap<String, FileState> = HashMap::new();
        for chunk in &candidates {
            if !file_cache.contains_key(&chunk.row.path) && !to_check.contains_key(&chunk.row.path)
            {
                to_check.insert(chunk.row.path.clone(), chunk.row.file.clone());
            }
        }
        if !to_check.is_empty() {
            let root = self.worktree.clone();
            let checked = run_blocking::<_, S::Error>(move || {
                let mut results = Vec::with_capacity(to_check.len());
                for (path, file) in to_check {
                    let state = check_current(&root, &file)?;
                    results.push((path, state));
                }
                Ok::<_, ReadFailure>(results)
            })
            .await??;
            for (path, state) in checked {
                file_cache.insert(path, state);
            }
        }
        for chunk in candidates {
            match file_cache.get(&chunk.row.path) {
                Some(CachedFile::Stale) => *changed = true,
                Some(CachedFile::StatCurrent | CachedFile::ReadCurrent(_)) => ranked.push(chunk),
                None => unreachable!("every candidate's file was checked above"),
            }
        }
        Ok(())
    }

    /// Reads the texts of the unread units from `from` on in the next window
    /// of `list`, reusing files already read earlier in this search. A failure
    /// to read one unit is kept with it: it is an error only if the selection
    /// reaches that unit.
    async fn read_window(
        &self,
        list: &mut [RankedChunk],
        from: usize,
        file_cache: &mut FileCache,
    ) -> Result<(), Error<S::Error>> {
        let window = from..list.len().min(from + TEXT_WINDOW);
        let unread: Vec<usize> = window.filter(|&i| list[i].text.is_none()).collect();
        if unread.is_empty() {
            return Ok(());
        }
        // Fast path: every unread chunk's file is already in memory or known
        // stale, so rebuild directly without spawning a blocking thread.
        let all_ready = unread.iter().all(|&i| {
            matches!(
                file_cache.get(&list[i].row.path),
                Some(CachedFile::ReadCurrent(_) | CachedFile::Stale)
            )
        });
        if all_ready {
            for i in unread {
                let text = match file_cache.get(&list[i].row.path) {
                    Some(CachedFile::ReadCurrent(src)) => Ok(rebuild_row_text(src, &list[i].row)),
                    Some(CachedFile::Stale) => Err(ReadError::Stale),
                    _ => unreachable!("checked all_ready above"),
                };
                list[i].text = Some(text);
            }
            return Ok(());
        }
        let rows: Vec<ChunkRow> = unread.iter().map(|&i| list[i].row.clone()).collect();
        let texts = read_texts::<S::Error>(&self.worktree, rows, file_cache).await?;
        for (i, text) in unread.into_iter().zip(texts) {
            list[i].text = Some(text);
        }
        Ok(())
    }
}

/// Whether a chunk defines `symbol`: one of its members has a symbol path
/// ending in the name and is not an `impl` block.
fn is_definition(chunk: &RankedChunk, symbol: &SymbolName) -> bool {
    chunk.row.members.iter().any(|m| {
        !m.symbol.is_empty()
            && !NON_DEFINITION_KINDS.contains(&m.kind.as_str())
            && symbol.names(&m.symbol)
    })
}

/// Ranks the definitions of `symbol` above its uses, without reordering
/// anything else.
///
/// `list` is in fusion order and `mentions` holds the chunks whose text spells
/// the symbol. The best-ranked chunk that mentions the symbol without
/// defining it is the one a definition has to beat: each definition ranked
/// below it moves to just ahead of it, in its own relative order, and takes
/// that chunk's score so that scores keep descending down the list. A
/// definition already ranked above every such chunk stays, and no chunk that
/// does not mention the symbol is ever passed. A list in which nothing
/// mentions the symbol, or none of the mentions is outranked by a definition,
/// is unchanged.
fn place_definitions(
    list: &mut Vec<RankedChunk>,
    symbol: &SymbolName,
    mentions: &HashSet<ChunkId>,
) {
    let Some(first_use) = list
        .iter()
        .position(|c| mentions.contains(&c.row.id) && !is_definition(c, symbol))
    else {
        return;
    };
    let below: Vec<usize> = (first_use + 1..list.len())
        .filter(|&i| is_definition(&list[i], symbol))
        .collect();
    if below.is_empty() {
        return;
    }
    let score = list[first_use].score;
    // Taken from the back so earlier indices stay valid.
    let mut moved: Vec<RankedChunk> = below.iter().rev().map(|&i| list.remove(i)).collect();
    moved.reverse();
    for chunk in &mut moved {
        chunk.score = chunk.score.max(score);
    }
    list.splice(first_use..first_use, moved);
}

async fn bm25<E: std::error::Error + 'static>(
    index: &Index,
    expr: Option<&str>,
    filter: Option<&ChunkFilter>,
) -> Result<Vec<ChunkId>, Error<E>> {
    match (expr, filter) {
        (Some(expr), Some(filter)) => Ok(index
            .bm25(expr.to_owned(), filter.clone(), CANDIDATES)
            .await?),
        _ => Ok(Vec::new()),
    }
}

/// Rebuilds `row`'s text from `src`, which was verified to hold the bytes
/// `row` was cut from.
fn rebuild_row_text(src: &str, row: &ChunkRow) -> String {
    crate::chunk::rebuild_text(src, row.members.iter().map(|m| (m.bytes.clone(), m.emit)))
        .expect("a file with the bytes it was chunked from holds its chunks' ranges")
}

/// The text of each of `rows` in order, read from the working tree on a
/// worker thread, reusing and updating `file_cache`. A row whose file no
/// longer has the bytes the row was cut from is [`ReadError::Stale`]; a row
/// that cannot be read has its own error.
async fn read_texts<E: std::error::Error + 'static>(
    root: &Path,
    rows: Vec<ChunkRow>,
    file_cache: &mut FileCache,
) -> Result<Vec<Result<String, ReadError>>, Error<E>> {
    let root = root.to_path_buf();
    let mut cache = std::mem::take(file_cache);
    let (texts, cache) = run_blocking(move || {
        let texts = rows
            .iter()
            .map(|row| read_text(&root, row, &mut cache))
            .collect();
        (texts, cache)
    })
    .await?;
    *file_cache = cache;
    Ok(texts)
}

/// `row`'s text, rebuilt from its file cached once per path in `cache`.
/// Checks `stat_matches` on the open descriptor before running full-file
/// BLAKE3 hashing when the file's mtime, size and inode still match `row.file`.
fn read_text(root: &Path, row: &ChunkRow, cache: &mut FileCache) -> Result<String, ReadError> {
    if let Some(entry) = cache.get(&row.path) {
        match entry {
            CachedFile::ReadCurrent(src) => return Ok(rebuild_row_text(src, row)),
            CachedFile::Stale => return Err(ReadError::Stale),
            CachedFile::StatCurrent => {}
        }
    }
    let full = root.join(&row.path);
    let mut file = match File::open(&full) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            cache.insert(row.path.clone(), CachedFile::Stale);
            return Err(ReadError::Stale);
        }
        Err(e) => return Err(ReadError::Io(ReadFailure::new(&row.path, &e))),
    };
    let initial_len = file.metadata().map(|m| m.len() as usize).unwrap_or(0);
    let mut bytes = Vec::with_capacity(initial_len);
    if let Err(e) = file.read_to_end(&mut bytes) {
        return Err(ReadError::Io(ReadFailure::new(&row.path, &e)));
    }
    let meta = file
        .metadata()
        .map_err(|e| ReadError::Io(ReadFailure::new(&row.path, &e)))?;
    if !meta.is_file() {
        cache.insert(row.path.clone(), CachedFile::Stale);
        return Err(ReadError::Stale);
    }
    // Check `stat_matches` on the open fd after reading: if mtime, inode and
    // size still match the indexed `FileState`, skip full-file BLAKE3 hashing.
    if row.file.stat_matches(&meta) && bytes.len() as u64 == row.file.size {
        if let Ok(src) = String::from_utf8(bytes)
            && let Some(text) = crate::chunk::rebuild_text(
                &src,
                row.members.iter().map(|m| (m.bytes.clone(), m.emit)),
            )
        {
            cache.insert(row.path.clone(), CachedFile::ReadCurrent(src));
            return Ok(text);
        }
        cache.insert(row.path.clone(), CachedFile::Stale);
        return Err(ReadError::Stale);
    }
    if ContentHash::of_file(&bytes) != row.file.content_hash {
        cache.insert(row.path.clone(), CachedFile::Stale);
        return Err(ReadError::Stale);
    }
    // The bytes the row was cut from: they decoded and held its ranges.
    let src = String::from_utf8(bytes).expect("a file with the bytes it was chunked from is UTF-8");
    let text = rebuild_row_text(&src, row);
    cache.insert(row.path.clone(), CachedFile::ReadCurrent(src));
    Ok(text)
}

/// Checks whether `file` still has the bytes it was indexed with: its stat is
/// the one recorded (`StatCurrent`), or it is still a regular file whose bytes
/// hash as recorded (`ReadCurrent`, retaining the text so `read_text` never
/// re-reads or re-hashes it).
fn check_current(root: &Path, file: &FileState) -> Result<CachedFile, ReadFailure> {
    let path = root.join(&file.path);
    let meta = match fs::symlink_metadata(&path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(CachedFile::Stale),
        Err(e) => return Err(ReadFailure::new(&file.path, &e)),
    };
    if !meta.is_file() {
        return Ok(CachedFile::Stale);
    }
    if file.stat_matches(&meta) {
        return Ok(CachedFile::StatCurrent);
    }
    match fs::read(&path) {
        Ok(bytes) => {
            if ContentHash::of_file(&bytes) == file.content_hash {
                let src = String::from_utf8(bytes)
                    .expect("a file with the bytes it was chunked from is UTF-8");
                Ok(CachedFile::ReadCurrent(src))
            } else {
                Ok(CachedFile::Stale)
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(CachedFile::Stale),
        Err(e) => Err(ReadFailure::new(&file.path, &e)),
    }
}

/// Runs blocking `work` on its own thread and awaits the result.
async fn run_blocking<T: Send + 'static, E: std::error::Error + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, Error<E>> {
    let (tx, rx) = oneshot::channel();
    thread::Builder::new()
        .name("repo-search-query".into())
        .spawn(move || {
            set_current_thread(QosClass::UserInteractive);
            let _ = tx.send(work());
        })
        .map_err(Error::Spawn)?;
    rx.await.map_err(|_| Error::WorkerGone)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::fuse::Channel;
    use crate::store::{ContentHash, MemberRow, StoredMemberKind};

    fn chunk(id: i64, symbol: &str, kind: &str, score: f64) -> RankedChunk {
        RankedChunk {
            row: ChunkRow {
                id: ChunkId(id),
                path: format!("f{id}.rs"),
                title: format!("f{id}.rs › {symbol}"),
                kind: kind.to_owned(),
                lines: 1..=2,
                content_hash: ContentHash::of_chunk("t", &id.to_string()),
                members: vec![MemberRow {
                    bytes: 0..1,
                    kind: kind.to_owned(),
                    emit: StoredMemberKind::Text,
                    symbol: symbol.to_owned(),
                }],
                file: FileState {
                    path: format!("f{id}.rs"),
                    size: 0,
                    mtime_ns: 0,
                    inode: 0,
                    content_hash: ContentHash::of_file(&[]),
                },
            },
            score,
            channels: vec![Channel::Bm25],
            text: None,
        }
    }

    fn name(s: &str) -> SymbolName {
        QueryTerms::parse(s).symbols()[0].clone()
    }

    fn order(list: &[RankedChunk]) -> Vec<i64> {
        list.iter().map(|c| c.row.id.0).collect()
    }

    fn mentions(ids: &[i64]) -> HashSet<ChunkId> {
        ids.iter().copied().map(ChunkId).collect()
    }

    #[test]
    fn a_definition_moves_just_ahead_of_the_best_use() {
        // 1 is unrelated and better; 2 and 3 use the symbol; 4 defines it.
        let mut list = vec![
            chunk(1, "other", "function_item", 0.9),
            chunk(2, "caller", "function_item", 0.8),
            chunk(3, "caller2", "function_item", 0.7),
            chunk(4, "ComputedSignal", "struct_item", 0.1),
        ];
        place_definitions(&mut list, &name("ComputedSignal"), &mentions(&[2, 3, 4]));
        assert_eq!(order(&list), [1, 4, 2, 3]);
        // The definition took the score of the use it now precedes.
        assert_eq!(list[1].score, 0.8);
        assert!(list.windows(2).all(|w| w[0].score >= w[1].score));
    }

    #[test]
    fn a_definition_already_above_every_use_stays() {
        let mut list = vec![
            chunk(1, "ComputedSignal", "struct_item", 0.9),
            chunk(2, "caller", "function_item", 0.8),
        ];
        place_definitions(&mut list, &name("ComputedSignal"), &mentions(&[1, 2]));
        assert_eq!(order(&list), [1, 2]);
        assert_eq!(list[0].score, 0.9);
    }

    #[test]
    fn without_a_use_nothing_moves() {
        let mut list = vec![
            chunk(1, "other", "function_item", 0.9),
            chunk(2, "ComputedSignal", "struct_item", 0.5),
        ];
        place_definitions(&mut list, &name("ComputedSignal"), &mentions(&[2]));
        assert_eq!(order(&list), [1, 2]);
    }

    #[test]
    fn an_impl_block_is_a_use_not_a_definition() {
        let mut list = vec![
            chunk(1, "ComputedSignal", "impl_item", 0.9),
            chunk(2, "ComputedSignal", "struct_item", 0.5),
        ];
        place_definitions(&mut list, &name("ComputedSignal"), &mentions(&[1, 2]));
        assert_eq!(order(&list), [2, 1]);
    }

    #[test]
    fn several_definitions_keep_their_relative_order() {
        let mut list = vec![
            chunk(1, "use_site", "function_item", 0.9),
            chunk(2, "x", "function_item", 0.8),
            chunk(3, "env_insert", "function_item", 0.7),
            chunk(4, "y", "function_item", 0.6),
            chunk(5, "mod_a::env_insert", "function_item", 0.5),
        ];
        place_definitions(&mut list, &name("env_insert"), &mentions(&[1, 3, 5]));
        assert_eq!(order(&list), [3, 5, 1, 2, 4]);
        assert!(list.windows(2).all(|w| w[0].score >= w[1].score));
    }
}
