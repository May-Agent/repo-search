//! The blocking half of reconcile: walking the worktree, hashing, reading and
//! chunking files. Runs on a dedicated thread, never on the caller's executor.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use ignore::{ParallelVisitor, ParallelVisitorBuilder, WalkBuilder, WalkState};

use super::{Error, PendingChunk, SkipReason, Skipped};
use crate::TokenCounter;
#[cfg(feature = "lang-c")]
use crate::chunk::C;
#[cfg(any(
    feature = "lang-c",
    feature = "lang-cpp",
    feature = "lang-go",
    feature = "lang-javascript",
    feature = "lang-python",
    feature = "lang-rust",
    feature = "lang-swift",
    feature = "lang-typescript"
))]
use crate::chunk::Chunker;
#[cfg(feature = "lang-cpp")]
use crate::chunk::Cpp;
#[cfg(feature = "lang-go")]
use crate::chunk::Go;
#[cfg(feature = "lang-javascript")]
use crate::chunk::JavaScript;
#[cfg(feature = "lang-python")]
use crate::chunk::Python;
#[cfg(feature = "lang-rust")]
use crate::chunk::Rust;
#[cfg(feature = "lang-swift")]
use crate::chunk::Swift;
use crate::chunk::{self, ConfigChunker, DocChunker, FileChunker, Language};
#[cfg(feature = "lang-typescript")]
use crate::chunk::{Tsx, TypeScript};
use crate::store::{
    ChunkRecord, ContentHash, FileChange, FileState, MemberRecord, StoredChunk, Unchunkable,
    UnchunkableReason, fts_body, mtime_ns,
};

/// Directories that are never part of the indexed tree, even when ignore rules
/// are switched off.
const RESERVED_DIRS: [&str; 1] = [".git"];

/// The chunkers that carry state across files: tree-sitter parsers are
/// initialized lazily on first use per worker and reused across files; the
/// documentation and configuration chunkers are stateless.
#[derive(Default)]
struct Chunkers {
    #[cfg(feature = "lang-c")]
    c: Option<Chunker<C>>,
    #[cfg(feature = "lang-cpp")]
    cpp: Option<Chunker<Cpp>>,
    #[cfg(feature = "lang-go")]
    go: Option<Chunker<Go>>,
    #[cfg(feature = "lang-javascript")]
    javascript: Option<Chunker<JavaScript>>,
    #[cfg(feature = "lang-python")]
    python: Option<Chunker<Python>>,
    #[cfg(feature = "lang-rust")]
    rust: Option<Chunker<Rust>>,
    #[cfg(feature = "lang-swift")]
    swift: Option<Chunker<Swift>>,
    #[cfg(feature = "lang-typescript")]
    typescript: Option<Chunker<TypeScript>>,
    #[cfg(feature = "lang-typescript")]
    tsx: Option<Chunker<Tsx>>,
}

impl Chunkers {
    /// The records of `src` plus each chunk's text, in chunk order.
    fn chunk(
        &mut self,
        language: Language,
        path: &str,
        src: &str,
        tokens: &dyn TokenCounter,
    ) -> Result<Vec<(ChunkRecord, String)>, chunk::Error> {
        match language {
            #[cfg(feature = "lang-c")]
            Language::C => chunk_with(
                self.c.get_or_insert_with(|| Chunker::new(C)),
                path,
                src,
                tokens,
            ),
            #[cfg(feature = "lang-cpp")]
            Language::Cpp => chunk_with(
                self.cpp.get_or_insert_with(|| Chunker::new(Cpp)),
                path,
                src,
                tokens,
            ),
            #[cfg(feature = "lang-go")]
            Language::Go => chunk_with(
                self.go.get_or_insert_with(|| Chunker::new(Go)),
                path,
                src,
                tokens,
            ),
            #[cfg(feature = "lang-javascript")]
            Language::JavaScript => chunk_with(
                self.javascript
                    .get_or_insert_with(|| Chunker::new(JavaScript)),
                path,
                src,
                tokens,
            ),
            #[cfg(feature = "lang-python")]
            Language::Python => chunk_with(
                self.python.get_or_insert_with(|| Chunker::new(Python)),
                path,
                src,
                tokens,
            ),
            #[cfg(feature = "lang-rust")]
            Language::Rust => chunk_with(
                self.rust.get_or_insert_with(|| Chunker::new(Rust)),
                path,
                src,
                tokens,
            ),
            #[cfg(feature = "lang-swift")]
            Language::Swift => chunk_with(
                self.swift.get_or_insert_with(|| Chunker::new(Swift)),
                path,
                src,
                tokens,
            ),
            #[cfg(feature = "lang-typescript")]
            Language::TypeScript => chunk_with(
                self.typescript
                    .get_or_insert_with(|| Chunker::new(TypeScript)),
                path,
                src,
                tokens,
            ),
            #[cfg(feature = "lang-typescript")]
            Language::Tsx => chunk_with(
                self.tsx.get_or_insert_with(|| Chunker::new(Tsx)),
                path,
                src,
                tokens,
            ),
            Language::Doc(format) => chunk_with(&mut DocChunker::new(format), path, src, tokens),
            Language::Config(format) => {
                chunk_with(&mut ConfigChunker::new(format), path, src, tokens)
            }
        }
    }
}

/// The records of `src` as `chunker` cuts it, plus each chunk's text, in
/// chunk order.
pub(crate) fn chunk_with<C: FileChunker>(
    chunker: &mut C,
    path: &str,
    src: &str,
    tokens: &dyn TokenCounter,
) -> Result<Vec<(ChunkRecord, String)>, chunk::Error> {
    let chunks = chunker.chunk_file(path, src, tokens)?;
    Ok(chunks
        .iter()
        .map(|chunk| {
            let mut text = String::new();
            chunk.write_text(src, &mut text);
            let record = ChunkRecord {
                lines: chunk.lines.clone(),
                title: chunk.title.clone(),
                kind: chunker.chunk_kind_name(chunk.kind).into_owned(),
                members: chunk
                    .members
                    .iter()
                    .map(|m| MemberRecord {
                        bytes: m.bytes.start as u64..m.bytes.end as u64,
                        kind: chunker.member_kind_name(m.kind).into_owned(),
                        cut: match m.kind {
                            crate::chunk::MemberKind::Signature { cut } => cut as u64,
                            _ => 0,
                        },
                        symbol: m.symbol.clone(),
                    })
                    .collect(),
                content_hash: ContentHash::of_chunk(&chunk.title, &text),
                fts_body: fts_body(&text),
            };
            (record, text)
        })
        .collect())
}

/// Everything the walk decided, before anything is written.
pub(super) struct Plan {
    /// Changes for the one transaction; empty when nothing changed.
    pub changes: Vec<FileChange>,
    /// Text of every chunk of every re-chunked file, by content hash.
    pub texts: HashMap<ContentHash, PendingChunk>,
    /// Paths of the files written as `FileChange::Restamp` this pass: same
    /// bytes, moved stat or ignored flag. Their stored chunks stay.
    pub restamped: Vec<String>,
    pub files_scanned: u64,
    pub files_added: u64,
    pub files_modified: u64,
    pub files_removed: u64,
    pub files_restamped: u64,
    pub files_chunked: u64,
    pub skipped: Vec<Skipped>,
}

impl Plan {
    /// Records `record` as the file's new state. `was_chunked` is whether the
    /// index held chunks for it, which the change drops.
    fn unchunkable(&mut self, was_chunked: bool, record: Unchunkable) {
        if was_chunked {
            self.files_removed += 1;
        }
        self.skipped.push(Skipped {
            path: record.state.path.clone(),
            reason: record.reason.clone().into(),
        });
        self.changes.push(FileChange::Unchunkable(record));
    }
}

/// Stat fingerprint of a supported regular file, minus its content hash.
struct Fingerprint {
    size: u64,
    mtime_ns: i64,
    inode: u64,
}

impl Fingerprint {
    fn from_meta(rel: &str, meta: &fs::Metadata) -> Result<Self, Error> {
        let mtime_ns = mtime_ns(meta).ok_or_else(|| Error::Mtime {
            path: rel.to_owned(),
            secs: meta.mtime(),
        })?;
        Ok(Self {
            size: meta.len(),
            mtime_ns,
            inode: meta.ino(),
        })
    }

    fn matches(&self, state: &FileState) -> bool {
        self.size == state.size && self.mtime_ns == state.mtime_ns && self.inode == state.inode
    }
}

/// One file's chunking outcome: its records and texts, or the failure.
type Chunked = Result<Vec<(ChunkRecord, String)>, chunk::Error>;

/// What a streaming scan worker decided for one file, ready to be folded into
/// [`Plan`] in sorted path order.
enum Outcome {
    /// Vanished or non-regular at stat time: not scanned, not live.
    NotAFile,
    /// Unchanged fingerprint: scanned, stays stored as it is.
    Live,
    /// Deleted between stat and read: scanned, not live (so removed).
    VanishedAfterStat,
    /// Same bytes, moved fingerprint: stored chunks stay.
    Restamp(FileState),
    /// Recorded as unchunkable with this fingerprint: stays as it is.
    KeepUnchunkable(UnchunkableReason),
    /// Recorded as unchunkable, same bytes, moved fingerprint.
    RestampUnchunkable(FileState, UnchunkableReason),
    /// Newly found not to be UTF-8.
    NotUtf8(FileState),
    /// Re-chunked (or failed to parse); file source was already dropped.
    Chunked(FileState, Chunked),
}

/// Shared read-only inputs for every scan worker thread.
#[derive(Clone, Copy)]
struct ScanCtx<'a> {
    root: &'a Path,
    stored: &'a HashMap<String, FileState>,
    recorded: &'a HashMap<String, Unchunkable>,
    tokens: &'a dyn TokenCounter,
}

impl ScanCtx<'_> {
    /// Diffs one regular supported file's stat fingerprint against the index,
    /// and when needed reads, hashes, validates UTF-8 and chunks it on the
    /// calling worker thread so its source buffer is dropped immediately.
    fn process_file(
        self,
        full_path: &Path,
        rel: &str,
        language: Language,
        fp: Fingerprint,
        chunkers: &mut Chunkers,
    ) -> Result<Outcome, Error> {
        let previous = self.stored.get(rel);
        let failed = self.recorded.get(rel);
        if previous.is_some_and(|state| fp.matches(state)) {
            return Ok(Outcome::Live);
        }
        if let Some(record) = failed.filter(|record| fp.matches(&record.state)) {
            return Ok(Outcome::KeepUnchunkable(record.reason.clone()));
        }
        let bytes = match fs::read(full_path) {
            Ok(bytes) => bytes,
            // Deleted between the stat and the read: a deletion like any
            // other, so it is left out of `live` and removed below.
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                return Ok(Outcome::VanishedAfterStat);
            }
            Err(source) => {
                return Err(Error::Io {
                    path: rel.to_owned(),
                    source,
                });
            }
        };
        let content_hash = ContentHash::of_file(&bytes);
        let state = FileState {
            path: rel.to_owned(),
            size: fp.size,
            mtime_ns: fp.mtime_ns,
            inode: fp.inode,
            content_hash,
        };
        if previous.is_some_and(|old| old.content_hash == content_hash) {
            return Ok(Outcome::Restamp(state));
        }
        if let Some(record) = failed.filter(|record| record.state.content_hash == content_hash) {
            return Ok(Outcome::RestampUnchunkable(state, record.reason.clone()));
        }
        let Ok(src) = String::from_utf8(bytes) else {
            tracing::warn!(path = %rel, "recording a file that is not valid UTF-8");
            return Ok(Outcome::NotUtf8(state));
        };
        let chunked = chunkers.chunk(language, rel, &src, self.tokens);
        Ok(Outcome::Chunked(state, chunked))
    }
}

/// Host parallelism for worker pools.
fn available_parallelism() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
}

/// Everything the parallel scan produced, sorted by path.
struct Scanned {
    outcomes: Vec<(String, Outcome)>,
    skipped: Vec<Skipped>,
}

/// Rebuilt chunks of one file, or the read failure.
type FileChunks = Result<Vec<PendingChunk>, Error>;

/// Lists `root`'s files and diffs them against `stored`, the chunked files,
/// and `recorded`, the files that failed to chunk.
pub(super) fn plan(
    root: &Path,
    stored: HashMap<String, FileState>,
    recorded: HashMap<String, Unchunkable>,
    tokens: &dyn TokenCounter,
) -> Result<Plan, Error> {
    let ctx = ScanCtx {
        root,
        stored: &stored,
        recorded: &recorded,
        tokens,
    };
    let Scanned { outcomes, skipped } = match tracked_paths(root) {
        Some(listed) => {
            let TrackedPaths { entries, skipped } = listed?;
            scan_tracked(ctx, entries, skipped)?
        }
        None => scan_walk(ctx)?,
    };
    Ok(assemble_plan(outcomes, skipped, stored, recorded))
}

/// Folds `outcomes` (in sorted path order) into a deterministic [`Plan`].
fn assemble_plan(
    outcomes: Vec<(String, Outcome)>,
    skipped: Vec<Skipped>,
    stored: HashMap<String, FileState>,
    recorded: HashMap<String, Unchunkable>,
) -> Plan {
    let mut plan = Plan {
        changes: Vec::new(),
        texts: HashMap::new(),
        restamped: Vec::new(),
        files_scanned: 0,
        files_added: 0,
        files_modified: 0,
        files_removed: 0,
        files_restamped: 0,
        files_chunked: 0,
        skipped,
    };
    // Paths whose stored rows this pass keeps, rewrites or replaces; any
    // other stored path is gone.
    let mut live: HashSet<String> = HashSet::with_capacity(outcomes.len());
    for (rel, outcome) in outcomes {
        match outcome {
            Outcome::NotAFile => {}
            Outcome::VanishedAfterStat => {
                plan.files_scanned += 1;
            }
            Outcome::Live => {
                plan.files_scanned += 1;
                live.insert(rel);
            }
            Outcome::Restamp(state) => {
                plan.files_scanned += 1;
                plan.files_restamped += 1;
                live.insert(rel);
                plan.restamped.push(state.path.clone());
                plan.changes.push(FileChange::Restamp(state));
            }
            Outcome::KeepUnchunkable(reason) => {
                plan.files_scanned += 1;
                live.insert(rel.clone());
                plan.skipped.push(Skipped {
                    path: rel,
                    reason: reason.into(),
                });
            }
            Outcome::RestampUnchunkable(state, reason) => {
                plan.files_scanned += 1;
                plan.files_restamped += 1;
                live.insert(rel.clone());
                plan.skipped.push(Skipped {
                    path: rel,
                    reason: reason.into(),
                });
                plan.changes.push(FileChange::RestampUnchunkable(state));
            }
            Outcome::NotUtf8(state) => {
                plan.files_scanned += 1;
                let was_chunked = stored.contains_key(&rel);
                live.insert(rel);
                plan.unchunkable(
                    was_chunked,
                    Unchunkable {
                        state,
                        reason: UnchunkableReason::NotUtf8,
                    },
                );
            }
            Outcome::Chunked(state, chunked) => {
                plan.files_scanned += 1;
                plan.files_chunked += 1;
                let chunked = match chunked {
                    Ok(chunked) => chunked,
                    Err(error) => {
                        tracing::warn!(path = %rel, %error, "recording a file that does not parse");
                        let was_chunked = stored.contains_key(&rel);
                        live.insert(rel);
                        plan.unchunkable(
                            was_chunked,
                            Unchunkable {
                                state,
                                reason: UnchunkableReason::Malformed(error.to_string()),
                            },
                        );
                        continue;
                    }
                };
                let mut records = Vec::with_capacity(chunked.len());
                for (record, text) in chunked {
                    plan.texts
                        .entry(record.content_hash)
                        .or_insert_with(|| PendingChunk {
                            path: rel.clone(),
                            title: record.title.clone(),
                            lines: record.lines.clone(),
                            content_hash: record.content_hash,
                            text,
                        });
                    records.push(record);
                }
                if stored.contains_key(&rel) {
                    plan.files_modified += 1;
                } else {
                    plan.files_added += 1;
                }
                live.insert(rel);
                plan.changes.push(FileChange::Replace(state, records));
            }
        }
    }
    // Whatever was stored but not seen alive is gone: deleted (including
    // vanished mid-pass) or no longer tracked. A chunked file that now
    // fails to chunk was counted as removed when it was recorded.
    let mut gone: Vec<String> = stored
        .values()
        .chain(recorded.values().map(|record| &record.state))
        .filter(|state| !live.contains(&state.path))
        .map(|state| state.path.clone())
        .collect();
    gone.sort_unstable();
    plan.files_removed += gone.iter().filter(|p| stored.contains_key(*p)).count() as u64;
    plan.changes
        .extend(gone.into_iter().map(FileChange::Remove));
    plan
}

/// Rebuilds the text of stored chunks from their files' bytes and byte
/// ranges, without parsing. The pass reconciled the index moments ago, so the
/// stored rows are the truth; the hash check only guards against a file
/// rewritten in the meantime, whose chunks are then left out and handled by
/// the next pass (as are files deleted in the meantime). Each file is read
/// and validated once, however many of its chunks are rebuilt; multiple files
/// are processed in parallel while preserving sorted-path order.
pub(super) fn read_chunks(
    root: &Path,
    mut stored: Vec<StoredChunk>,
) -> Result<Vec<PendingChunk>, Error> {
    if stored.is_empty() {
        return Ok(Vec::new());
    }
    stored.sort_by(|a, b| a.path.cmp(&b.path));
    let mut groups: Vec<Vec<StoredChunk>> = Vec::new();
    for chunk in stored {
        if let Some(last) = groups.last_mut().filter(|g| g[0].path == chunk.path) {
            last.push(chunk);
        } else {
            groups.push(vec![chunk]);
        }
    }
    if groups.len() == 1 {
        let mut path_buf = PathBuf::with_capacity(root.as_os_str().len() + 128);
        return read_file_chunks(root, groups.remove(0), &mut path_buf);
    }
    let group_count = groups.len();
    let workers = available_parallelism().min(group_count);
    let queue = Mutex::new(groups.into_iter().enumerate());
    let failed = AtomicBool::new(false);
    let per_worker: Vec<Vec<(usize, FileChunks)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut path_buf = PathBuf::with_capacity(root.as_os_str().len() + 128);
                    let mut done = Vec::new();
                    loop {
                        if failed.load(Ordering::Relaxed) {
                            break;
                        }
                        let next = queue.lock().expect("read_chunks queue not poisoned").next();
                        let Some((idx, chunks)) = next else {
                            break;
                        };
                        let res = read_file_chunks(root, chunks, &mut path_buf);
                        if res.is_err() {
                            failed.store(true, Ordering::Relaxed);
                            done.push((idx, res));
                            break;
                        }
                        done.push((idx, res));
                    }
                    done
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("read_chunks worker"))
            .collect()
    });
    let mut slots: Vec<Option<FileChunks>> = (0..group_count).map(|_| None).collect();
    for worker_done in per_worker {
        for (idx, res) in worker_done {
            slots[idx] = Some(res);
        }
    }
    if failed.load(Ordering::Relaxed) {
        for slot in slots {
            if let Some(Err(err)) = slot {
                return Err(err);
            }
        }
        unreachable!("failed flag is set only when an Err was pushed");
    }
    let mut out = Vec::new();
    for slot in slots {
        out.extend(slot.expect("every group ran").expect("checked no errors"));
    }
    Ok(out)
}

/// Reads one file once and rebuilds all of its `chunks`.
fn read_file_chunks(
    root: &Path,
    chunks: Vec<StoredChunk>,
    path_buf: &mut PathBuf,
) -> Result<Vec<PendingChunk>, Error> {
    path_buf.clear();
    path_buf.push(root);
    path_buf.push(&chunks[0].path);
    let bytes = match fs::read(&*path_buf) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(source) => {
            return Err(Error::Io {
                path: chunks.into_iter().next().expect("non-empty group").path,
                source,
            });
        }
    };
    let Ok(src) = String::from_utf8(bytes) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        let Some(text) = chunk::rebuild_text(
            &src,
            chunk.members.iter().map(|m| (m.bytes.clone(), m.kind)),
        ) else {
            continue;
        };
        if ContentHash::of_chunk(&chunk.title, &text) != chunk.content_hash {
            continue;
        }
        out.push(PendingChunk {
            path: chunk.path,
            title: chunk.title,
            lines: chunk.lines,
            content_hash: chunk.content_hash,
            text,
        });
    }
    Ok(out)
}

/// Supported regular-file entries read from the git index, sorted and deduped
/// by path, before any `lstat`.
struct TrackedPaths {
    entries: Vec<(String, Language)>,
    skipped: Vec<Skipped>,
}

/// Whether `err` is an entry below the root that vanished between the
/// directory listing and the stat: a deletion, not a failure of the walk. An
/// error at the root itself (depth 0, or no depth) is never a deletion.
fn is_vanished(err: &ignore::Error) -> bool {
    err.depth().is_some_and(|depth| depth > 0)
        && err
            .io_error()
            .is_some_and(|e| e.kind() == io::ErrorKind::NotFound)
}

/// `root`'s git index entries: `None` when `root` is not inside a git
/// worktree (or the worktree's index cannot be read as files), else the
/// supported tracked paths under it, sorted and deduplicated across conflict
/// stages without touching the filesystem.
fn tracked_paths(root: &Path) -> Option<Result<TrackedPaths, Error>> {
    let repo = git2::Repository::discover(root).ok()?;
    let workdir = repo.workdir()?;
    // `root` is `workdir` or under it; the prefix in the index's
    // `/`-separated spelling selects the entries under `root`.
    let prefix = std::fs::canonicalize(root)
        .ok()
        .zip(std::fs::canonicalize(workdir).ok())
        .and_then(|(root, workdir)| root.strip_prefix(&workdir).ok().map(|p| p.to_owned()))
        .and_then(|prefix| rel_string(&prefix))?;
    Some((|| {
        let index = repo.index()?;
        let mut entries: Vec<(String, Language)> = Vec::with_capacity(index.len());
        let mut skipped = Vec::new();
        let file_modes = [
            git2::FileMode::Blob,
            git2::FileMode::BlobGroupWritable,
            git2::FileMode::BlobExecutable,
        ]
        .map(u32::from);
        for entry in index.iter() {
            // A regular file only: a gitlink, symlink or tree entry has no
            // bytes of its own.
            if !file_modes.contains(&entry.mode) {
                continue;
            }
            let Ok(path) = str::from_utf8(&entry.path) else {
                tracing::warn!(path = ?entry.path, "skipping a path that is not valid UTF-8");
                skipped.push(Skipped {
                    path: String::from_utf8_lossy(&entry.path).into_owned(),
                    reason: SkipReason::NotUtf8Path,
                });
                continue;
            };
            let rel = if prefix.is_empty() {
                path
            } else {
                match path
                    .strip_prefix(prefix.as_str())
                    .and_then(|rest| rest.strip_prefix('/'))
                {
                    Some(rel) => rel,
                    None => continue,
                }
            };
            // Filter unsupported extensions before allocating or stat'ing.
            let Some(language) = Language::of_path(Path::new(rel)) else {
                continue;
            };
            // Conflicted entries appear consecutively across stages in the git
            // index; skip duplicates before allocating.
            if entries.last().is_some_and(|(prev, _)| prev == rel) {
                continue;
            }
            entries.push((rel.to_owned(), language));
        }
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        entries.dedup_by(|a, b| a.0 == b.0);
        Ok(TrackedPaths { entries, skipped })
    })())
}

/// Stats, reads, hashes, validates and chunks git-tracked `entries` in
/// parallel, returning outcomes in `entries`'s sorted path order.
fn scan_tracked(
    ctx: ScanCtx<'_>,
    entries: Vec<(String, Language)>,
    skipped: Vec<Skipped>,
) -> Result<Scanned, Error> {
    if entries.is_empty() {
        return Ok(Scanned {
            outcomes: Vec::new(),
            skipped,
        });
    }
    let workers = available_parallelism().min(entries.len());
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let per_worker: Vec<Vec<(usize, Result<Outcome, Error>)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut chunkers = Chunkers::default();
                    let mut full_path = PathBuf::with_capacity(ctx.root.as_os_str().len() + 128);
                    let mut out = Vec::new();
                    loop {
                        if failed.load(Ordering::Relaxed) {
                            break;
                        }
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= entries.len() {
                            break;
                        }
                        let (rel, language) = &entries[idx];
                        full_path.clear();
                        full_path.push(ctx.root);
                        full_path.push(rel);
                        let res = match fs::symlink_metadata(&full_path) {
                            Ok(meta) if meta.is_file() => Fingerprint::from_meta(rel, &meta)
                                .and_then(|fp| {
                                    ctx.process_file(&full_path, rel, *language, fp, &mut chunkers)
                                }),
                            Ok(_) => Ok(Outcome::NotAFile),
                            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Outcome::NotAFile),
                            Err(source) => Err(Error::Io {
                                path: rel.clone(),
                                source,
                            }),
                        };
                        if res.is_err() {
                            failed.store(true, Ordering::Relaxed);
                            out.push((idx, res));
                            break;
                        }
                        out.push((idx, res));
                    }
                    out
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("scan worker"))
            .collect()
    });
    let mut slots: Vec<Option<Result<Outcome, Error>>> = (0..entries.len()).map(|_| None).collect();
    for done in per_worker {
        for (idx, res) in done {
            slots[idx] = Some(res);
        }
    }
    if failed.load(Ordering::Relaxed) {
        for slot in slots {
            if let Some(Err(err)) = slot {
                return Err(err);
            }
        }
        unreachable!("failed flag is set only when an Err was pushed");
    }
    let outcomes = entries
        .into_iter()
        .zip(slots)
        .map(|((rel, _), slot)| {
            (
                rel,
                slot.expect("every entry ran").expect("checked no errors"),
            )
        })
        .collect();
    Ok(Scanned { outcomes, skipped })
}

#[derive(Default)]
struct WalkShared {
    outcomes: Vec<(String, Outcome)>,
    skipped: Vec<Skipped>,
    error: Option<Error>,
}

struct WalkVisitorBuilder<'s> {
    ctx: ScanCtx<'s>,
    failed: &'s AtomicBool,
    shared: &'s Mutex<WalkShared>,
}

impl<'s> ParallelVisitorBuilder<'s> for WalkVisitorBuilder<'s> {
    fn build(&mut self) -> Box<dyn ParallelVisitor + 's> {
        Box::new(WalkVisitor {
            ctx: self.ctx,
            failed: self.failed,
            shared: self.shared,
            chunkers: Chunkers::default(),
            outcomes: Vec::new(),
            skipped: Vec::new(),
            error: None,
        })
    }
}

struct WalkVisitor<'s> {
    ctx: ScanCtx<'s>,
    failed: &'s AtomicBool,
    shared: &'s Mutex<WalkShared>,
    chunkers: Chunkers,
    outcomes: Vec<(String, Outcome)>,
    skipped: Vec<Skipped>,
    error: Option<Error>,
}

impl WalkVisitor<'_> {
    fn fail(&mut self, err: Error) -> WalkState {
        self.error = Some(err);
        self.failed.store(true, Ordering::Relaxed);
        WalkState::Quit
    }
}

impl ParallelVisitor for WalkVisitor<'_> {
    fn visit(&mut self, entry: Result<ignore::DirEntry, ignore::Error>) -> WalkState {
        if self.failed.load(Ordering::Relaxed) {
            return WalkState::Quit;
        }
        let entry = match entry {
            Ok(entry) => entry,
            Err(e) if is_vanished(&e) => return WalkState::Continue,
            Err(e) => return self.fail(e.into()),
        };
        if !entry.file_type().is_some_and(|t| t.is_file()) {
            return WalkState::Continue;
        }
        let Some(language) = Language::of_path(entry.path()) else {
            return WalkState::Continue;
        };
        let rel = entry
            .path()
            .strip_prefix(self.ctx.root)
            .expect("the walker yields paths under its root");
        let Some(rel_utf8) = rel_string(rel) else {
            tracing::warn!(path = ?rel, "skipping a path that is not valid UTF-8");
            self.skipped.push(Skipped {
                path: rel.to_string_lossy().into_owned(),
                reason: SkipReason::NotUtf8Path,
            });
            return WalkState::Continue;
        };
        let meta = match entry.metadata() {
            Ok(meta) => meta,
            Err(e) if is_vanished(&e) => return WalkState::Continue,
            Err(e) => return self.fail(e.into()),
        };
        let fp = match Fingerprint::from_meta(&rel_utf8, &meta) {
            Ok(fp) => fp,
            Err(err) => return self.fail(err),
        };
        match self
            .ctx
            .process_file(entry.path(), &rel_utf8, language, fp, &mut self.chunkers)
        {
            Ok(outcome) => {
                self.outcomes.push((rel_utf8, outcome));
                WalkState::Continue
            }
            Err(err) => self.fail(err),
        }
    }
}

impl Drop for WalkVisitor<'_> {
    fn drop(&mut self) {
        let mut shared = self.shared.lock().expect("walk mutex not poisoned");
        if let Some(err) = self.error.take() {
            shared.error.get_or_insert(err);
        }
        shared.outcomes.append(&mut self.outcomes);
        shared.skipped.append(&mut self.skipped);
    }
}

/// Walks every supported file under `root` in parallel, streaming stat, read,
/// hash, validation and chunking on the walker's workers: it is not inside a
/// git worktree, so no ignore rules apply — a collection's documents must not
/// be hidden by a rule a parent directory carries. Reserved directories are
/// skipped, dot-files are source too and symlinks are not followed.
fn scan_walk(ctx: ScanCtx<'_>) -> Result<Scanned, Error> {
    let mut builder = WalkBuilder::new(ctx.root);
    builder
        .standard_filters(false)
        .hidden(false)
        .require_git(false)
        .follow_links(false)
        .threads(available_parallelism())
        .filter_entry(|entry| {
            !(entry.depth() > 0
                && entry.file_type().is_some_and(|t| t.is_dir())
                && RESERVED_DIRS.iter().any(|d| entry.file_name() == *d))
        });
    let failed = AtomicBool::new(false);
    let shared = Mutex::new(WalkShared::default());
    let mut visitor_builder = WalkVisitorBuilder {
        ctx,
        failed: &failed,
        shared: &shared,
    };
    builder.build_parallel().visit(&mut visitor_builder);
    let mut shared = shared.into_inner().expect("walk mutex not poisoned");
    if let Some(err) = shared.error {
        return Err(err);
    }
    shared.outcomes.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    shared.skipped.sort_unstable_by(|a, b| a.path.cmp(&b.path));
    Ok(Scanned {
        outcomes: shared.outcomes,
        skipped: shared.skipped,
    })
}

/// `/`-separated form of a relative path; `None` when a component is not
/// UTF-8.
fn rel_string(rel: &Path) -> Option<String> {
    let mut out = String::new();
    for component in rel.components() {
        if !out.is_empty() {
            out.push('/');
        }
        out.push_str(component.as_os_str().to_str()?);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;
    use std::ops::Range;
    use std::os::unix::ffi::OsStrExt;

    use super::*;
    use crate::store::{StoredMember, StoredMemberKind};

    fn stored(path: &str, title: &str, text: &str, range: Range<u64>) -> StoredChunk {
        with_ranges(path, title, text, vec![(range, StoredMemberKind::Text)])
    }

    fn with_ranges(
        path: &str,
        title: &str,
        text: &str,
        members: Vec<(Range<u64>, StoredMemberKind)>,
    ) -> StoredChunk {
        StoredChunk {
            path: path.into(),
            title: title.into(),
            lines: 1..=1,
            members: members
                .into_iter()
                .map(|(bytes, kind)| StoredMember { bytes, kind })
                .collect(),
            content_hash: ContentHash::of_chunk(title, text),
        }
    }

    #[test]
    fn read_chunks_joins_member_ranges() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a.rs"), "fn a() {}\n\nfn b() {}\n").unwrap();
        let chunk = with_ranges(
            "a.rs",
            "t",
            "fn a() {}\nfn b() {}",
            vec![
                (0..9, StoredMemberKind::Text),
                (11..20, StoredMemberKind::Text),
            ],
        );
        let out = read_chunks(dir.path(), vec![chunk]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].text, "fn a() {}\nfn b() {}");
    }

    #[test]
    fn a_signature_member_rebuilds_as_write_text_wrote_it() {
        // A line-split part after the first: the signature member — the
        // collapsed, cut signature plus ` …\n` — ahead of the part's text.
        let src = "fn f(\n    a: u8,\n    b: u8,\n) -> u8 {\n    a + b\n}\n";
        let chunk = chunk::Chunk {
            title: "t".into(),
            kind: chunk::ChunkKind::Packed,
            lines: 1..=7,
            members: smallvec::smallvec![
                chunk::Member {
                    bytes: 0..35,
                    kind: chunk::MemberKind::Signature { cut: 20 },
                    symbol: String::new(),
                },
                chunk::Member {
                    bytes: 35..50,
                    kind: chunk::MemberKind::Doc,
                    symbol: String::new(),
                },
            ],
        };
        let mut text = String::new();
        chunk.write_text(src, &mut text);
        let members = [
            (0..35, StoredMemberKind::Signature { cut: 20 }),
            (35..50, StoredMemberKind::Text),
        ];
        assert_eq!(
            chunk::rebuild_text(src, members.iter().cloned()),
            Some(text.clone())
        );
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a.rs"), src).unwrap();
        let stored = with_ranges("a.rs", "t", &text, members.to_vec());
        let out = read_chunks(dir.path(), vec![stored]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].text, text);
    }

    #[test]
    fn read_chunks_rebuilds_every_chunk_of_one_file() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a.rs"), "fn a() {}\nfn b() {}\nfn c() {}\n").unwrap();
        let chunks = vec![
            stored("a.rs", "t", "fn a() {}", 0..9),
            stored("a.rs", "t", "fn b() {}", 10..19),
            stored("a.rs", "t", "fn c() {}", 20..29),
        ];
        let out = read_chunks(dir.path(), chunks).unwrap();
        assert_eq!(out.len(), 3);
        let texts: Vec<&str> = out.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(texts, ["fn a() {}", "fn b() {}", "fn c() {}"]);
    }

    #[test]
    fn read_chunks_skips_every_chunk_of_a_file_that_is_not_utf8() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("bad.rs"), b"fn a() {}\xff\nfn b() {}\n").unwrap();
        fs::write(dir.path().join("good.rs"), "fn g() {}\n").unwrap();
        let chunks = vec![
            stored("bad.rs", "t", "fn a() {}", 0..9),
            stored("bad.rs", "t", "fn b() {}", 11..20),
            stored("good.rs", "t", "fn g() {}", 0..9),
        ];
        let out = read_chunks(dir.path(), chunks).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].path, "good.rs");
        assert_eq!(out[0].text, "fn g() {}");
    }

    #[test]
    fn read_chunks_treats_a_vanished_file_as_a_deletion() {
        let dir = tempfile::tempdir().unwrap();
        let chunk = stored("gone.rs", "t", "x", 0..1);
        assert!(read_chunks(dir.path(), vec![chunk]).unwrap().is_empty());
    }

    #[test]
    fn read_chunks_drops_chunks_of_a_rewritten_file() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a.rs"), "fn changed() {}\n").unwrap();
        let stale = stored("a.rs", "t", "fn a() {}", 0..9);
        let short = stored("a.rs", "t", "fn a() {}", 0..999);
        assert!(
            read_chunks(dir.path(), vec![stale, short])
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn a_not_found_walk_error_is_a_vanished_entry() {
        let gone = ignore::Error::WithDepth {
            depth: 2,
            err: Box::new(ignore::Error::WithPath {
                path: "x".into(),
                err: Box::new(ignore::Error::Io(io::ErrorKind::NotFound.into())),
            }),
        };
        assert!(is_vanished(&gone));
        let root = ignore::Error::WithDepth {
            depth: 0,
            err: Box::new(ignore::Error::WithPath {
                path: "x".into(),
                err: Box::new(ignore::Error::Io(io::ErrorKind::NotFound.into())),
            }),
        };
        assert!(!is_vanished(&root));
        let denied = ignore::Error::Io(io::ErrorKind::PermissionDenied.into());
        assert!(!is_vanished(&denied));
    }

    #[test]
    fn rel_string_rejects_non_utf8_components() {
        assert_eq!(rel_string(Path::new("a/b.rs")).as_deref(), Some("a/b.rs"));
        assert_eq!(
            rel_string(Path::new(OsStr::from_bytes(b"a/b\xff.rs"))),
            None
        );
    }

    #[test]
    fn read_chunks_parallel_preserves_sorted_path_and_chunk_order() {
        let dir = tempfile::tempdir().unwrap();
        let mut chunks = Vec::new();
        for idx in (0..16).rev() {
            let name = format!("f{idx:02}.rs");
            let a = format!("fn a{idx}() {{}}");
            let b = format!("fn b{idx}() {{}}");
            let content = format!("{a}\n{b}\n");
            fs::write(dir.path().join(&name), &content).unwrap();
            chunks.push(stored(&name, "t1", &a, 0..a.len() as u64));
            let b_start = (a.len() + 1) as u64;
            chunks.push(stored(&name, "t2", &b, b_start..b_start + b.len() as u64));
        }
        // Interleave a missing file and a non-UTF-8 file alongside the valid files.
        fs::write(dir.path().join("z_bad.rs"), b"fn x() {}\xff\n").unwrap();
        chunks.push(stored("m_missing.rs", "t", "fn m() {}", 0..9));
        chunks.push(stored("z_bad.rs", "t", "fn x() {}", 0..9));

        let out = read_chunks(dir.path(), chunks).unwrap();
        assert_eq!(out.len(), 32);
        for idx in 0..16 {
            let name = format!("f{idx:02}.rs");
            assert_eq!(out[idx * 2].path, name);
            assert_eq!(out[idx * 2].text, format!("fn a{idx}() {{}}"));
            assert_eq!(out[idx * 2 + 1].path, name);
            assert_eq!(out[idx * 2 + 1].text, format!("fn b{idx}() {{}}"));
        }
    }
}
