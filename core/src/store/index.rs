//! The per-worktree index under the daemon's [`StateDir`]: file state,
//! chunk metadata and a contentless FTS5 table over chunk titles and
//! bodies.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::ops::{Range, RangeInclusive};
use std::path::{Path, PathBuf};

use rusqlite::{
    Connection, OptionalExtension, Statement, Transaction, TransactionBehavior, params,
};
use tokio::sync::{mpsc, oneshot};

use super::query::{self, ChunkFilter, ChunkId, ChunkRow, QueryStmts, Side};
use super::{
    ChunkRecord, ContentHash, Error, FileState, Unchunkable, cached_stmt, enable_wal,
    ensure_version, hashes_json, ids_json, open_conn, open_read_only, remove_db_files,
    send_and_wait, spawn_actor,
};
use crate::StateDir;

/// Schema generation; a database at any other version is deleted and rebuilt.
const SCHEMA_VERSION: i64 = 11;

/// One file's change inside an atomic batch.
#[derive(Debug)]
pub enum FileChange {
    /// The file's new fingerprint and current chunks; replaces whatever was
    /// stored for its path.
    Replace(FileState, Vec<ChunkRecord>),
    /// The file is gone from the worktree.
    Remove(String),
    /// The file's bytes are unchanged but its stat fingerprint moved; the
    /// stored chunks stay and only the fingerprint is rewritten. The path
    /// must already be stored.
    Restamp(FileState),
    /// The file fails to chunk: replaces whatever was stored for its path,
    /// chunks included, with an unchunkable record.
    Unchunkable(Unchunkable),
    /// An unchunkable file's bytes are unchanged but its stat fingerprint
    /// moved; only those are rewritten. The path must already be recorded
    /// as unchunkable.
    RestampUnchunkable(FileState),
}

/// What an applied batch did to the chunk rows.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Applied {
    /// Chunk rows deleted, including those a replaced file held before.
    pub chunks_removed: u64,
    /// Chunk rows inserted.
    pub chunks_added: u64,
    /// The content hashes of the deleted rows, distinct, in deletion order;
    /// a hash the batch inserted again is listed too.
    pub removed_hashes: Vec<ContentHash>,
}

/// One stored chunk row's content hash, with its file's path and the row's
/// side: what reconcile's books are loaded from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowHash {
    /// Worktree-relative path of the file.
    pub path: String,
    /// The row's content hash.
    pub content_hash: ContentHash,
    /// The list the row's chunk belongs to.
    pub side: Side,
}

/// Where a stored chunk's text lives: enough to rebuild it from the file's
/// bytes without parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredChunk {
    /// Worktree-relative path of the file.
    pub path: String,
    /// The chunk's title.
    pub title: String,
    /// 1-based line range, inclusive.
    pub lines: RangeInclusive<u32>,
    /// The chunk's members, in order; the text is the slices joined by `\n`,
    /// a signature member emitting its slice whitespace-collapsed plus
    /// ` …\n`.
    pub members: Vec<StoredMember>,
    /// The vector cache key.
    pub content_hash: ContentHash,
}

/// One stored member's byte range and how its slice is emitted when the
/// chunk's text is rebuilt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredMember {
    /// Byte range in the file.
    pub bytes: Range<u64>,
    /// How the member's slice becomes text.
    pub kind: StoredMemberKind,
}

/// How a stored member's slice becomes text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoredMemberKind {
    /// The slice verbatim, joined by `\n` with the other members.
    Text,
    /// A split part's signature: the slice whitespace-collapsed, cut to
    /// `cut` characters, plus ` …\n`.
    Signature {
        /// Characters of the collapsed signature the prefix carries.
        cut: usize,
    },
}

impl StoredMemberKind {
    /// The `kind`/`cut` member columns decoded: a `signature` row emits its
    /// collapsed prefix, every other kind its slice verbatim. Every member
    /// query selects `cut` as column 3, the index the range error reports.
    pub(crate) fn from_columns(kind: &str, cut: i64) -> rusqlite::Result<Self> {
        if kind == crate::chunk::MemberKind::SIGNATURE_NAME {
            Ok(Self::Signature {
                cut: usize::try_from(cut)
                    .map_err(|_| rusqlite::Error::IntegralValueOutOfRange(3, cut))?,
            })
        } else {
            Ok(Self::Text)
        }
    }
}

/// What an index file's `meta` row records, read without an actor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredMeta {
    /// The chunker fingerprint the rows were built under.
    pub chunker: String,
    /// The model id whose token counter capped every chunk.
    pub model_id: String,
    /// The stored phase.
    pub phase: Phase,
}

/// The `meta` row of the index at `path` on a read-only connection: `None`
/// when the file is at another schema version, which [`Index::open`] would
/// discard, or recorded no identity yet. A writer on the file serializes the
/// read behind its commit under the busy timeout.
///
/// # Errors
///
/// When `path` is missing or not a database, or SQLite rejects the read.
pub fn stored_meta(path: &Path) -> Result<Option<StoredMeta>, Error> {
    let conn = open_read_only(path)?;
    let version: i64 = conn.pragma_query_value(None, "user_version", |row| row.get(0))?;
    if version != SCHEMA_VERSION {
        return Ok(None);
    }
    match conn.query_row(
        "SELECT chunker, model_id, phase FROM meta WHERE id = 1",
        [],
        |row| {
            Ok(StoredMeta {
                chunker: row.get(0)?,
                model_id: row.get(1)?,
                phase: Phase::from_column(row.get(2)?)?,
            })
        },
    ) {
        Ok(meta) => Ok(Some(meta)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// Copies the index at `src` to the new file `dst` as one committed state,
/// over a read-only connection: copy-on-write with `clonefile` on macOS,
/// with `VACUUM INTO` elsewhere and on a volume without clones. A writer on
/// `src` serializes the copy behind its commit under the busy timeout. On
/// error a partial destination may be left for the caller to remove.
///
/// # Errors
///
/// When `src` cannot be read, or `dst` exists or cannot be written.
#[cfg(feature = "seed")]
pub fn clone_index(src: &Path, dst: &Path) -> Result<(), Error> {
    let mut conn = open_read_only(src)?;
    super::copy_db(&mut conn, src, dst)
}

/// Stores `phase` in the `meta` row of the index at `path` on its own
/// write connection: the seeding path stamps a copy `FirstIndex` before
/// the worktree's `Index` opens it.
///
/// # Errors
///
/// [`Error::NotAligned`] when the index has recorded no identity; or when
/// `path` cannot be opened or SQLite rejects the write.
pub fn set_stored_phase(path: &Path, phase: Phase) -> Result<(), Error> {
    let conn = open_conn(path)?;
    let mut stmts = IndexStmts::default();
    set_phase(&conn, &mut stmts, phase)
}

/// How far the index has come: whether indexing has ever caught up with the
/// worktree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// The first pass over the worktree has not finished.
    FirstIndex,
    /// The index has been complete once and is kept up to date.
    Maintained,
}

impl Phase {
    const fn column(self) -> i64 {
        match self {
            Self::FirstIndex => 0,
            Self::Maintained => 1,
        }
    }

    fn from_column(value: i64) -> rusqlite::Result<Self> {
        match value {
            0 => Ok(Self::FirstIndex),
            1 => Ok(Self::Maintained),
            other => Err(rusqlite::Error::FromSqlConversionFailure(
                0,
                rusqlite::types::Type::Integer,
                format!("unknown index phase {other}").into(),
            )),
        }
    }
}

enum Request {
    Apply {
        changes: Vec<FileChange>,
        reply: oneshot::Sender<Result<Applied, Error>>,
    },
    RowHashes {
        reply: oneshot::Sender<Result<Vec<RowHash>, Error>>,
    },
    ChunkHashes {
        reply: oneshot::Sender<Result<Vec<ContentHash>, Error>>,
    },
    ChunksByHash {
        hashes: Vec<ContentHash>,
        reply: oneshot::Sender<Result<Vec<StoredChunk>, Error>>,
    },
    ChunksIn {
        paths: Vec<String>,
        reply: oneshot::Sender<Result<Vec<StoredChunk>, Error>>,
    },
    FileStates {
        reply: oneshot::Sender<Result<Vec<FileState>, Error>>,
    },
    Unchunkables {
        reply: oneshot::Sender<Result<Vec<Unchunkable>, Error>>,
    },
    Phase {
        reply: oneshot::Sender<Result<Phase, Error>>,
    },
    SetPhase {
        phase: Phase,
        reply: oneshot::Sender<Result<(), Error>>,
    },
    Align {
        chunker: String,
        model_id: String,
        reply: oneshot::Sender<Result<bool, Error>>,
    },
    Bm25 {
        query: String,
        filter: ChunkFilter,
        limit: u32,
        reply: oneshot::Sender<Result<Vec<ChunkId>, Error>>,
    },
    ByHashes {
        hashes: Vec<ContentHash>,
        filter: ChunkFilter,
        reply: oneshot::Sender<Result<Vec<Vec<ChunkId>>, Error>>,
    },
    Chunks {
        ids: Vec<ChunkId>,
        reply: oneshot::Sender<Result<Vec<ChunkRow>, Error>>,
    },
    HashesMatching {
        filter: ChunkFilter,
        reply: oneshot::Sender<Result<Vec<ContentHash>, Error>>,
    },
    Matching {
        query: String,
        ids: Vec<ChunkId>,
        reply: oneshot::Sender<Result<Vec<ChunkId>, Error>>,
    },
    Kinds {
        reply: oneshot::Sender<Result<Vec<String>, Error>>,
    },
}

/// Handle to the index actor; clones share the one connection's queue.
#[derive(Clone)]
pub struct Index {
    tx: mpsc::Sender<Request>,
}

impl Index {
    /// Opens — creating if needed — `worktree`'s index under `state`
    /// ([`StateDir::worktree_index`]); nothing is written under the
    /// worktree itself. `worktree` is its canonical root. The filesystem
    /// and SQLite work runs on the actor thread; `open` only awaits its
    /// outcome.
    ///
    /// A database found at another schema version is deleted and recreated.
    ///
    /// # Errors
    ///
    /// When `worktree` is not a directory, the state directory cannot be
    /// written, SQLite rejects the file, or the actor thread fails to
    /// spawn.
    pub async fn open(state: &StateDir, worktree: &Path) -> Result<Self, Error> {
        Self::open_at(worktree, state.worktree_index(worktree)).await
    }

    /// Opens — creating if needed — the index database at `path` for the
    /// tree rooted at `root`: [`Index::open`] with the database placed by
    /// the caller, as a document collection places its own.
    ///
    /// # Errors
    ///
    /// As [`Index::open`].
    pub async fn open_at(root: &Path, path: PathBuf) -> Result<Self, Error> {
        let root = root.to_path_buf();
        let tx = spawn_actor("repo-search-index", move || init(&root, &path), serve).await?;
        Ok(Self { tx })
    }

    /// Applies `changes` in one transaction: every file lands or none do.
    ///
    /// # Errors
    ///
    /// When SQLite rejects a change — the whole batch is rolled back — or the
    /// actor is gone.
    pub async fn apply(&self, changes: Vec<FileChange>) -> Result<Applied, Error> {
        send_and_wait(&self.tx, |reply| Request::Apply { changes, reply }).await
    }

    /// Replaces one file's state, chunks, members and FTS rows.
    ///
    /// # Errors
    ///
    /// As [`Index::apply`].
    pub async fn replace_file(
        &self,
        state: FileState,
        chunks: Vec<ChunkRecord>,
    ) -> Result<(), Error> {
        self.apply(vec![FileChange::Replace(state, chunks)])
            .await
            .map(drop)
    }

    /// Drops one file's state, chunks, members and FTS rows.
    ///
    /// # Errors
    ///
    /// As [`Index::apply`].
    pub async fn remove_file(&self, path: &str) -> Result<(), Error> {
        self.apply(vec![FileChange::Remove(path.to_owned())])
            .await
            .map(drop)
    }

    /// Every stored file fingerprint, for reconcile to diff the worktree walk
    /// against. Empty on a fresh or rebuilt index, which tells reconcile to do
    /// a full pass.
    ///
    /// # Errors
    ///
    /// When SQLite rejects the read or the actor is gone.
    pub async fn file_states(&self) -> Result<Vec<FileState>, Error> {
        send_and_wait(&self.tx, |reply| Request::FileStates { reply }).await
    }

    /// Every file recorded as unchunkable, for reconcile to diff the worktree
    /// walk against.
    ///
    /// # Errors
    ///
    /// When SQLite rejects the read or the actor is gone.
    pub async fn unchunkables(&self) -> Result<Vec<Unchunkable>, Error> {
        send_and_wait(&self.tx, |reply| Request::Unchunkables { reply }).await
    }

    /// Records that the index is built by the chunker `fingerprint` with the
    /// token counter of `model_id`. An index stored under another identity is
    /// emptied — files, chunks, members, full-text rows and the recorded
    /// unchunkable files, which another chunker may parse, in one
    /// transaction — so the next pass re-chunks every file; vectors live in
    /// the shared cache and are untouched. A fresh index only stores the
    /// identity; a matching one is left alone.
    ///
    /// Returns whether a populated index under another identity was emptied.
    ///
    /// # Errors
    ///
    /// When SQLite rejects the change or the actor is gone.
    pub async fn align_chunker(&self, fingerprint: &str, model_id: &str) -> Result<bool, Error> {
        send_and_wait(&self.tx, |reply| Request::Align {
            chunker: fingerprint.to_owned(),
            model_id: model_id.to_owned(),
            reply,
        })
        .await
    }

    /// The index's phase; [`Phase::FirstIndex`] until one is set, including
    /// before the index has recorded its identity.
    ///
    /// # Errors
    ///
    /// When SQLite rejects the read or the actor is gone.
    pub async fn phase(&self) -> Result<Phase, Error> {
        send_and_wait(&self.tx, |reply| Request::Phase { reply }).await
    }

    /// Stores the index's phase. A chunker change keeps it: the re-chunked
    /// files are embedded in the class the stored phase already names.
    ///
    /// # Errors
    ///
    /// [`Error::NotAligned`] before [`Index::align_chunker`] has run; or when
    /// SQLite rejects the change or the actor is gone.
    pub async fn set_phase(&self, phase: Phase) -> Result<(), Error> {
        send_and_wait(&self.tx, |reply| Request::SetPhase { phase, reply }).await
    }

    /// The first stored chunk (by id) of each of `hashes`, in the order given;
    /// a hash the index does not hold yields nothing.
    ///
    /// # Errors
    ///
    /// When SQLite rejects the read or the actor is gone.
    pub async fn chunks_by_hash(
        &self,
        hashes: Vec<ContentHash>,
    ) -> Result<Vec<StoredChunk>, Error> {
        send_and_wait(&self.tx, |reply| Request::ChunksByHash { hashes, reply }).await
    }

    /// Every stored chunk of `paths`, ordered by path then id, with its
    /// members; a path the index does not hold yields nothing.
    ///
    /// # Errors
    ///
    /// When SQLite rejects the read or the actor is gone.
    pub async fn chunks_in(&self, paths: Vec<String>) -> Result<Vec<StoredChunk>, Error> {
        send_and_wait(&self.tx, |reply| Request::ChunksIn { paths, reply }).await
    }

    /// The content hash of every stored chunk, one entry per chunk row in
    /// index order; reconcile checks them against the vector cache.
    ///
    /// # Errors
    ///
    /// When SQLite rejects the read or the actor is gone.
    pub async fn chunk_hashes(&self) -> Result<Vec<ContentHash>, Error> {
        send_and_wait(&self.tx, |reply| Request::ChunkHashes { reply }).await
    }

    /// Every stored chunk row as its path, content hash and side, in index
    /// order.
    ///
    /// # Errors
    ///
    /// When SQLite rejects the read or the actor is gone.
    pub async fn row_hashes(&self) -> Result<Vec<RowHash>, Error> {
        send_and_wait(&self.tx, |reply| Request::RowHashes { reply }).await
    }

    /// Up to `limit` chunks matching the FTS5 expression `query` and `filter`,
    /// best BM25 first.
    ///
    /// # Errors
    ///
    /// When SQLite rejects the expression or the read, or the actor is gone.
    pub async fn bm25(
        &self,
        query: String,
        filter: ChunkFilter,
        limit: u32,
    ) -> Result<Vec<ChunkId>, Error> {
        send_and_wait(&self.tx, |reply| Request::Bm25 {
            query,
            filter,
            limit,
            reply,
        })
        .await
    }

    /// For each of `hashes`, in order, the chunks holding it that pass
    /// `filter`; empty for a hash this index lacks or the filter rejects.
    ///
    /// # Errors
    ///
    /// When SQLite rejects the read or the actor is gone.
    pub async fn chunks_with_hashes(
        &self,
        hashes: Vec<ContentHash>,
        filter: ChunkFilter,
    ) -> Result<Vec<Vec<ChunkId>>, Error> {
        send_and_wait(&self.tx, |reply| Request::ByHashes {
            hashes,
            filter,
            reply,
        })
        .await
    }

    /// The rows of `ids`, in the order given; an id the index no longer
    /// holds is absent.
    ///
    /// # Errors
    ///
    /// When SQLite rejects the read or the actor is gone.
    pub async fn chunks(&self, ids: Vec<ChunkId>) -> Result<Vec<ChunkRow>, Error> {
        send_and_wait(&self.tx, |reply| Request::Chunks { ids, reply }).await
    }

    /// The distinct content hashes of the chunks that pass `filter`.
    ///
    /// # Errors
    ///
    /// When SQLite rejects the read or the actor is gone.
    pub async fn hashes_matching(&self, filter: ChunkFilter) -> Result<Vec<ContentHash>, Error> {
        send_and_wait(&self.tx, |reply| Request::HashesMatching { filter, reply }).await
    }

    /// The chunks among `ids` whose indexed text matches the FTS5 expression
    /// `query`, in id order.
    ///
    /// # Errors
    ///
    /// When SQLite rejects the expression or the read, or the actor is gone.
    pub async fn matching(&self, query: String, ids: Vec<ChunkId>) -> Result<Vec<ChunkId>, Error> {
        send_and_wait(&self.tx, |reply| Request::Matching { query, ids, reply }).await
    }

    /// Every distinct kind the index holds, chunk kinds and member kinds
    /// alike, sorted.
    ///
    /// # Errors
    ///
    /// When SQLite rejects the read or the actor is gone.
    pub async fn kinds(&self) -> Result<Vec<String>, Error> {
        send_and_wait(&self.tx, |reply| Request::Kinds { reply }).await
    }
}

/// Creates the index's state directory when missing, opens the index
/// database. Runs on the actor thread.
fn init(worktree: &Path, path: &Path) -> Result<Connection, Error> {
    if !worktree.is_dir() {
        return Err(Error::NotDirectory(worktree.to_path_buf()));
    }
    fs::create_dir_all(path.parent().expect("worktree_index names index.db"))?;
    open_schema(path)
}

/// Opens the index database at `path` at this build's schema version.
fn open_schema(path: &Path) -> Result<Connection, Error> {
    let mut conn = open_conn(path)?;
    match ensure_version(&mut conn, SCHEMA_VERSION, include_str!("index.sql"))? {
        None => {
            enable_wal(&conn, path)?;
            Ok(conn)
        }
        // A version-mismatched per-worktree index belongs to this worktree
        // alone; it is deleted — sidecars included — and rebuilt.
        Some(_) => {
            drop(conn);
            remove_db_files(path)?;
            let mut conn = open_conn(path)?;
            if let Some(found) =
                ensure_version(&mut conn, SCHEMA_VERSION, include_str!("index.sql"))?
            {
                return Err(Error::BadSchemaVersion {
                    path: path.to_path_buf(),
                    found,
                    want: SCHEMA_VERSION,
                });
            }
            enable_wal(&conn, path)?;
            Ok(conn)
        }
    }
}

/// Lazily prepared statements for index reads and writes, kept alive for the
/// lifetime of the actor's connection.
#[derive(Default)]
struct IndexStmts<'conn> {
    phase: Option<Statement<'conn>>,
    set_phase: Option<Statement<'conn>>,
    restamp: Option<Statement<'conn>>,
    restamp_unchunkable: Option<Statement<'conn>>,
    insert_unchunkable: Option<Statement<'conn>>,
    path_exists: Option<Statement<'conn>>,
    delete_fts: Option<Statement<'conn>>,
    delete_members: Option<Statement<'conn>>,
    delete_chunks: Option<Statement<'conn>>,
    delete_file: Option<Statement<'conn>>,
    delete_unchunkable: Option<Statement<'conn>>,
    insert_file: Option<Statement<'conn>>,
    insert_chunk: Option<Statement<'conn>>,
    insert_member: Option<Statement<'conn>>,
    insert_fts: Option<Statement<'conn>>,
    chunks_by_hash: Option<Statement<'conn>>,
    chunks_in: Option<Statement<'conn>>,
    stored_members_batch: Option<Statement<'conn>>,
    chunk_hashes: Option<Statement<'conn>>,
    row_hashes: Option<Statement<'conn>>,
    file_states: Option<Statement<'conn>>,
    unchunkables: Option<Statement<'conn>>,
}

fn serve(conn: Connection, mut rx: mpsc::Receiver<Request>) {
    let mut stmts = IndexStmts::default();
    let mut query_stmts = QueryStmts::default();
    let mut filter_cache = query::FilterCache::default();
    while let Some(request) = rx.blocking_recv() {
        match request {
            Request::Apply { changes, reply } => {
                let _ = reply.send(apply_with(&conn, &mut stmts, &changes));
            }
            Request::FileStates { reply } => {
                let _ = reply.send(file_states(&conn, &mut stmts));
            }
            Request::Unchunkables { reply } => {
                let _ = reply.send(unchunkables(&conn, &mut stmts));
            }
            Request::Phase { reply } => {
                let _ = reply.send(phase(&conn, &mut stmts));
            }
            Request::SetPhase { phase, reply } => {
                let _ = reply.send(set_phase(&conn, &mut stmts, phase));
            }
            Request::Align {
                chunker,
                model_id,
                reply,
            } => {
                let _ = reply.send(align_with(&conn, &chunker, &model_id));
            }
            Request::ChunksByHash { hashes, reply } => {
                let _ = reply.send(chunks_by_hash(&conn, &mut stmts, &hashes));
            }
            Request::ChunksIn { paths, reply } => {
                let _ = reply.send(chunks_in(&conn, &mut stmts, &paths));
            }
            Request::ChunkHashes { reply } => {
                let _ = reply.send(chunk_hashes(&conn, &mut stmts));
            }
            Request::RowHashes { reply } => {
                let _ = reply.send(row_hashes(&conn, &mut stmts));
            }
            Request::Bm25 {
                query,
                filter,
                limit,
                reply,
            } => {
                let params = filter_cache.params(&filter);
                let _ = reply.send(query::bm25(&conn, &mut query_stmts, &query, params, limit));
            }
            Request::ByHashes {
                hashes,
                filter,
                reply,
            } => {
                let params = filter_cache.params(&filter);
                let _ = reply.send(query::by_hashes(&conn, &mut query_stmts, &hashes, params));
            }
            Request::Chunks { ids, reply } => {
                let _ = reply.send(query::chunks_with(&conn, &mut query_stmts, &ids));
            }
            Request::HashesMatching { filter, reply } => {
                let params = filter_cache.params(&filter);
                let _ = reply.send(query::hashes_matching(&conn, &mut query_stmts, params));
            }
            Request::Matching { query, ids, reply } => {
                let _ = reply.send(query::matching(&conn, &mut query_stmts, &query, &ids));
            }
            Request::Kinds { reply } => {
                let _ = reply.send(query::kinds(&conn, &mut query_stmts));
            }
        }
    }
}

#[cfg(all(test, feature = "lang-rust"))]
fn apply(conn: &mut Connection, changes: &[FileChange]) -> Result<Applied, Error> {
    let mut stmts = IndexStmts::default();
    apply_with(conn, &mut stmts, changes)
}

fn apply_with<'conn>(
    conn: &'conn Connection,
    stmts: &mut IndexStmts<'conn>,
    changes: &[FileChange],
) -> Result<Applied, Error> {
    let tx = conn.unchecked_transaction()?;
    let mut applied = Applied::default();
    let mut seen = HashSet::new();
    let mut removed = |applied: &mut Applied, hashes: Vec<ContentHash>| {
        applied.chunks_removed += hashes.len() as u64;
        for hash in hashes {
            if seen.insert(hash) {
                applied.removed_hashes.push(hash);
            }
        }
    };
    for change in changes {
        match change {
            FileChange::Replace(state, chunks) => {
                let (hashes, added) = replace(conn, stmts, state, chunks)?;
                removed(&mut applied, hashes);
                applied.chunks_added += added;
            }
            FileChange::Remove(path) => removed(&mut applied, remove(conn, stmts, path)?),
            FileChange::Restamp(state) => restamp(conn, stmts, state)?,
            FileChange::Unchunkable(record) => {
                removed(&mut applied, record_unchunkable(conn, stmts, record)?);
            }
            FileChange::RestampUnchunkable(state) => restamp_unchunkable(conn, stmts, state)?,
        }
    }
    tx.commit()?;
    Ok(applied)
}

fn phase<'conn>(conn: &'conn Connection, stmts: &mut IndexStmts<'conn>) -> Result<Phase, Error> {
    let stored: Option<i64> = cached_stmt(&mut stmts.phase, conn, "SELECT phase FROM meta")?
        .query_row([], |row| row.get(0))
        .optional()?;
    Ok(stored
        .map(Phase::from_column)
        .transpose()?
        .unwrap_or(Phase::FirstIndex))
}

fn set_phase<'conn>(
    conn: &'conn Connection,
    stmts: &mut IndexStmts<'conn>,
    phase: Phase,
) -> Result<(), Error> {
    match cached_stmt(&mut stmts.set_phase, conn, "UPDATE meta SET phase = ?1")?
        .execute(params![phase.column()])?
    {
        1 => Ok(()),
        _ => Err(Error::NotAligned),
    }
}

#[cfg(all(test, feature = "lang-rust"))]
fn align(conn: &mut Connection, chunker: &str, model_id: &str) -> Result<bool, Error> {
    align_with(conn, chunker, model_id)
}

fn align_with(conn: &Connection, chunker: &str, model_id: &str) -> Result<bool, Error> {
    let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    let stored: Option<(String, String)> = tx
        .query_row("SELECT chunker, model_id FROM meta", [], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })
        .optional()?;
    if stored
        .as_ref()
        .is_some_and(|(c, m)| c == chunker && m == model_id)
    {
        return Ok(false);
    }
    let populated: bool = tx.query_row(
        "SELECT EXISTS (SELECT 1 FROM files) OR EXISTS (SELECT 1 FROM unchunkable)",
        [],
        |row| row.get(0),
    )?;
    if populated {
        tx.execute_batch(
            "INSERT INTO fts (fts) VALUES ('delete-all');
             DELETE FROM chunk_members;
             DELETE FROM chunks;
             DELETE FROM files;
             DELETE FROM unchunkable;",
        )?;
    }
    tx.execute(
        "INSERT INTO meta (id, chunker, model_id) VALUES (1, ?1, ?2) \
         ON CONFLICT (id) DO UPDATE SET chunker = ?1, model_id = ?2",
        params![chunker, model_id],
    )?;
    tx.commit()?;
    Ok(populated)
}

fn restamp<'conn>(
    conn: &'conn Connection,
    stmts: &mut IndexStmts<'conn>,
    state: &FileState,
) -> Result<(), Error> {
    let updated = cached_stmt(
        &mut stmts.restamp,
        conn,
        "UPDATE files SET size = ?2, mtime_ns = ?3, inode = ?4, content_hash = ?5 \
         WHERE path = ?1",
    )?
    .execute(params![
        state.path,
        i64_of(state.size)?,
        state.mtime_ns,
        i64_of(state.inode)?,
        state.content_hash,
    ])?;
    if updated == 1 {
        Ok(())
    } else {
        Err(Error::NotStored(state.path.clone()))
    }
}

fn restamp_unchunkable<'conn>(
    conn: &'conn Connection,
    stmts: &mut IndexStmts<'conn>,
    state: &FileState,
) -> Result<(), Error> {
    let updated = cached_stmt(
        &mut stmts.restamp_unchunkable,
        conn,
        "UPDATE unchunkable SET size = ?2, mtime_ns = ?3, inode = ?4, content_hash = ?5 \
         WHERE path = ?1",
    )?
    .execute(params![
        state.path,
        i64_of(state.size)?,
        state.mtime_ns,
        i64_of(state.inode)?,
        state.content_hash,
    ])?;
    if updated == 1 {
        Ok(())
    } else {
        Err(Error::NotStored(state.path.clone()))
    }
}

/// Replaces every stored row of the file with its unchunkable record. Returns
/// the deleted rows' content hashes.
fn record_unchunkable<'conn>(
    conn: &'conn Connection,
    stmts: &mut IndexStmts<'conn>,
    record: &Unchunkable,
) -> Result<Vec<ContentHash>, Error> {
    let state = &record.state;
    let removed = remove(conn, stmts, &state.path)?;
    cached_stmt(
        &mut stmts.insert_unchunkable,
        conn,
        "INSERT INTO unchunkable (path, size, mtime_ns, inode, content_hash, reason) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
    )?
    .execute(params![
        state.path,
        i64_of(state.size)?,
        state.mtime_ns,
        i64_of(state.inode)?,
        state.content_hash,
        record.reason
    ])?;
    Ok(removed)
}

/// Deletes every stored row of `path`, FTS first: the contentless table only
/// forgets the rows it is told to by rowid. Returns the deleted rows' content
/// hashes. Skips the delete statements when `path` is absent from both `files`
/// and `unchunkable`.
fn remove<'conn>(
    conn: &'conn Connection,
    stmts: &mut IndexStmts<'conn>,
    path: &str,
) -> Result<Vec<ContentHash>, Error> {
    let (in_files, in_unchunkable): (bool, bool) = cached_stmt(
        &mut stmts.path_exists,
        conn,
        "SELECT EXISTS(SELECT 1 FROM files WHERE path = ?1), \
                EXISTS(SELECT 1 FROM unchunkable WHERE path = ?1)",
    )?
    .query_row([path], |row| Ok((row.get(0)?, row.get(1)?)))?;
    let removed = if in_files {
        cached_stmt(
            &mut stmts.delete_fts,
            conn,
            "DELETE FROM fts WHERE rowid IN (SELECT id FROM chunks WHERE path = ?1)",
        )?
        .execute([path])?;
        cached_stmt(
            &mut stmts.delete_members,
            conn,
            "DELETE FROM chunk_members WHERE chunk_id IN (SELECT id FROM chunks WHERE path = ?1)",
        )?
        .execute([path])?;
        let removed = cached_stmt(
            &mut stmts.delete_chunks,
            conn,
            "DELETE FROM chunks WHERE path = ?1 RETURNING content_hash",
        )?
        .query_map([path], |row| row.get::<_, ContentHash>(0))?
        .collect::<Result<Vec<_>, _>>()?;
        cached_stmt(
            &mut stmts.delete_file,
            conn,
            "DELETE FROM files WHERE path = ?1",
        )?
        .execute([path])?;
        removed
    } else {
        Vec::new()
    };
    if in_unchunkable {
        cached_stmt(
            &mut stmts.delete_unchunkable,
            conn,
            "DELETE FROM unchunkable WHERE path = ?1",
        )?
        .execute([path])?;
    }
    Ok(removed)
}

/// SQLite integers are signed 64-bit; a wider value is a rejected change, not
/// a truncation.
fn i64_of(value: u64) -> Result<i64, Error> {
    i64::try_from(value).map_err(|_| Error::IntRange(i128::from(value)))
}

/// Lower-case ASCII file extension of `path` without a leading `.`, or `""`
/// when the file name has no extension. Matches
/// [`crate::chunk::Language::of_path`].
fn path_ext(path: &str) -> String {
    Path::new(path)
        .extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default()
}

/// Returns `(deleted rows' content hashes, chunk rows added)`.
fn replace<'conn>(
    conn: &'conn Connection,
    stmts: &mut IndexStmts<'conn>,
    state: &FileState,
    chunks: &[ChunkRecord],
) -> Result<(Vec<ContentHash>, u64), Error> {
    let removed = remove(conn, stmts, &state.path)?;
    let ext = path_ext(&state.path);
    cached_stmt(
        &mut stmts.insert_file,
        conn,
        "INSERT INTO files (path, size, mtime_ns, inode, content_hash) \
         VALUES (?1, ?2, ?3, ?4, ?5)",
    )?
    .execute(params![
        state.path,
        i64_of(state.size)?,
        state.mtime_ns,
        i64_of(state.inode)?,
        state.content_hash,
    ])?;
    let chunk_stmt = cached_stmt(
        &mut stmts.insert_chunk,
        conn,
        "INSERT INTO chunks (path, ext, start_line, end_line, title, kind, content_hash) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
    )?;
    let member_stmt = cached_stmt(
        &mut stmts.insert_member,
        conn,
        "INSERT INTO chunk_members (chunk_id, ord, start_byte, end_byte, kind, cut, symbol) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
    )?;
    let fts_stmt = cached_stmt(
        &mut stmts.insert_fts,
        conn,
        "INSERT INTO fts (rowid, title, body) VALUES (?1, ?2, ?3)",
    )?;
    for chunk in chunks {
        chunk_stmt.execute(params![
            state.path,
            ext,
            *chunk.lines.start(),
            *chunk.lines.end(),
            chunk.title,
            chunk.kind,
            chunk.content_hash,
        ])?;
        let chunk_id = conn.last_insert_rowid();
        for (ord, member) in chunk.members.iter().enumerate() {
            let ord = i64::try_from(ord).map_err(|_| Error::IntRange(ord as i128))?;
            let start = i64_of(member.bytes.start)?;
            let end = i64_of(member.bytes.end)?;
            member_stmt.execute(params![
                chunk_id,
                ord,
                start,
                end,
                member.kind,
                i64_of(member.cut)?,
                member.symbol,
            ])?;
        }
        fts_stmt.execute(params![chunk_id, chunk.title, chunk.fts_body])?;
    }
    Ok((removed, chunks.len() as u64))
}

fn chunks_by_hash<'conn>(
    conn: &'conn Connection,
    stmts: &mut IndexStmts<'conn>,
    hashes: &[ContentHash],
) -> Result<Vec<StoredChunk>, Error> {
    if hashes.is_empty() {
        return Ok(Vec::new());
    }
    let hashes_param = hashes_json(hashes);
    let _read = conn.unchecked_transaction()?;
    let mut first_by_hash: HashMap<ContentHash, (i64, String, String, u32, u32)> =
        HashMap::with_capacity(hashes.len());
    {
        let chunk_stmt = cached_stmt(
            &mut stmts.chunks_by_hash,
            conn,
            "SELECT id, path, title, start_line, end_line, content_hash FROM chunks \
             WHERE content_hash IN (SELECT unhex(value) FROM json_each(?1)) ORDER BY id",
        )?;
        let mut rows = chunk_stmt.query([hashes_param.as_str()])?;
        while let Some(row) = rows.next()? {
            let hash: ContentHash = row.get(5)?;
            if first_by_hash.contains_key(&hash) {
                continue;
            }
            first_by_hash.insert(
                hash,
                (
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                ),
            );
        }
    }
    if first_by_hash.is_empty() {
        return Ok(Vec::new());
    }
    let mut members_by_chunk =
        stored_members_batch(conn, stmts, first_by_hash.values().map(|r| r.0))?;
    let mut counts: HashMap<ContentHash, usize> = HashMap::with_capacity(hashes.len());
    for &hash in hashes {
        *counts.entry(hash).or_default() += 1;
    }
    let mut out = Vec::with_capacity(hashes.len());
    for &hash in hashes {
        let Some(remaining) = counts.get_mut(&hash) else {
            continue;
        };
        *remaining -= 1;
        let Some((id, path, title, start, end)) = (if *remaining == 0 {
            first_by_hash.remove(&hash)
        } else {
            first_by_hash.get(&hash).cloned()
        }) else {
            continue;
        };
        let members = if *remaining == 0 {
            members_by_chunk.remove(&id).unwrap_or_default()
        } else {
            members_by_chunk.get(&id).cloned().unwrap_or_default()
        };
        out.push(StoredChunk {
            path,
            title,
            lines: start..=end,
            members,
            content_hash: hash,
        });
    }
    Ok(out)
}

/// The members of every chunk id in `ids`, grouped by chunk id in `ord` order.
fn stored_members_batch<'conn>(
    conn: &'conn Connection,
    stmts: &mut IndexStmts<'conn>,
    ids: impl IntoIterator<Item = i64>,
) -> Result<HashMap<i64, Vec<StoredMember>>, Error> {
    let ids_param = ids_json(ids);
    let stmt = cached_stmt(
        &mut stmts.stored_members_batch,
        conn,
        "SELECT start_byte, end_byte, kind, cut, chunk_id FROM chunk_members \
         WHERE chunk_id IN (SELECT value FROM json_each(?1)) ORDER BY chunk_id, ord",
    )?;
    let mut by_chunk: HashMap<i64, Vec<StoredMember>> = HashMap::new();
    let mut rows = stmt.query([ids_param.as_str()])?;
    while let Some(row) = rows.next()? {
        let start = row.get::<_, i64>(0)?;
        let end = row.get::<_, i64>(1)?;
        let kind = StoredMemberKind::from_columns(&row.get::<_, String>(2)?, row.get(3)?)?;
        let chunk_id: i64 = row.get(4)?;
        by_chunk.entry(chunk_id).or_default().push(StoredMember {
            bytes: u64::try_from(start)
                .map_err(|_| rusqlite::Error::IntegralValueOutOfRange(0, start))?
                ..u64::try_from(end)
                    .map_err(|_| rusqlite::Error::IntegralValueOutOfRange(1, end))?,
            kind,
        });
    }
    Ok(by_chunk)
}

fn chunks_in<'conn>(
    conn: &'conn Connection,
    stmts: &mut IndexStmts<'conn>,
    paths: &[String],
) -> Result<Vec<StoredChunk>, Error> {
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    type PathChunkRow = (i64, String, u32, u32, ContentHash);
    let paths_param = serde_json::to_string(paths).expect("strings serialize");
    let _read = conn.unchecked_transaction()?;
    let mut by_path: HashMap<String, Vec<PathChunkRow>> = HashMap::with_capacity(paths.len());
    let mut chunk_ids = Vec::new();
    {
        let chunk_stmt = cached_stmt(
            &mut stmts.chunks_in,
            conn,
            "SELECT id, path, title, start_line, end_line, content_hash FROM chunks \
             WHERE path IN (SELECT value FROM json_each(?1)) ORDER BY id",
        )?;
        let mut rows = chunk_stmt.query([paths_param.as_str()])?;
        while let Some(row) = rows.next()? {
            let id: i64 = row.get(0)?;
            let path: String = row.get(1)?;
            chunk_ids.push(id);
            by_path.entry(path).or_default().push((
                id,
                row.get(2)?,
                row.get(3)?,
                row.get(4)?,
                row.get(5)?,
            ));
        }
    }
    if chunk_ids.is_empty() {
        return Ok(Vec::new());
    }
    let mut members_by_chunk = stored_members_batch(conn, stmts, chunk_ids)?;
    let mut counts: HashMap<&str, usize> = HashMap::with_capacity(paths.len());
    for path in paths {
        *counts.entry(path.as_str()).or_default() += 1;
    }
    let mut out = Vec::new();
    for path in paths {
        let Some(remaining) = counts.get_mut(path.as_str()) else {
            continue;
        };
        *remaining -= 1;
        let rows = if *remaining == 0 {
            by_path.remove(path.as_str())
        } else {
            by_path.get(path.as_str()).cloned()
        };
        let Some(rows) = rows else {
            continue;
        };
        for (id, title, start, end, content_hash) in rows {
            let members = if *remaining == 0 {
                members_by_chunk.remove(&id).unwrap_or_default()
            } else {
                members_by_chunk.get(&id).cloned().unwrap_or_default()
            };
            out.push(StoredChunk {
                path: path.clone(),
                title,
                lines: start..=end,
                members,
                content_hash,
            });
        }
    }
    Ok(out)
}

fn chunk_hashes<'conn>(
    conn: &'conn Connection,
    stmts: &mut IndexStmts<'conn>,
) -> Result<Vec<ContentHash>, Error> {
    let stmt = cached_stmt(
        &mut stmts.chunk_hashes,
        conn,
        "SELECT content_hash FROM chunks ORDER BY id",
    )?;
    let rows = stmt
        .query_map([], |row| row.get(0))?
        .collect::<Result<_, _>>()?;
    Ok(rows)
}

fn row_hashes<'conn>(
    conn: &'conn Connection,
    stmts: &mut IndexStmts<'conn>,
) -> Result<Vec<RowHash>, Error> {
    let stmt = cached_stmt(
        &mut stmts.row_hashes,
        conn,
        "SELECT path, content_hash, kind = ?1 FROM chunks ORDER BY id",
    )?;
    let rows = stmt
        .query_map([query::DOC_KIND], |row| {
            let docs: bool = row.get(2)?;
            Ok(RowHash {
                path: row.get(0)?,
                content_hash: row.get(1)?,
                side: if docs { Side::Docs } else { Side::Code },
            })
        })?
        .collect::<Result<_, _>>()?;
    Ok(rows)
}

/// Reads the five fingerprint columns starting at column 0.
pub(super) fn file_state(row: &rusqlite::Row<'_>) -> rusqlite::Result<FileState> {
    let size = row.get::<_, i64>(1)?;
    let inode = row.get::<_, i64>(3)?;
    Ok(FileState {
        path: row.get(0)?,
        size: u64::try_from(size).map_err(|_| rusqlite::Error::IntegralValueOutOfRange(1, size))?,
        mtime_ns: row.get(2)?,
        inode: u64::try_from(inode)
            .map_err(|_| rusqlite::Error::IntegralValueOutOfRange(3, inode))?,
        content_hash: row.get(4)?,
    })
}

fn file_states<'conn>(
    conn: &'conn Connection,
    stmts: &mut IndexStmts<'conn>,
) -> Result<Vec<FileState>, Error> {
    let stmt = cached_stmt(
        &mut stmts.file_states,
        conn,
        "SELECT path, size, mtime_ns, inode, content_hash FROM files",
    )?;
    let states = stmt.query_map([], file_state)?.collect::<Result<_, _>>()?;
    Ok(states)
}

fn unchunkables<'conn>(
    conn: &'conn Connection,
    stmts: &mut IndexStmts<'conn>,
) -> Result<Vec<Unchunkable>, Error> {
    let stmt = cached_stmt(
        &mut stmts.unchunkables,
        conn,
        "SELECT path, size, mtime_ns, inode, content_hash, reason FROM unchunkable \
         ORDER BY path",
    )?;
    let records = stmt
        .query_map([], |row| {
            Ok(Unchunkable {
                state: file_state(row)?,
                reason: row.get(5)?,
            })
        })?
        .collect::<Result<_, _>>()?;
    Ok(records)
}

#[cfg(all(test, feature = "lang-rust"))]
#[path = "bm25_tests.rs"]
mod bm25_tests;
