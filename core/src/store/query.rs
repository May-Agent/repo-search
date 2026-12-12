//! Read queries over the index that retrieval needs: BM25 candidates, chunks
//! of a content hash, and chunk rows with their members.

use std::collections::HashMap;
use std::ops::{Range, RangeInclusive};

use rusqlite::{Connection, Statement, named_params};

use crate::chunk::ChunkKind;

use super::index::file_state;
use super::{ContentHash, Error, FileState, StoredMemberKind, cached_stmt, hashes_json, ids_json};

/// The kind string of a documentation chunk: the one chunker kind the store
/// itself gives meaning to. It is the one source of the `doc` string; SQL
/// receives it as a bound parameter, never as a literal.
pub(super) const DOC_KIND: &str = match ChunkKind::Doc.static_name() {
    Some(name) => name,
    None => panic!("ChunkKind::Doc has a static name"),
};

/// The two result lists: each is searched, fused and ranked on its own.
///
/// A chunk is on the docs side exactly when its kind is [`ChunkKind::Doc`];
/// module docs (`docs`) and configuration chunks are code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Side {
    /// Source code (and configuration).
    Code,
    /// Documentation sections.
    Docs,
}

impl Side {
    /// The side a chunk of `kind` belongs to.
    #[must_use]
    pub fn of_kind(kind: &str) -> Self {
        if kind == DOC_KIND {
            Self::Docs
        } else {
            Self::Code
        }
    }
}

/// A chunk's row id in the index it was read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ChunkId(pub i64);

/// Restricts a chunk query to one side and to the user's filters. The path
/// set is resolved by the caller (globs are matched outside SQLite); file
/// extensions, kinds and the symbol glob are matched in SQL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkFilter {
    /// Which list the chunks belong to.
    pub side: Side,
    /// When set, only chunks of exactly these worktree-relative paths.
    pub paths: Option<Vec<String>>,
    /// When non-empty, only chunks in files with one of these extensions:
    /// what the `--lang` filters select, matched by SQLite `LIKE` on the path
    /// (ASCII case-insensitive, as [`Language::of_path`](crate::chunk::Language::of_path)).
    pub extensions: Vec<&'static str>,
    /// When non-empty, only chunks whose kind, or one of whose members' kinds,
    /// is listed.
    pub kinds: Vec<String>,
    /// When set, only chunks with a member whose symbol path matches this
    /// SQLite `GLOB`.
    pub symbol: Option<String>,
}

impl ChunkFilter {
    /// Whether the filter admits every chunk of its side: no path set,
    /// extension list, kinds or symbol restricts it, so a side-specific index
    /// needs no mask.
    #[must_use]
    pub fn is_unrestricted(&self) -> bool {
        self.paths.is_none()
            && self.extensions.is_empty()
            && self.kinds.is_empty()
            && self.symbol.is_none()
    }
}

/// A filter's SQL parameters: JSON arrays that `json_each` expands.
pub(super) struct FilterParams {
    docs: bool,
    doc_kind: &'static str,
    paths: Option<String>,
    extensions: Option<String>,
    kinds: Option<String>,
    symbol: Option<String>,
}

/// Per-side cache of serialized [`FilterParams`] owned by the index actor so
/// `bm25`, `hashes_matching` and `by_hashes` during one search serialize a
/// filter's JSON arrays once instead of three times.
#[derive(Default)]
pub(super) struct FilterCache {
    slots: [Option<(ChunkFilter, FilterParams)>; 2],
}

impl FilterCache {
    pub(super) fn params(&mut self, filter: &ChunkFilter) -> &FilterParams {
        let slot = &mut self.slots[filter.side as usize];
        let hit = slot.as_ref().is_some_and(|(cached, _)| cached == filter);
        if !hit {
            *slot = Some((filter.clone(), filter.params()));
        }
        &slot.as_ref().expect("populated above").1
    }
}

impl ChunkFilter {
    pub(super) fn params(&self) -> FilterParams {
        fn json<T: serde::Serialize + ?Sized>(v: &T) -> String {
            serde_json::to_string(v).expect("strings serialize")
        }
        FilterParams {
            docs: self.side == Side::Docs,
            doc_kind: DOC_KIND,
            paths: self.paths.as_deref().map(json),
            extensions: (!self.extensions.is_empty()).then(|| json(&self.extensions)),
            kinds: (!self.kinds.is_empty()).then(|| json(self.kinds.as_slice())),
            symbol: self.symbol.clone(),
        }
    }
}

/// One member of a stored chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemberRow {
    /// Byte range in the file.
    pub bytes: Range<u64>,
    /// The member's syntactic kind.
    pub kind: String,
    /// How the member's slice becomes text when the chunk's text is rebuilt.
    pub emit: StoredMemberKind,
    /// The member's symbol path; empty when it has none.
    pub symbol: String,
}

/// A stored chunk with everything needed to rebuild its text from the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkRow {
    /// The row id.
    pub id: ChunkId,
    /// Worktree-relative path.
    pub path: String,
    /// The chunk title.
    pub title: String,
    /// The chunk kind.
    pub kind: String,
    /// 1-based inclusive line range.
    pub lines: RangeInclusive<u32>,
    /// The vector cache key.
    pub content_hash: ContentHash,
    /// The members, in order.
    pub members: Vec<MemberRow>,
    /// The file as it was when this row was cut from it: the row describes
    /// the file's current content only while the file still has these
    /// bytes.
    pub file: FileState,
}

/// Lazily prepared statements for retrieval queries, kept alive for the
/// lifetime of the index actor's connection.
#[derive(Default)]
pub(super) struct QueryStmts<'conn> {
    bm25: Option<Statement<'conn>>,
    by_hashes: Option<Statement<'conn>>,
    chunks: Option<Statement<'conn>>,
    chunk_members: Option<Statement<'conn>>,
    hashes_matching: Option<Statement<'conn>>,
    matching: Option<Statement<'conn>>,
    kinds: Option<Statement<'conn>>,
}

/// BM25 order, best first, of the chunks matching the FTS5 `query`.
pub(super) fn bm25<'conn>(
    conn: &'conn Connection,
    stmts: &mut QueryStmts<'conn>,
    query: &str,
    params: &FilterParams,
    limit: u32,
) -> Result<Vec<ChunkId>, Error> {
    Ok(bm25_scored_with_params(conn, stmts, query, params, limit)?
        .into_iter()
        .map(|(id, _)| id)
        .collect())
}

/// [`bm25`] with each chunk's built-in `bm25()` score: negative, lower is better.
#[cfg(all(test, feature = "lang-rust"))]
pub(super) fn bm25_scored(
    conn: &Connection,
    query: &str,
    filter: &ChunkFilter,
    limit: u32,
) -> Result<Vec<(ChunkId, f64)>, Error> {
    let mut stmts = QueryStmts::default();
    bm25_scored_with_params(conn, &mut stmts, query, &filter.params(), limit)
}

fn bm25_scored_with_params<'conn>(
    conn: &'conn Connection,
    stmts: &mut QueryStmts<'conn>,
    query: &str,
    p: &FilterParams,
    limit: u32,
) -> Result<Vec<(ChunkId, f64)>, Error> {
    let stmt = cached_stmt(
        &mut stmts.bm25,
        conn,
        concat!(
            include_str!("bm25_head.sql"),
            include_str!("filter.sql"),
            include_str!("bm25_tail.sql"),
        ),
    )?;
    let ids = stmt
        .query_map(
            named_params! {
                ":query": query, ":limit": limit, ":docs": p.docs, ":doc_kind": p.doc_kind,
                ":paths": p.paths, ":extensions": p.extensions, ":kinds": p.kinds,
                ":symbol": p.symbol,
            },
            |row| Ok((ChunkId(row.get(0)?), row.get(1)?)),
        )?
        .collect::<Result<_, _>>()?;
    Ok(ids)
}

/// For each hash in order, the ids of the chunks holding it that pass
/// `filter`; a hash this index does not hold, or the filter rejects, yields
/// an empty list.
pub(super) fn by_hashes<'conn>(
    conn: &'conn Connection,
    stmts: &mut QueryStmts<'conn>,
    hashes: &[ContentHash],
    p: &FilterParams,
) -> Result<Vec<Vec<ChunkId>>, Error> {
    if hashes.is_empty() {
        return Ok(Vec::new());
    }
    let hashes_param = hashes_json(hashes);
    let stmt = cached_stmt(
        &mut stmts.by_hashes,
        conn,
        concat!(
            include_str!("by_hash_head.sql"),
            include_str!("filter.sql"),
            include_str!("by_hash_tail.sql"),
        ),
    )?;
    let mut grouped: HashMap<ContentHash, Vec<ChunkId>> = HashMap::with_capacity(hashes.len());
    let mut rows = stmt.query(named_params! {
        ":hashes": hashes_param, ":docs": p.docs, ":doc_kind": p.doc_kind,
        ":paths": p.paths, ":extensions": p.extensions, ":kinds": p.kinds,
        ":symbol": p.symbol,
    })?;
    while let Some(row) = rows.next()? {
        let hash: ContentHash = row.get(0)?;
        let id = ChunkId(row.get(1)?);
        grouped.entry(hash).or_default().push(id);
    }
    Ok(hashes
        .iter()
        .map(|hash| grouped.get(hash).cloned().unwrap_or_default())
        .collect())
}

/// The rows of `ids`, in the order given; an id the index does not hold is
/// absent.
#[cfg(all(test, feature = "lang-rust"))]
pub(super) fn chunks(conn: &Connection, ids: &[ChunkId]) -> Result<Vec<ChunkRow>, Error> {
    let mut stmts = QueryStmts::default();
    chunks_with(conn, &mut stmts, ids)
}

/// The rows of `ids`, in the order given; an id the index does not hold is
/// absent.
pub(super) fn chunks_with<'conn>(
    conn: &'conn Connection,
    stmts: &mut QueryStmts<'conn>,
    ids: &[ChunkId],
) -> Result<Vec<ChunkRow>, Error> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let ids_param = ids_json(ids.iter().map(|id| id.0));
    // One read transaction: each row, its members and its file's state are
    // read from the same commit.
    let _read = conn.unchecked_transaction()?;
    let mut rows_by_id: HashMap<ChunkId, ChunkRow> = HashMap::with_capacity(ids.len());
    {
        let chunk_stmt = cached_stmt(
            &mut stmts.chunks,
            conn,
            "SELECT f.path, f.size, f.mtime_ns, f.inode, f.content_hash, \
                    c.title, c.kind, c.start_line, c.end_line, c.content_hash, c.id \
             FROM chunks c JOIN files f ON f.path = c.path \
             WHERE c.id IN (SELECT value FROM json_each(?1))",
        )?;
        let mut rows = chunk_stmt.query([ids_param.as_str()])?;
        while let Some(row) = rows.next()? {
            let file = file_state(row)?;
            let id = ChunkId(row.get(10)?);
            rows_by_id.insert(
                id,
                ChunkRow {
                    id,
                    path: file.path.clone(),
                    title: row.get(5)?,
                    kind: row.get(6)?,
                    lines: row.get(7)?..=row.get(8)?,
                    content_hash: row.get(9)?,
                    members: Vec::new(),
                    file,
                },
            );
        }
    }
    if rows_by_id.is_empty() {
        return Ok(Vec::new());
    }
    {
        let member_stmt = cached_stmt(
            &mut stmts.chunk_members,
            conn,
            "SELECT start_byte, end_byte, kind, cut, symbol, chunk_id FROM chunk_members \
             WHERE chunk_id IN (SELECT value FROM json_each(?1)) ORDER BY chunk_id, ord",
        )?;
        let mut rows = member_stmt.query([ids_param.as_str()])?;
        while let Some(m) = rows.next()? {
            let chunk_id = ChunkId(m.get(5)?);
            let Some(chunk) = rows_by_id.get_mut(&chunk_id) else {
                continue;
            };
            let start: i64 = m.get(0)?;
            let end: i64 = m.get(1)?;
            let kind: String = m.get(2)?;
            let emit = StoredMemberKind::from_columns(&kind, m.get(3)?)?;
            chunk.members.push(MemberRow {
                bytes: u64::try_from(start)
                    .map_err(|_| rusqlite::Error::IntegralValueOutOfRange(0, start))?
                    ..u64::try_from(end)
                        .map_err(|_| rusqlite::Error::IntegralValueOutOfRange(1, end))?,
                kind,
                emit,
                symbol: m.get(4)?,
            });
        }
    }
    let mut out = Vec::with_capacity(ids.len());
    // Most callers pass distinct ids; move without cloning when possible, and
    // preserve duplicates if an id appears more than once.
    let mut counts: HashMap<ChunkId, usize> = HashMap::with_capacity(ids.len());
    for &id in ids {
        *counts.entry(id).or_default() += 1;
    }
    for &id in ids {
        let Some(remaining) = counts.get_mut(&id) else {
            continue;
        };
        *remaining -= 1;
        let row = if *remaining == 0 {
            rows_by_id.remove(&id)
        } else {
            rows_by_id.get(&id).cloned()
        };
        if let Some(row) = row {
            out.push(row);
        }
    }
    Ok(out)
}

/// The distinct content hashes of the chunks passing `filter`: the rows a
/// vector scan may return.
pub(super) fn hashes_matching<'conn>(
    conn: &'conn Connection,
    stmts: &mut QueryStmts<'conn>,
    p: &FilterParams,
) -> Result<Vec<ContentHash>, Error> {
    let stmt = cached_stmt(
        &mut stmts.hashes_matching,
        conn,
        concat!(include_str!("hashes_head.sql"), include_str!("filter.sql")),
    )?;
    let hashes = stmt
        .query_map(
            named_params! {
                ":docs": p.docs, ":doc_kind": p.doc_kind, ":paths": p.paths,
                ":extensions": p.extensions, ":kinds": p.kinds, ":symbol": p.symbol,
            },
            |row| row.get(0),
        )?
        .collect::<Result<_, _>>()?;
    Ok(hashes)
}

/// The members of `ids` whose chunk text matches the FTS5 expression `query`,
/// in id order.
pub(super) fn matching<'conn>(
    conn: &'conn Connection,
    stmts: &mut QueryStmts<'conn>,
    query: &str,
    ids: &[ChunkId],
) -> Result<Vec<ChunkId>, Error> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let ids_param = ids_json(ids.iter().map(|id| id.0));
    let stmt = cached_stmt(&mut stmts.matching, conn, include_str!("matching.sql"))?;
    let found = stmt
        .query_map(
            named_params! { ":query": query, ":ids": ids_param },
            |row| row.get(0).map(ChunkId),
        )?
        .collect::<Result<_, _>>()?;
    Ok(found)
}

/// Every distinct kind the index holds, chunk kinds and member kinds alike.
pub(super) fn kinds<'conn>(
    conn: &'conn Connection,
    stmts: &mut QueryStmts<'conn>,
) -> Result<Vec<String>, Error> {
    let stmt = cached_stmt(
        &mut stmts.kinds,
        conn,
        "SELECT kind FROM chunks UNION SELECT kind FROM chunk_members ORDER BY kind",
    )?;
    let kinds = stmt
        .query_map([], |row| row.get(0))?
        .collect::<Result<_, _>>()?;
    Ok(kinds)
}
