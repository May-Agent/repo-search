//! Plain records the store persists, plus the hashing and FTS-body helpers
//! that derive some of their fields.

use std::ops::{Range, RangeInclusive};

use rusqlite::types::{FromSql, FromSqlError, FromSqlResult, ToSql, ToSqlOutput, ValueRef};

/// A 32-byte BLAKE3 digest identifying file or chunk content.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContentHash(blake3::Hash);

impl ContentHash {
    /// Hashes a whole file's bytes.
    #[must_use]
    pub fn of_file(bytes: &[u8]) -> Self {
        Self(blake3::hash(bytes))
    }

    /// Hashes a chunk under its title: `title`, a `0x00` separator, then
    /// `text` — so a chunk whose title changes is re-embedded.
    #[must_use]
    pub fn of_chunk(title: &str, text: &str) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(title.as_bytes());
        hasher.update(&[0x00]);
        hasher.update(text.as_bytes());
        Self(hasher.finalize())
    }

    /// The raw 32 digest bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; 32] {
        self.0.as_bytes()
    }
}

impl PartialOrd for ContentHash {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Digest-byte order, as SQLite's blob collation gives `content_hash`.
impl Ord for ContentHash {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.as_bytes().cmp(other.as_bytes())
    }
}

impl std::fmt::Debug for ContentHash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ContentHash({self})")
    }
}

impl std::fmt::Display for ContentHash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0.to_hex())
    }
}

impl ToSql for ContentHash {
    fn to_sql(&self) -> rusqlite::Result<ToSqlOutput<'_>> {
        Ok(ToSqlOutput::Borrowed(ValueRef::Blob(self.as_bytes())))
    }
}

impl FromSql for ContentHash {
    fn column_result(value: ValueRef<'_>) -> FromSqlResult<Self> {
        let blob = value.as_blob()?;
        let bytes: [u8; 32] = blob.try_into().map_err(|_| FromSqlError::InvalidBlobSize {
            expected_size: 32,
            blob_size: blob.len(),
        })?;
        Ok(Self(blake3::Hash::from(bytes)))
    }
}

/// Why a file could not be chunked, decided by its content alone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnchunkableReason {
    /// The file's content is not valid UTF-8.
    NotUtf8,
    /// A configuration file that does not parse; carries the parser's error.
    Malformed(String),
}

impl UnchunkableReason {
    const NOT_UTF8: &'static str = "not_utf8";
    const MALFORMED: &'static str = "malformed:";
}

impl ToSql for UnchunkableReason {
    fn to_sql(&self) -> rusqlite::Result<ToSqlOutput<'_>> {
        Ok(ToSqlOutput::Owned(
            match self {
                Self::NotUtf8 => Self::NOT_UTF8.to_owned(),
                Self::Malformed(error) => format!("{}{error}", Self::MALFORMED),
            }
            .into(),
        ))
    }
}

impl FromSql for UnchunkableReason {
    fn column_result(value: ValueRef<'_>) -> FromSqlResult<Self> {
        let text = value.as_str()?;
        if text == Self::NOT_UTF8 {
            Ok(Self::NotUtf8)
        } else if let Some(error) = text.strip_prefix(Self::MALFORMED) {
            Ok(Self::Malformed(error.to_owned()))
        } else {
            Err(FromSqlError::InvalidType)
        }
    }
}

/// A file recorded as unchunkable: its fingerprint, like [`FileState`], and
/// why it failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unchunkable {
    /// The file's fingerprint.
    pub state: FileState,
    /// Why chunking failed.
    pub reason: UnchunkableReason,
}

/// One indexed file's stat fingerprint, what reconcile diffs the walk against.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileState {
    /// Worktree-relative path, `/`-separated.
    pub path: String,
    /// File size in bytes.
    pub size: u64,
    /// Modification time in nanoseconds.
    pub mtime_ns: i64,
    /// Inode number.
    pub inode: u64,
    /// BLAKE3 of the file's bytes.
    pub content_hash: ContentHash,
}

impl FileState {
    /// Whether `meta`, the file's stat now, is the fingerprint recorded:
    /// reconcile takes such a file as unchanged without reading it.
    #[must_use]
    pub fn stat_matches(&self, meta: &std::fs::Metadata) -> bool {
        use std::os::unix::fs::MetadataExt;
        meta.len() == self.size && meta.ino() == self.inode && mtime_ns(meta) == Some(self.mtime_ns)
    }
}

/// `meta`'s modification time in nanoseconds since the epoch; `None` when
/// it does not fit in 64 bits.
pub(crate) fn mtime_ns(meta: &std::fs::Metadata) -> Option<i64> {
    use std::os::unix::fs::MetadataExt;
    meta.mtime()
        .checked_mul(1_000_000_000)
        .and_then(|ns| ns.checked_add(meta.mtime_nsec()))
}

/// A chunk of a file: one or more byte ranges under one title.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkRecord {
    /// 1-based line range, inclusive.
    pub lines: RangeInclusive<u32>,
    /// The chunk's title, e.g. `path › impl Environment › fn insert`.
    pub title: String,
    /// The chunk's syntactic kind.
    pub kind: String,
    /// One entry per packed item; a plain chunk has one member.
    pub members: Vec<MemberRecord>,
    /// BLAKE3 of `of_chunk(title, text)`; the vector cache's key.
    pub content_hash: ContentHash,
    /// What FTS indexes, built by [`fts_body`]; the chunk text itself is never
    /// stored.
    pub fts_body: String,
}

/// One byte range of a chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemberRecord {
    /// Byte range in the file.
    pub bytes: Range<u64>,
    /// The item's syntactic kind, for `--kind` filtering.
    pub kind: String,
    /// For a signature member: the characters of the collapsed signature
    /// its emitted prefix carries; meaningless and 0 for other kinds.
    pub cut: u64,
    /// The item's symbol path, for `--symbol` filtering.
    pub symbol: String,
}

/// The FTS body of a chunk: its text, a newline, then its camelCase-split
/// identifiers — so `HTTPServer` also matches `http` and `server`.
#[must_use]
pub fn fts_body(text: &str) -> String {
    let mut body = String::with_capacity(text.len() + 32);
    body.push_str(text);
    body.push('\n');
    push_split_identifiers(text, &mut body);
    body
}

/// `ComputedSignal` -> `Computed Signal`, as the evaluation's
/// `split_identifiers` does: every `[A-Za-z][A-Za-z0-9]+` word that contains a
/// camel boundary, with a space inserted at each boundary of
/// `(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])`, joined by spaces.
/// Implemented over bytes; the rule is ASCII-only.
#[must_use]
pub fn split_identifiers(text: &str) -> String {
    let mut out = String::new();
    push_split_identifiers(text, &mut out);
    out
}

/// Appends [`split_identifiers`]'s output for `text` directly to `out`.
fn push_split_identifiers(text: &str, out: &mut String) {
    let bytes = text.as_bytes();
    let mut wrote = false;
    let mut i = 0;
    while i < bytes.len() {
        if !bytes[i].is_ascii_alphabetic() {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
            i += 1;
        }
        let word = &bytes[start..i];
        if word.len() < 2 || !(1..word.len()).any(|j| is_boundary(word, j)) {
            continue;
        }
        if wrote {
            out.push(' ');
        }
        wrote = true;
        // Every byte in `word` is ASCII alphanumeric, so all offsets inside it
        // are valid UTF-8 boundaries.
        let word_str = &text[start..i];
        let mut piece = 0;
        for j in 1..word.len() {
            if is_boundary(word, j) {
                out.push_str(&word_str[piece..j]);
                out.push(' ');
                piece = j;
            }
        }
        out.push_str(&word_str[piece..]);
    }
}

/// Whether a camel boundary sits between `word[j - 1]` and `word[j]`: a
/// lowercase or digit followed by an uppercase, or an uppercase followed by an
/// uppercase that a lowercase follows (the last capital of an acronym).
fn is_boundary(word: &[u8], j: usize) -> bool {
    let prev = word[j - 1];
    let cur = word[j];
    ((prev.is_ascii_lowercase() || prev.is_ascii_digit()) && cur.is_ascii_uppercase())
        || (prev.is_ascii_uppercase()
            && cur.is_ascii_uppercase()
            && word.get(j + 1).is_some_and(u8::is_ascii_lowercase))
}
