//! The wire types of the embedding server's OpenAI-compatible API
//! (`POST /v1/embeddings`, `GET /v1/models`), the internal pre-tokenized
//! binary transport (`POST /internal/embeddings`), the RFC 9218 `Priority`
//! request header and the `Server-Timing` response header.

use std::fmt;
use std::time::Duration;

use base64::Engine;
use serde::{Deserialize, Serialize};
use sfv::{
    BareItem, Decimal, Dictionary, FieldType, Item, List, ListEntry, Parameters, Parser, integer,
    key_ref, string_ref, token_ref,
};

/// The cap on the model load; past it the load fails fatally with the
/// stage it stopped in. It lives with the wire types because it is part
/// of the daemon-server contract: the daemon derives its own link bound
/// from it, whichever platform the daemon runs on.
pub const LOAD_BOUND: Duration = Duration::from_secs(300);

/// `POST /v1/embeddings`. Non-standard body fields are rejected.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingRequest {
    /// The model id to embed with; anything but [`crate::model::MODEL_ID`]
    /// is a `model_not_found` 404.
    pub model: String,
    /// One string or an array of strings; token arrays fail to parse.
    pub input: Input,
    /// Matryoshka-truncated output width; only the model's widths are
    /// valid. `None` is the full width.
    #[serde(default)]
    pub dimensions: Option<u32>,
    /// `float` (the default) or `base64`.
    #[serde(default)]
    pub encoding_format: Option<EncodingFormat>,
    /// Standard field; accepted and ignored.
    #[serde(default)]
    pub user: Option<String>,
}

/// The `input` field: a string or an array of strings.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Input {
    /// `input: "text"`.
    One(String),
    /// `input: ["text", ...]`.
    Many(Vec<String>),
}

/// The `encoding_format` field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EncodingFormat {
    /// A JSON array of f32.
    Float,
    /// A base64 string of little-endian f32 bytes.
    Base64,
}

/// `object: "list"` of `data`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingResponse {
    /// `"list"`.
    pub object: ListTag,
    /// One entry per input, in input order.
    pub data: Vec<Embedding>,
    /// The model id the vectors came from.
    pub model: String,
    /// Token usage of the request.
    pub usage: Usage,
}

/// `object: "list"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ListTag {
    /// `"list"`.
    #[serde(rename = "list")]
    List,
}

/// `GET /v1/models`: `object: "list"` of `data`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsResponse {
    /// `"list"`.
    pub object: ListTag,
    /// The models this server embeds.
    pub data: Vec<ModelEntry>,
}

/// `object: "model"` in the `GET /v1/models` list.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntry {
    /// The model's id.
    pub id: String,
    /// `"model"`.
    pub object: ModelTag,
    /// Creation time; always 0, the card has no epoch.
    pub created: u64,
    /// The owner, always `repo-search`.
    pub owned_by: String,
}

/// `object: "model"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelTag {
    /// `"model"`.
    #[serde(rename = "model")]
    Model,
}

/// One input's vector.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Embedding {
    /// `"embedding"`.
    pub object: EmbeddingTag,
    /// The input's 0-based position.
    pub index: u32,
    /// The vector, in the request's `encoding_format`.
    pub embedding: EmbeddingData,
}

/// `object: "embedding"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EmbeddingTag {
    /// `"embedding"`.
    #[serde(rename = "embedding")]
    Embedding,
}

/// The `embedding` field, in the request's `encoding_format`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingData {
    /// `float`: a JSON array of f32.
    Float(Vec<f32>),
    /// `base64`: little-endian f32 bytes.
    Base64(String),
}

/// `usage` on an embeddings response: `prompt_tokens` always equals
/// `total_tokens` — there is no completion.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Usage {
    /// Tokens the request's inputs encoded to, special tokens included.
    pub prompt_tokens: u32,
    /// The same count: the request produces no completion tokens.
    pub total_tokens: u32,
}

/// The standard error envelope: `{"error": {...}}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorBody {
    /// The error itself.
    pub error: ErrorDetail,
}

/// The `error` member.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorDetail {
    /// Human-readable failure, also the server's log line.
    pub message: String,
    /// `invalid_request_error` or `server_error`.
    pub r#type: String,
    /// The offending parameter, when one applies.
    pub param: Option<String>,
    /// A machine-readable code such as `context_length_exceeded`, when one
    /// applies.
    pub code: Option<String>,
}

/// `GET /status`: the server's own report — model state (with archive
/// download progress and load stage) and GPU state, in the shapes the
/// daemon's `status` already knows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StatusBody {
    /// The model's state.
    pub model: ModelStatus,
    /// The GPU embedding instance's state.
    pub gpu: GpuStatus,
}

/// How many single-input indexing requests a ready server wants in flight,
/// taken from each end of the remaining work ordered by token count: the
/// shortest items and the longest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Window {
    /// Requests for the shortest remaining items.
    pub short: u32,
    /// Requests for the longest remaining items.
    pub long: u32,
}

/// The model's state on `GET /status`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ModelStatus {
    /// `ensure` has not produced a directory yet.
    Absent,
    /// The archive is downloading.
    Downloading {
        /// Bytes received so far.
        received: u64,
        /// The server's declared length, when known.
        total: Option<u64>,
    },
    /// The archive is verified; the encoder and the ANE instance load.
    Loading {
        /// The `open_ane` pipeline stage.
        stage: LoadStage,
    },
    /// Ready to embed.
    Ready {
        /// The model id.
        id: String,
        /// The single-input indexing requests the server wants in flight
        /// to keep its devices fed.
        window: Window,
    },
    /// Download or load failed; a request retries.
    Failed {
        /// The failure's message.
        message: String,
    },
    /// The load failed fatally; the server is shutting down.
    Fatal {
        /// The failure's message.
        message: String,
    },
}

/// The model load's stage while `model.type` is `loading`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoadStage {
    /// Reading the tokenizer and the manifest.
    Encoder,
    /// Inside the compiled-model open.
    Open,
    /// The per-bucket warm-up embeds.
    WarmUp,
}

/// The GPU embedding instance's state — the daemon's `GpuStatus` shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum GpuStatus {
    /// No GPU instance exists.
    Absent {
        /// Why it cannot be created, when the check has run.
        blocked: Option<String>,
    },
    /// Being created (a multi-second cold start).
    Loading,
    /// Embedding normal-urgency work.
    Running,
}

/// An RFC 9218 `Priority` urgency: 0 is most urgent, 7 least.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Urgency(u8);

impl Urgency {
    /// The urgency a missing or invalid `Priority` header means.
    pub const DEFAULT: Self = Self(3);

    /// An urgency of `value`.
    ///
    /// # Panics
    ///
    /// When `value` exceeds 7.
    #[must_use]
    pub const fn new(value: u8) -> Self {
        assert!(value <= 7, "urgency is 0..=7");
        Self(value)
    }

    /// The urgency value, 0 to 7.
    #[must_use]
    pub fn get(self) -> u8 {
        self.0
    }

    /// Parses an RFC 9218 `Priority` dictionary header: the integer member
    /// `u` in `0..=7` is taken; `i`, unknown keys, non-integer values and
    /// out-of-range values are ignored. A missing or unparseable header
    /// means [`Urgency::DEFAULT`].
    #[must_use]
    pub fn from_header(header: Option<&str>) -> Self {
        let Some(header) = header else {
            return Self::DEFAULT;
        };
        let Ok(dictionary) = Parser::new(header).parse::<Dictionary>() else {
            return Self::DEFAULT;
        };
        let Some(ListEntry::Item(item)) = dictionary.get("u") else {
            return Self::DEFAULT;
        };
        match item.bare_item {
            BareItem::Integer(value) if (0..=7).contains(&i64::from(value)) => {
                Self(i64::from(value) as u8)
            }
            _ => Self::DEFAULT,
        }
    }

    /// `u=N`, for the daemon's requests, as a static header value.
    #[must_use]
    pub const fn as_header(self) -> &'static str {
        const HEADERS: [&str; 8] = ["u=0", "u=1", "u=2", "u=3", "u=4", "u=5", "u=6", "u=7"];
        HEADERS[self.0 as usize]
    }

    /// `u=N`, for the daemon's requests.
    #[must_use]
    pub fn to_header(self) -> String {
        self.as_header().to_owned()
    }
}

/// The `Server-Timing` metrics an embeddings response carries: how long its
/// items waited behind lower-urgency work and how many such items they
/// overtook. `wait` is a request's max over its items, `overtaken` the sum.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ServerTiming {
    /// The longest an item of the request spent queued behind
    /// lower-urgency work.
    pub wait: Duration,
    /// The lower-urgency items the request's items overtook, summed.
    pub overtaken: u64,
}

impl ServerTiming {
    /// `wait;dur=<ms>, overtaken;desc="<n>"` — `dur` in milliseconds, as
    /// Server-Timing requires. `wait` is quantized to whole microseconds:
    /// `dur` carries three decimal places.
    #[must_use]
    pub fn to_header(self) -> String {
        let micros =
            i64::try_from(self.wait.as_micros()).expect("a queue wait fits i64 microseconds");
        let mut dur = Parameters::new();
        dur.insert(
            key_ref("dur").to_owned(),
            Decimal::from_integer_scaled_1000(integer(micros)).into(),
        );
        let mut desc = Parameters::new();
        desc.insert(
            key_ref("desc").to_owned(),
            BareItem::String(string_ref(&self.overtaken.to_string()).to_owned()),
        );
        let list: List = vec![
            Item::with_params(token_ref("wait"), dur).into(),
            Item::with_params(token_ref("overtaken"), desc).into(),
        ];
        list.serialize().expect("a nonempty list serializes")
    }

    /// Parses a `Server-Timing` header: `wait`'s `dur` decimal in
    /// milliseconds and `overtaken`'s `desc` string integer. Unrecognized
    /// metrics, malformed parameters and an unparseable header are ignored;
    /// absent fields stay zero.
    #[must_use]
    pub fn from_header(header: &str) -> Self {
        let mut timing = Self::default();
        let Ok(list) = Parser::new(header).parse::<List>() else {
            return timing;
        };
        for entry in list {
            let ListEntry::Item(item) = entry else {
                continue;
            };
            let BareItem::Token(metric) = &item.bare_item else {
                continue;
            };
            match metric.as_str() {
                "wait" => {
                    if let Some(BareItem::Decimal(ms)) = item.params.get("dur") {
                        timing.wait = Duration::from_secs_f64(f64::from(*ms) / 1e3);
                    }
                }
                "overtaken" => match item.params.get("desc") {
                    Some(BareItem::String(desc)) => {
                        timing.overtaken = desc.as_str().parse().unwrap_or(0);
                    }
                    Some(BareItem::Integer(desc)) => {
                        timing.overtaken = u64::try_from(i64::from(*desc)).unwrap_or(0);
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        timing
    }
}

impl fmt::Display for ServerTiming {
    /// [`ServerTiming::to_header`].
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_header())
    }
}

/// A [`decode_vector`] failure.
#[derive(Debug, thiserror::Error)]
pub enum VectorError {
    /// The string is not valid base64.
    #[error("invalid base64: {0}")]
    Base64(#[from] base64::DecodeError),
    /// The decoded bytes do not hold whole f32s.
    #[error("base64 vector has {0} bytes, not a multiple of 4")]
    Length(usize),
}

/// The `base64` wire form of `vector`: its f32s as little-endian bytes.
#[must_use]
pub fn encode_vector(vector: &[f32]) -> String {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `f32` has no uninitialized padding bytes, `u8` has
        // alignment 1, and on little-endian targets the in-memory layout
        // matches the little-endian wire format.
        let bytes = unsafe {
            std::slice::from_raw_parts(vector.as_ptr().cast::<u8>(), std::mem::size_of_val(vector))
        };
        base64::engine::general_purpose::STANDARD.encode(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut bytes = Vec::with_capacity(vector.len() * 4);
        for f in vector {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
        base64::engine::general_purpose::STANDARD.encode(bytes)
    }
}

/// Decodes a `base64` vector.
///
/// # Errors
///
/// [`VectorError::Base64`] for malformed base64 and
/// [`VectorError::Length`] when the decoded bytes do not hold whole f32s.
pub fn decode_vector(text: &str) -> Result<Vec<f32>, VectorError> {
    let bytes = base64::engine::general_purpose::STANDARD.decode(text)?;
    if !bytes.len().is_multiple_of(4) {
        return Err(VectorError::Length(bytes.len()));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect())
}

/// Magic header for `POST /internal/embeddings` binary requests (version 1).
pub const BINARY_REQUEST_MAGIC: [u8; 4] = *b"RSE1";

/// Magic header for `POST /internal/embeddings` binary responses (version 1).
pub const BINARY_RESPONSE_MAGIC: [u8; 4] = *b"RSV1";

/// A failure encoding or decoding the binary `/internal/embeddings` protocol.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum BinaryError {
    /// The payload did not start with the expected magic header.
    #[error("invalid binary protocol magic")]
    InvalidMagic,
    /// The payload ended before all declared fields could be read.
    #[error("truncated binary payload")]
    Truncated,
    /// Unexpected bytes remained after the decoded message ended.
    #[error("trailing bytes in binary payload: {0} extra")]
    TrailingBytes(usize),
    /// The model id bytes were not valid UTF-8.
    #[error("invalid UTF-8 in model id")]
    InvalidUtf8,
    /// A length or element count overflowed the wire or host integer range.
    #[error("binary payload length overflow")]
    Overflow,
    /// An invalid vector dimension (zero when vectors are present, mismatched
    /// vector widths on encode, or `dimensions: Some(0)`).
    #[error("invalid vector dimension: {0}")]
    InvalidDimension(usize),
}

/// Decoded `POST /internal/embeddings` binary request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryEmbeddingRequest {
    /// The model id to embed with.
    pub model: String,
    /// Matryoshka-truncated output width; `None` is the full width.
    pub dimensions: Option<u32>,
    /// Pre-tokenized input sequences.
    pub inputs: Vec<Vec<u32>>,
}

/// Encodes a pre-tokenized `POST /internal/embeddings` request in the
/// little-endian `RSE1` binary format:
/// - `magic: [u8; 4] = *b"RSE1"`
/// - `model_len: u16` LE + `model` UTF-8 bytes
/// - `dimensions: u32` LE (`0` = full width / `None`, nonzero = `Some(d)`)
/// - `count: u32` LE
/// - For each input: `len: u32` LE + `len` × `u32` LE token ids
///
/// # Errors
///
/// [`BinaryError::InvalidDimension`] when `dimensions` is `Some(0)`, or
/// [`BinaryError::Overflow`] when `model`, `inputs`, an input's token count,
/// or the total byte length exceeds wire limits.
pub fn encode_binary_request(
    model: &str,
    dimensions: Option<u32>,
    inputs: &[impl AsRef<[u32]>],
) -> Result<Vec<u8>, BinaryError> {
    let dim_wire = match dimensions {
        None => 0u32,
        Some(0) => return Err(BinaryError::InvalidDimension(0)),
        Some(d) => d,
    };
    let model_len = u16::try_from(model.len()).map_err(|_| BinaryError::Overflow)?;
    let count = u32::try_from(inputs.len()).map_err(|_| BinaryError::Overflow)?;

    let mut total = 4usize
        .checked_add(2)
        .and_then(|n| n.checked_add(model.len()))
        .and_then(|n| n.checked_add(4))
        .and_then(|n| n.checked_add(4))
        .ok_or(BinaryError::Overflow)?;
    for input in inputs {
        let ids = input.as_ref();
        let _ = u32::try_from(ids.len()).map_err(|_| BinaryError::Overflow)?;
        let ids_bytes = ids.len().checked_mul(4).ok_or(BinaryError::Overflow)?;
        total = total
            .checked_add(4)
            .and_then(|n| n.checked_add(ids_bytes))
            .ok_or(BinaryError::Overflow)?;
    }

    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&BINARY_REQUEST_MAGIC);
    out.extend_from_slice(&model_len.to_le_bytes());
    out.extend_from_slice(model.as_bytes());
    out.extend_from_slice(&dim_wire.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    for input in inputs {
        let ids = input.as_ref();
        out.extend_from_slice(&(ids.len() as u32).to_le_bytes());
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `u32` has no uninitialized padding bytes, `u8` has
            // alignment 1, and on little-endian targets the in-memory layout
            // matches the little-endian wire format.
            let bytes = unsafe {
                std::slice::from_raw_parts(ids.as_ptr().cast::<u8>(), std::mem::size_of_val(ids))
            };
            out.extend_from_slice(bytes);
        }
        #[cfg(not(target_endian = "little"))]
        {
            for &id in ids {
                out.extend_from_slice(&id.to_le_bytes());
            }
        }
    }
    Ok(out)
}

/// Decodes a `POST /internal/embeddings` request from the little-endian
/// `RSE1` binary format.
///
/// # Errors
///
/// [`BinaryError`] on invalid magic, truncated payload, trailing bytes,
/// invalid UTF-8 model id, or length overflow.
pub fn decode_binary_request(bytes: &[u8]) -> Result<BinaryEmbeddingRequest, BinaryError> {
    let (magic, mut rest) = bytes.split_at_checked(4).ok_or(BinaryError::Truncated)?;
    if magic != BINARY_REQUEST_MAGIC {
        return Err(BinaryError::InvalidMagic);
    }

    let (model_len_bytes, next) = rest.split_at_checked(2).ok_or(BinaryError::Truncated)?;
    let model_len = u16::from_le_bytes([model_len_bytes[0], model_len_bytes[1]]) as usize;
    let (model_bytes, next) = next
        .split_at_checked(model_len)
        .ok_or(BinaryError::Truncated)?;
    let model = std::str::from_utf8(model_bytes)
        .map_err(|_| BinaryError::InvalidUtf8)?
        .to_owned();

    let (dim_bytes, next) = next.split_at_checked(4).ok_or(BinaryError::Truncated)?;
    let dimensions =
        match u32::from_le_bytes([dim_bytes[0], dim_bytes[1], dim_bytes[2], dim_bytes[3]]) {
            0 => None,
            d => Some(d),
        };

    let (count_bytes, next) = next.split_at_checked(4).ok_or(BinaryError::Truncated)?;
    let count = usize::try_from(u32::from_le_bytes([
        count_bytes[0],
        count_bytes[1],
        count_bytes[2],
        count_bytes[3],
    ]))
    .map_err(|_| BinaryError::Overflow)?;
    rest = next;

    // Each input carries at least its 4-byte length prefix; validate before
    // pre-allocating so a malformed header cannot trigger an OOM allocation.
    let min_bytes = count.checked_mul(4).ok_or(BinaryError::Overflow)?;
    if rest.len() < min_bytes {
        return Err(BinaryError::Truncated);
    }

    let mut inputs = Vec::with_capacity(count);
    for _ in 0..count {
        let (len_bytes, next) = rest.split_at_checked(4).ok_or(BinaryError::Truncated)?;
        let len = usize::try_from(u32::from_le_bytes([
            len_bytes[0],
            len_bytes[1],
            len_bytes[2],
            len_bytes[3],
        ]))
        .map_err(|_| BinaryError::Overflow)?;
        let byte_len = len.checked_mul(4).ok_or(BinaryError::Overflow)?;
        let (raw_ids, next) = next
            .split_at_checked(byte_len)
            .ok_or(BinaryError::Truncated)?;
        rest = next;
        let ids: Vec<u32> = raw_ids
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| u32::from_le_bytes(*chunk))
            .collect();
        inputs.push(ids);
    }

    if !rest.is_empty() {
        return Err(BinaryError::TrailingBytes(rest.len()));
    }

    Ok(BinaryEmbeddingRequest {
        model,
        dimensions,
        inputs,
    })
}

/// Encodes a `POST /internal/embeddings` response in the little-endian `RSV1`
/// binary format:
/// - `magic: [u8; 4] = *b"RSV1"`
/// - `count: u32` LE
/// - `dim: u32` LE
/// - `count * dim` × `f32` LE
///
/// # Errors
///
/// [`BinaryError::InvalidDimension`] when any vector is empty or vectors do
/// not share one dimension, or [`BinaryError::Overflow`] on length overflow.
pub fn encode_binary_response(vectors: &[impl AsRef<[f32]>]) -> Result<Vec<u8>, BinaryError> {
    let count = u32::try_from(vectors.len()).map_err(|_| BinaryError::Overflow)?;
    let dim_usize = match vectors.first() {
        None => 0,
        Some(first) => {
            let d = first.as_ref().len();
            if d == 0 {
                return Err(BinaryError::InvalidDimension(0));
            }
            for vector in &vectors[1..] {
                let len = vector.as_ref().len();
                if len != d {
                    return Err(BinaryError::InvalidDimension(len));
                }
            }
            d
        }
    };
    let dim = u32::try_from(dim_usize).map_err(|_| BinaryError::Overflow)?;
    let payload_bytes = vectors
        .len()
        .checked_mul(dim_usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or(BinaryError::Overflow)?;
    let total = 12usize
        .checked_add(payload_bytes)
        .ok_or(BinaryError::Overflow)?;

    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&BINARY_RESPONSE_MAGIC);
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&dim.to_le_bytes());
    for vector in vectors {
        let slice = vector.as_ref();
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `f32` has no uninitialized padding bytes, `u8` has
            // alignment 1, and on little-endian targets the in-memory layout
            // matches the little-endian wire format.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    slice.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(slice),
                )
            };
            out.extend_from_slice(bytes);
        }
        #[cfg(not(target_endian = "little"))]
        {
            for &f in slice {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
    }
    Ok(out)
}

/// Decodes a `POST /internal/embeddings` response from the little-endian
/// `RSV1` binary format.
///
/// # Errors
///
/// [`BinaryError`] on invalid magic, truncated payload, trailing bytes, zero
/// `dim` when `count > 0`, or length overflow.
pub fn decode_binary_response(bytes: &[u8]) -> Result<Vec<Vec<f32>>, BinaryError> {
    let (magic, rest) = bytes.split_at_checked(4).ok_or(BinaryError::Truncated)?;
    if magic != BINARY_RESPONSE_MAGIC {
        return Err(BinaryError::InvalidMagic);
    }
    let (count_bytes, rest) = rest.split_at_checked(4).ok_or(BinaryError::Truncated)?;
    let (dim_bytes, payload) = rest.split_at_checked(4).ok_or(BinaryError::Truncated)?;
    let count = usize::try_from(u32::from_le_bytes([
        count_bytes[0],
        count_bytes[1],
        count_bytes[2],
        count_bytes[3],
    ]))
    .map_err(|_| BinaryError::Overflow)?;
    let dim = usize::try_from(u32::from_le_bytes([
        dim_bytes[0],
        dim_bytes[1],
        dim_bytes[2],
        dim_bytes[3],
    ]))
    .map_err(|_| BinaryError::Overflow)?;

    if count > 0 && dim == 0 {
        return Err(BinaryError::InvalidDimension(0));
    }
    let expected_bytes = count
        .checked_mul(dim)
        .and_then(|n| n.checked_mul(4))
        .ok_or(BinaryError::Overflow)?;
    if payload.len() < expected_bytes {
        return Err(BinaryError::Truncated);
    }
    if payload.len() > expected_bytes {
        return Err(BinaryError::TrailingBytes(payload.len() - expected_bytes));
    }
    if count == 0 {
        return Ok(Vec::new());
    }

    let row_bytes = dim * 4;
    let mut vectors = Vec::with_capacity(count);
    for row in payload.chunks_exact(row_bytes) {
        let floats: Vec<f32> = row
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        vectors.push(floats);
    }
    Ok(vectors)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_round_trips() {
        let request = EmbeddingRequest {
            model: "m".to_owned(),
            input: Input::Many(vec!["a".to_owned(), "b".to_owned()]),
            dimensions: Some(256),
            encoding_format: Some(EncodingFormat::Base64),
            user: None,
        };
        let json = serde_json::to_string(&request).expect("serializes");
        let back: EmbeddingRequest = serde_json::from_str(&json).expect("deserializes");
        assert_eq!(back.model, "m");
        assert_eq!(back.dimensions, Some(256));
        assert_eq!(back.encoding_format, Some(EncodingFormat::Base64));
        assert!(matches!(back.input, Input::Many(v) if v == ["a", "b"]));

        let one: EmbeddingRequest =
            serde_json::from_str(r#"{"model":"m","input":"x"}"#).expect("deserializes");
        assert!(matches!(one.input, Input::One(s) if s == "x"));
        assert_eq!(one.dimensions, None);
        assert_eq!(one.encoding_format, None);
        assert_eq!(one.user, None);
    }

    #[test]
    fn an_unknown_field_is_rejected() {
        assert!(
            serde_json::from_str::<EmbeddingRequest>(r#"{"model":"m","input":"x","nope":1}"#)
                .is_err()
        );
    }

    #[test]
    fn a_token_array_input_is_rejected() {
        assert!(
            serde_json::from_str::<EmbeddingRequest>(r#"{"model":"m","input":[1,2,3]}"#).is_err()
        );
    }

    #[test]
    fn response_round_trips() {
        let response = EmbeddingResponse {
            object: ListTag::List,
            data: vec![
                Embedding {
                    object: EmbeddingTag::Embedding,
                    index: 0,
                    embedding: EmbeddingData::Float(vec![0.5, -0.5]),
                },
                Embedding {
                    object: EmbeddingTag::Embedding,
                    index: 1,
                    embedding: EmbeddingData::Base64(encode_vector(&[1.0, 2.0])),
                },
            ],
            model: "m".to_owned(),
            usage: Usage {
                prompt_tokens: 7,
                total_tokens: 7,
            },
        };
        let json = serde_json::to_value(&response).expect("serializes");
        assert_eq!(json["object"], "list");
        assert_eq!(json["data"][0]["object"], "embedding");
        let back: EmbeddingResponse = serde_json::from_value(json).expect("deserializes");
        assert_eq!(back.data.len(), 2);
        assert_eq!(
            back.data[0].embedding,
            EmbeddingData::Float(vec![0.5, -0.5])
        );
        assert!(matches!(back.data[1].embedding, EmbeddingData::Base64(_)));
    }

    #[test]
    fn error_body_round_trips() {
        let body = ErrorBody {
            error: ErrorDetail {
                message: "bad".to_owned(),
                r#type: "invalid_request_error".to_owned(),
                param: None,
                code: Some("context_length_exceeded".to_owned()),
            },
        };
        let json = serde_json::to_string(&body).expect("serializes");
        let back: ErrorBody = serde_json::from_str(&json).expect("deserializes");
        assert_eq!(back.error.r#type, "invalid_request_error");
        assert_eq!(back.error.code.as_deref(), Some("context_length_exceeded"));
    }

    #[test]
    fn float_vectors_round_trip() {
        let vector = [0.1, -0.2, 3.5, f32::MIN_POSITIVE];
        let encoded = EmbeddingData::Float(vector.to_vec());
        let json = serde_json::to_string(&encoded).expect("serializes");
        let back: EmbeddingData = serde_json::from_str(&json).expect("deserializes");
        assert_eq!(back, encoded);
    }

    #[test]
    fn base64_vectors_round_trip() {
        let vector = [0.1, -0.2, 3.5, f32::MIN_POSITIVE];
        let text = encode_vector(&vector);
        assert_eq!(decode_vector(&text).expect("decodes"), vector);
        let encoded = EmbeddingData::Base64(text);
        let json = serde_json::to_string(&encoded).expect("serializes");
        let back: EmbeddingData = serde_json::from_str(&json).expect("deserializes");
        assert_eq!(back, encoded);
    }

    #[test]
    fn bad_base64_and_odd_lengths_fail() {
        assert!(matches!(decode_vector("!!!"), Err(VectorError::Base64(_))));
        // Three bytes: whole f32s never come out of it.
        assert!(matches!(decode_vector("AAAA"), Err(VectorError::Length(3))));
    }

    #[test]
    fn urgency_defaults_to_three() {
        assert_eq!(Urgency::from_header(None), Urgency::DEFAULT);
        for header in ["", "u=9", "u=x", "garbage", "i", "u=-1"] {
            assert_eq!(
                Urgency::from_header(Some(header)),
                Urgency::DEFAULT,
                "{header:?}"
            );
        }
    }

    #[test]
    fn urgency_reads_the_u_member() {
        for (header, want) in [
            ("u=0", 0),
            ("u=7, i", 7),
            ("i, u=2", 2),
            ("u=3", 3),
            ("sf=1, u=5", 5),
        ] {
            assert_eq!(
                Urgency::from_header(Some(header)),
                Urgency::new(want),
                "{header:?}"
            );
        }
        for urgency in 0..=7 {
            let u = Urgency::new(urgency);
            assert_eq!(u.as_header(), format!("u={urgency}"));
            assert_eq!(Urgency::from_header(Some(u.as_header())), u);
            assert_eq!(Urgency::from_header(Some(&u.to_header())), u);
        }
    }

    #[test]
    fn server_timing_formats_and_parses() {
        let timing = ServerTiming {
            wait: Duration::from_micros(1234),
            overtaken: 5,
        };
        assert_eq!(timing.to_header(), "wait;dur=1.234, overtaken;desc=\"5\"");
        assert_eq!(ServerTiming::from_header(&timing.to_header()), timing);
        assert_eq!(ServerTiming::from_header(""), ServerTiming::default());
        assert_eq!(
            ServerTiming::from_header("wait;dur=0.500, overtaken;desc=\"0\", other"),
            ServerTiming {
                wait: Duration::from_micros(500),
                overtaken: 0,
            }
        );
    }

    #[test]
    fn binary_request_round_trips() {
        let inputs: &[&[u32]] = &[&[2, 42, 1000, 1], &[2, 7, 1]];
        let bytes = encode_binary_request("test-model", Some(256), inputs).expect("encodes");
        assert_eq!(&bytes[..4], b"RSE1");
        let decoded = decode_binary_request(&bytes).expect("decodes");
        assert_eq!(
            decoded,
            BinaryEmbeddingRequest {
                model: "test-model".to_owned(),
                dimensions: Some(256),
                inputs: vec![vec![2, 42, 1000, 1], vec![2, 7, 1]],
            }
        );

        let full_width =
            encode_binary_request("m", None, &[&[1u32, 2, 3][..]]).expect("encodes full width");
        let decoded = decode_binary_request(&full_width).expect("decodes full width");
        assert_eq!(decoded.dimensions, None);
        assert_eq!(decoded.inputs, vec![vec![1, 2, 3]]);

        let empty_inputs: &[&[u32]] = &[];
        let empty = encode_binary_request("m", None, empty_inputs).expect("encodes empty");
        let decoded = decode_binary_request(&empty).expect("decodes empty");
        assert!(decoded.inputs.is_empty());
    }

    #[test]
    fn binary_request_rejects_malformed_payloads() {
        assert_eq!(decode_binary_request(b""), Err(BinaryError::Truncated));
        assert_eq!(decode_binary_request(b"RSE"), Err(BinaryError::Truncated));
        assert_eq!(
            decode_binary_request(b"NOPE0000"),
            Err(BinaryError::InvalidMagic)
        );
        assert_eq!(
            encode_binary_request("m", Some(0), &[&[1u32][..]]),
            Err(BinaryError::InvalidDimension(0))
        );

        let mut valid = encode_binary_request("abc", Some(128), &[&[10u32, 20][..]]).unwrap();
        // Truncate at every prefix.
        for cut in 0..valid.len() {
            assert_eq!(
                decode_binary_request(&valid[..cut]),
                Err(BinaryError::Truncated),
                "cut at {cut}"
            );
        }

        // Trailing byte.
        valid.push(0xFF);
        assert_eq!(
            decode_binary_request(&valid),
            Err(BinaryError::TrailingBytes(1))
        );

        // Invalid UTF-8 in model id.
        let mut bad_utf8 = Vec::new();
        bad_utf8.extend_from_slice(b"RSE1");
        bad_utf8.extend_from_slice(&2u16.to_le_bytes());
        bad_utf8.extend_from_slice(&[0xFF, 0xFE]);
        bad_utf8.extend_from_slice(&0u32.to_le_bytes());
        bad_utf8.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            decode_binary_request(&bad_utf8),
            Err(BinaryError::InvalidUtf8)
        );

        // Huge count does not OOM.
        let mut huge_count = Vec::new();
        huge_count.extend_from_slice(b"RSE1");
        huge_count.extend_from_slice(&1u16.to_le_bytes());
        huge_count.push(b'm');
        huge_count.extend_from_slice(&0u32.to_le_bytes());
        huge_count.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            decode_binary_request(&huge_count),
            Err(BinaryError::Truncated)
        );
    }

    #[test]
    fn binary_response_round_trips() {
        let vectors: &[&[f32]] = &[&[0.1, -0.2, 3.5, f32::MIN_POSITIVE], &[1.0, 0.0, -1.0, 0.5]];
        let bytes = encode_binary_response(vectors).expect("encodes");
        assert_eq!(&bytes[..4], b"RSV1");
        assert_eq!(bytes.len(), 12 + 2 * 4 * 4);
        let decoded = decode_binary_response(&bytes).expect("decodes");
        assert_eq!(decoded, vec![vectors[0].to_vec(), vectors[1].to_vec()]);

        let empty: &[&[f32]] = &[];
        let bytes = encode_binary_response(empty).expect("encodes empty");
        assert_eq!(
            decode_binary_response(&bytes).expect("decodes empty"),
            Vec::<Vec<f32>>::new()
        );
    }

    #[test]
    fn binary_response_rejects_malformed_payloads() {
        assert_eq!(decode_binary_response(b""), Err(BinaryError::Truncated));
        assert_eq!(
            decode_binary_response(b"RSE100000000"),
            Err(BinaryError::InvalidMagic)
        );

        // Mismatched or zero dims on encode.
        assert_eq!(
            encode_binary_response(&[&[][..]]),
            Err(BinaryError::InvalidDimension(0))
        );
        assert_eq!(
            encode_binary_response(&[&[1.0f32, 2.0][..], &[1.0f32][..]]),
            Err(BinaryError::InvalidDimension(1))
        );

        // count > 0 with dim == 0.
        let mut zero_dim = Vec::new();
        zero_dim.extend_from_slice(b"RSV1");
        zero_dim.extend_from_slice(&1u32.to_le_bytes());
        zero_dim.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            decode_binary_response(&zero_dim),
            Err(BinaryError::InvalidDimension(0))
        );

        // count * dim * 4 overflow.
        let mut overflow = Vec::new();
        overflow.extend_from_slice(b"RSV1");
        overflow.extend_from_slice(&u32::MAX.to_le_bytes());
        overflow.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            decode_binary_response(&overflow),
            Err(BinaryError::Overflow)
        );

        // Truncated and trailing bytes.
        let mut valid = encode_binary_response(&[&[1.0f32, -2.0][..]]).unwrap();
        for cut in 0..valid.len() {
            assert_eq!(
                decode_binary_response(&valid[..cut]),
                Err(BinaryError::Truncated),
                "cut at {cut}"
            );
        }
        valid.extend_from_slice(&[1, 2, 3]);
        assert_eq!(
            decode_binary_response(&valid),
            Err(BinaryError::TrailingBytes(3))
        );
    }
}
