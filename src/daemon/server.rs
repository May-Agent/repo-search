//! The daemon's HTTP client of the embedding server.
//!
//! [`ServerClient`] prefers the pre-tokenized binary endpoint
//! `POST /internal/embeddings` (`RSE1`/`RSV1`) whenever every input carries
//! pre-tokenized ids, avoiding double tokenization, prompt string rebuilding,
//! JSON escaping/parsing and base64 encode/decode. If an older server answers
//! `404` (unknown path, without an error code) or `405`, the client marks
//! binary transport unsupported and transparently falls back to the standard
//! OpenAI-compatible `POST /v1/embeddings` with base64 vectors. Both paths
//! carry the RFC 9218 `Priority` header for scheduler urgency.
//! Requests go over the server's unix socket in production; a TCP
//! endpoint serves the forwarded-socket case. A transport failure is
//! retried once — embedding is idempotent and the retry covers the
//! server's idle-exit race; a second failure or any non-2xx status is
//! fatal, with no fallback.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use repo_search_core::UnitVector;
use repo_search_core::embed_api::{
    EmbeddingData, EncodingFormat, ErrorBody, ModelsResponse, ServerTiming, StatusBody, Urgency,
    decode_binary_response, decode_vector, encode_binary_request,
};
use repo_search_core::model::DOCUMENT;
use repo_search_core::reconcile::PendingChunk;

/// The request's connect deadline; there is no total timeout, so a slow
/// answer under load is never cut off.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Idle pooled connections are dropped after this long.
const POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(60);

/// Where the embedding server listens.
#[derive(Debug, Clone)]
pub enum Endpoint {
    /// A unix socket: launchd's `server.sock` in production.
    Unix(PathBuf),
    /// Loopback or forwarded TCP, with the optional bearer token a
    /// non-loopback server requires.
    Tcp {
        /// The server's `host:port`.
        addr: SocketAddr,
        /// The bearer token of `server.toml`, when the bind needs one.
        token: Option<String>,
    },
}

/// One embeddings answer: a vector per input, in input order, and the
/// request's `Server-Timing` metrics.
#[derive(Debug)]
pub struct Answered {
    /// The vectors, in input order.
    pub vectors: Vec<UnitVector>,
    /// How the server's scheduler ran the request.
    pub timing: ServerTiming,
}

/// One input for an embedding request: either a document chunk (whose
/// [`DOCUMENT`] prompt is formatted lazily only if text transport is used)
/// or an already-formatted prompt, paired with optional pre-tokenized ids
/// for binary transport (`POST /internal/embeddings`).
#[derive(Debug, Clone)]
pub enum EmbedInput {
    /// A document chunk whose prompt is formatted only on text fallback.
    Document {
        /// The chunk to embed.
        chunk: Arc<PendingChunk>,
        /// Pre-tokenized document token ids, when available.
        tokens: Option<Arc<[u32]>>,
    },
    /// An already-formatted prompt (such as a query prompt).
    Prompt {
        /// Formatted prompt text.
        text: String,
        /// Pre-tokenized prompt token ids, when available.
        tokens: Option<Arc<[u32]>>,
    },
}

impl EmbedInput {
    /// A document chunk input with optional pre-tokenized ids.
    #[must_use]
    pub fn document(chunk: Arc<PendingChunk>, tokens: Option<Arc<[u32]>>) -> Self {
        Self::Document { chunk, tokens }
    }

    /// A pre-formatted prompt input with optional pre-tokenized ids.
    #[must_use]
    pub fn prompt(text: String, tokens: Option<Arc<[u32]>>) -> Self {
        Self::Prompt { text, tokens }
    }

    /// Pre-tokenized token ids, when available.
    #[must_use]
    pub fn tokens(&self) -> Option<&[u32]> {
        match self {
            Self::Document { tokens, .. } | Self::Prompt { tokens, .. } => tokens.as_deref(),
        }
    }

    /// The prompt text for `POST /v1/embeddings` text transport.
    #[must_use]
    pub fn to_text(&self) -> String {
        match self {
            Self::Document { chunk, .. } => DOCUMENT.format(&chunk.title, &chunk.text),
            Self::Prompt { text, .. } => text.clone(),
        }
    }
}

/// The daemon's embeddings service — [`ServerClient`] in production; the
/// scheduler-level tests drive a recording fake.
pub trait Embeddings: Send + Sync + 'static {
    /// The request's failure.
    type Error: RequestError;

    /// Embeds text `inputs` in one request at `urgency`.
    fn embed(
        &self,
        inputs: Vec<String>,
        urgency: Urgency,
    ) -> impl Future<Output = Result<Answered, Self::Error>> + Send;

    /// Embeds `inputs` in one request at `urgency`, using pre-tokenized
    /// binary transport when supported and every input carries token ids.
    fn embed_inputs(
        &self,
        inputs: &[EmbedInput],
        urgency: Urgency,
    ) -> impl Future<Output = Result<Answered, Self::Error>> + Send {
        let texts: Vec<String> = inputs.iter().map(EmbedInput::to_text).collect();
        self.embed(texts, urgency)
    }
}

/// An embed request's failure. Every variant is fatal to the daemon: the
/// one retry lives inside [`ServerClient`].
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The request never got an answer — connect, write or read failed.
    /// Retried once, since the server may idle-exit mid-pool.
    #[error("embedding server: {0}")]
    Transport(#[source] reqwest::Error),
    /// A non-2xx status; the server's error message when it sent one.
    #[error("embedding server answered {status}: {message}")]
    Status {
        /// The HTTP status code.
        status: u16,
        /// `error.message` of the standard envelope, else the raw body.
        message: String,
        /// `error.code` of the standard envelope, when it sent one.
        code: Option<String>,
    },
    /// A 2xx answer that did not parse or carry base64 vectors.
    #[error("embedding server sent a malformed response: {0}")]
    Response(String),
}

impl Error {
    /// Whether the failure is a transport error: the one case the client
    /// retries.
    fn is_transport(&self) -> bool {
        matches!(self, Self::Transport(_))
    }

    /// Whether a `/internal/embeddings` response means the server does not
    /// implement the binary endpoint (`404` unknown path without an error
    /// code, or `405` method not allowed). A `404` carrying
    /// `code: Some("model_not_found")` is an operational mismatch and must
    /// never trigger fallback.
    fn is_binary_unsupported(&self) -> bool {
        matches!(
            self,
            Self::Status {
                status: 404,
                code: None,
                ..
            } | Self::Status { status: 405, .. }
        )
    }
}

/// What an [`Embeddings`] failure means for its caller: only a refused
/// input may fail one job; every other failure means the server is
/// unhealthy and is fatal to the daemon.
pub trait RequestError: std::error::Error + Send + Sync + 'static {
    /// Whether one of the request's inputs was refused under the model
    /// contract (`context_length_exceeded`); the server itself is fine.
    /// Authentication and model-mismatch 4xx answers are *not* input
    /// refusals: they are operational failures and stay fatal.
    fn is_input_refusal(&self) -> bool;
}

impl RequestError for Error {
    fn is_input_refusal(&self) -> bool {
        matches!(self, Self::Status { code: Some(code), .. } if code == "context_length_exceeded")
    }
}

/// Borrowed wire shape of [`repo_search_core::embed_api::EmbeddingRequest`]
/// so `post` serializes directly without cloning `model_id` or `inputs`.
#[derive(serde::Serialize)]
struct BorrowedEmbeddingRequest<'a> {
    model: &'a str,
    input: &'a [String],
    encoding_format: EncodingFormat,
}

/// A reqwest client of the embedding server, built for the daemon's
/// request bursts: HTTP/1.1 only, no proxy, a pool that keeps a
/// connection per in-flight request until it idles out, a connect
/// deadline and no total timeout.
pub struct ServerClient {
    client: reqwest::Client,
    url: String,
    /// Precomputed `{url}/v1/embeddings` endpoint for `POST /v1/embeddings`.
    embeddings_url: String,
    /// Precomputed `{url}/internal/embeddings` endpoint for binary transport.
    internal_embeddings_url: String,
    /// Whether the server accepts `POST /internal/embeddings`; cleared once
    /// if an older server answers 404 (no error code) or 405.
    binary_supported: AtomicBool,
    token: Option<String>,
    /// The model every embedding request names: the id the daemon expects
    /// the server to list.
    model_id: String,
}

impl ServerClient {
    /// The client for `endpoint`, naming `model_id` in its requests.
    ///
    /// # Errors
    ///
    /// When the client cannot be built (a TLS or resolver failure).
    pub fn new(endpoint: &Endpoint, model_id: String) -> Result<Self, reqwest::Error> {
        let builder = reqwest::Client::builder()
            .http1_only()
            .no_proxy()
            .pool_idle_timeout(POOL_IDLE_TIMEOUT)
            .connect_timeout(CONNECT_TIMEOUT);
        let (builder, url, token) = match endpoint {
            Endpoint::Unix(path) => (
                builder.unix_socket(path.clone()),
                "http://localhost".to_owned(),
                None,
            ),
            Endpoint::Tcp { addr, token } => (builder, format!("http://{addr}"), token.clone()),
        };
        let embeddings_url = format!("{url}/v1/embeddings");
        let internal_embeddings_url = format!("{url}/internal/embeddings");
        Ok(Self {
            client: builder.build()?,
            url,
            embeddings_url,
            internal_embeddings_url,
            binary_supported: AtomicBool::new(true),
            token,
            model_id,
        })
    }

    /// Parses a non-2xx HTTP response into [`Error::Status`], extracting the
    /// standard JSON error envelope when present.
    async fn status_error(status: reqwest::StatusCode, response: reqwest::Response) -> Error {
        let body = response.bytes().await.unwrap_or_default();
        let envelope = serde_json::from_slice::<ErrorBody>(&body).ok();
        let message = envelope
            .as_ref()
            .map(|body| body.error.message.clone())
            .unwrap_or_else(|| String::from_utf8_lossy(&body).into_owned());
        Error::Status {
            status: status.as_u16(),
            message,
            code: envelope.and_then(|body| body.error.code),
        }
    }

    /// One `POST /v1/embeddings` attempt: inputs at `urgency`, vectors as
    /// base64. Non-2xx answers come back with the envelope's message.
    async fn post(&self, inputs: &[String], urgency: Urgency) -> Result<Answered, Error> {
        let mut request = self
            .client
            .post(&self.embeddings_url)
            .header(
                "priority",
                reqwest::header::HeaderValue::from_static(urgency.as_header()),
            )
            .json(&BorrowedEmbeddingRequest {
                model: &self.model_id,
                input: inputs,
                encoding_format: EncodingFormat::Base64,
            });
        if let Some(token) = &self.token {
            request = request.bearer_auth(token);
        }
        let response = request.send().await.map_err(Error::Transport)?;
        let status = response.status();
        if !status.is_success() {
            return Err(Self::status_error(status, response).await);
        }
        let timing = response
            .headers()
            .get("server-timing")
            .and_then(|value| value.to_str().ok())
            .map(ServerTiming::from_header)
            .unwrap_or_default();
        let body = response.bytes().await.map_err(Error::Transport)?;
        let body: repo_search_core::embed_api::EmbeddingResponse =
            serde_json::from_slice(&body).map_err(|error| Error::Response(error.to_string()))?;
        let mut vectors = Vec::with_capacity(body.data.len());
        for entry in body.data {
            let EmbeddingData::Base64(text) = entry.embedding else {
                return Err(Error::Response(
                    "the server answered a non-base64 vector".to_owned(),
                ));
            };
            let floats =
                decode_vector(&text).map_err(|error| Error::Response(error.to_string()))?;
            vectors.push(UnitVector::normalize(floats));
        }
        Ok(Answered { vectors, timing })
    }

    /// One `POST /internal/embeddings` attempt with an already-encoded `RSE1`
    /// binary payload, expecting `expected` unit vectors in the `RSV1` reply.
    async fn post_binary(
        &self,
        payload: bytes::Bytes,
        expected: usize,
        urgency: Urgency,
    ) -> Result<Answered, Error> {
        let mut request = self
            .client
            .post(&self.internal_embeddings_url)
            .header(
                reqwest::header::CONTENT_TYPE,
                reqwest::header::HeaderValue::from_static("application/octet-stream"),
            )
            .header(
                "priority",
                reqwest::header::HeaderValue::from_static(urgency.as_header()),
            )
            .body(payload);
        if let Some(token) = &self.token {
            request = request.bearer_auth(token);
        }
        let response = request.send().await.map_err(Error::Transport)?;
        let status = response.status();
        if !status.is_success() {
            return Err(Self::status_error(status, response).await);
        }
        let timing = response
            .headers()
            .get("server-timing")
            .and_then(|value| value.to_str().ok())
            .map(ServerTiming::from_header)
            .unwrap_or_default();
        let body = response.bytes().await.map_err(Error::Transport)?;
        let raw_vectors =
            decode_binary_response(&body).map_err(|error| Error::Response(error.to_string()))?;
        if raw_vectors.len() != expected {
            return Err(Error::Response(format!(
                "expected {expected} vectors, got {}",
                raw_vectors.len()
            )));
        }
        let mut vectors = Vec::with_capacity(raw_vectors.len());
        for floats in raw_vectors {
            let norm = floats.iter().map(|x| x * x).sum::<f32>().sqrt();
            if floats.is_empty() || !(norm.is_finite() && norm > 0.0) {
                return Err(Error::Response(
                    "the server answered a malformed binary vector".to_owned(),
                ));
            }
            vectors.push(UnitVector::normalize(floats));
        }
        Ok(Answered { vectors, timing })
    }
}

/// A `GET /v1/models` readiness probe's answer.
#[derive(Debug)]
pub enum Probe {
    /// The server is ready and lists these model ids.
    Listed(Vec<String>),
    /// `model_not_ready`; probe again after `retry_after`.
    NotReady {
        /// The server's `Retry-After`, 1 s when absent or unparsable.
        retry_after: Duration,
    },
    /// `model_load_failed`; the probe itself already fired the server
    /// loader's `Retry`, as any `/v1/` request on a `Failed` model does.
    Failed(String),
}

impl ServerClient {
    fn get(&self, path: &str) -> reqwest::RequestBuilder {
        let request = self.client.get(format!("{}{path}", self.url));
        match &self.token {
            Some(token) => request.bearer_auth(token),
            None => request,
        }
    }

    /// `GET /v1/models` as a readiness probe: the listed ids, the
    /// not-ready delay or the load failure's message. Other statuses and
    /// transport failures come back as [`Error`].
    pub async fn probe(&self) -> Result<Probe, Error> {
        let response = self
            .get("/v1/models")
            .send()
            .await
            .map_err(Error::Transport)?;
        let status = response.status();
        let retry_after = response
            .headers()
            .get("retry-after")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<f64>().ok())
            .map(Duration::from_secs_f64)
            .unwrap_or(Duration::from_secs(1));
        let body = response.bytes().await.map_err(Error::Transport)?;
        if status.is_success() {
            let body: ModelsResponse =
                serde_json::from_slice(&body).map_err(|e| Error::Response(e.to_string()))?;
            return Ok(Probe::Listed(
                body.data.into_iter().map(|entry| entry.id).collect(),
            ));
        }
        let envelope = serde_json::from_slice::<ErrorBody>(&body).ok();
        let message = envelope
            .as_ref()
            .map(|body| body.error.message.clone())
            .unwrap_or_else(|| String::from_utf8_lossy(&body).into_owned());
        match envelope.and_then(|body| body.error.code).as_deref() {
            Some("model_not_ready") => Ok(Probe::NotReady { retry_after }),
            Some("model_load_failed") => Ok(Probe::Failed(message)),
            _ => Err(Error::Status {
                status: status.as_u16(),
                message,
                code: None,
            }),
        }
    }

    /// `GET /status`: the server's own model and GPU report, for
    /// `search status`.
    pub async fn status(&self) -> Result<StatusBody, Error> {
        let response = self.get("/status").send().await.map_err(Error::Transport)?;
        let status = response.status();
        let body = response.bytes().await.map_err(Error::Transport)?;
        if !status.is_success() {
            let envelope = serde_json::from_slice::<ErrorBody>(&body).ok();
            let message = envelope
                .as_ref()
                .map(|body| body.error.message.clone())
                .unwrap_or_else(|| String::from_utf8_lossy(&body).into_owned());
            return Err(Error::Status {
                status: status.as_u16(),
                message,
                code: envelope.and_then(|body| body.error.code),
            });
        }
        serde_json::from_slice(&body).map_err(|e| Error::Response(e.to_string()))
    }
}

impl Embeddings for ServerClient {
    type Error = Error;

    /// Embeds `inputs`, retrying once on a transport error — a pooled
    /// connection to a server that idle-exited looks exactly like one.
    async fn embed(&self, inputs: Vec<String>, urgency: Urgency) -> Result<Answered, Error> {
        match self.post(&inputs, urgency).await {
            Err(error) if error.is_transport() => self.post(&inputs, urgency).await,
            result => result,
        }
    }

    /// Embeds `inputs`, preferring pre-tokenized binary `POST /internal/embeddings`
    /// whenever binary transport is supported and every input carries token ids,
    /// falling back to `POST /v1/embeddings` if the server does not implement
    /// `/internal/embeddings`.
    async fn embed_inputs(
        &self,
        inputs: &[EmbedInput],
        urgency: Urgency,
    ) -> Result<Answered, Error> {
        if self.binary_supported.load(Ordering::Relaxed)
            && !inputs.is_empty()
            && inputs.iter().all(|input| input.tokens().is_some())
        {
            let token_slices: Vec<&[u32]> = inputs
                .iter()
                .map(|input| input.tokens().expect("checked every input has tokens"))
                .collect();
            let payload = bytes::Bytes::from(
                encode_binary_request(&self.model_id, None, &token_slices).map_err(|error| {
                    Error::Response(format!("failed to encode binary request: {error}"))
                })?,
            );
            let result = match self
                .post_binary(payload.clone(), inputs.len(), urgency)
                .await
            {
                Err(error) if error.is_transport() => {
                    self.post_binary(payload, inputs.len(), urgency).await
                }
                result => result,
            };
            match result {
                Err(error) if error.is_binary_unsupported() => {
                    self.binary_supported.store(false, Ordering::Relaxed);
                    tracing::debug!(
                        %error,
                        "embedding server does not support /internal/embeddings; falling back to /v1/embeddings"
                    );
                }
                other => return other,
            }
        }
        let texts: Vec<String> = inputs.iter().map(EmbedInput::to_text).collect();
        self.embed(texts, urgency).await
    }
}
