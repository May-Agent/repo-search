//! The embedding service a [`Retriever`](super::Retriever) embeds through.

use std::future::Future;

use crate::reconcile::PendingChunk;
use crate::{QueryTask, UnitVector};

/// Embeds queries and chunks without blocking the caller's executor. The
/// implementation owns the thread (or threads) that run the model, so several
/// retrievers and the indexing pipeline can share one.
pub trait EmbedService: Send + Sync {
    /// The service's failure.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Identifies the model build; vectors with different ids never mix.
    fn model_id(&self) -> &str;

    /// Embeds `text` as a query for `task`.
    fn query(
        &self,
        task: QueryTask,
        text: String,
    ) -> impl Future<Output = Result<UnitVector, Self::Error>> + Send;

    /// Embeds each `(task, text)` query in order. Services backed by a batched
    /// endpoint override this to send every prompt in one request; the default
    /// calls [`Self::query`] for each item.
    fn queries(
        &self,
        requests: Vec<(QueryTask, String)>,
    ) -> impl Future<Output = Result<Vec<UnitVector>, Self::Error>> + Send {
        async move {
            let mut out = Vec::with_capacity(requests.len());
            for (task, text) in requests {
                out.push(self.query(task, text).await?);
            }
            Ok(out)
        }
    }

    /// Embeds `chunks` as documents and commits a vector for each to the
    /// vector cache; resolves once every one is committed. A service that
    /// also runs indexing may commit a chunk's vector from the indexing
    /// embedder already holding it instead of embedding it again. The
    /// chunks' content hashes are distinct.
    /// Embeds every chunk's document. Returns how many inputs the
    /// server refused under the model contract — their vectors do not
    /// exist; every other failure is the error.
    fn documents(
        &self,
        chunks: Vec<PendingChunk>,
    ) -> impl Future<Output = Result<u64, Self::Error>> + Send;
}
