//! The daemon's token counter: the model's own tokenizer, downloaded
//! through [`crate::model_store::TokenizerStore`], applying the document
//! and query prompts the embedding server sees.

use std::path::Path;

use repo_search_core::TokenCounter;
use repo_search_core::model::{BUCKETS, DOCUMENT, Fetch, MAX_TOKENS, QueryTask};
use tokenizers::Tokenizer;

use super::scheduler::QueryInput;

/// What the daemon needs of the model's tokenizer: a counter for
/// chunking, output budgets, queue ordering and the query `input`. The
/// link's first step is `load` — the download and the tokenizer open —
/// which reports [`Fetch`] progress to `progress`. Production is
/// [`crate::model_store::TokenizerStore`]; the scheduler-level tests use
/// a stub.
pub trait Tokens: Send + Sync + 'static {
    /// The loaded counter.
    type Counter: TokenCounter + QueryInput;

    /// Downloads and loads the counter.
    ///
    /// # Errors
    ///
    /// When the download or the tokenizer load fails; the error text is
    /// published as the link's `Failed`.
    fn load(
        &self,
        progress: &tokio::sync::watch::Sender<Fetch>,
    ) -> impl Future<Output = Result<Self::Counter, String>> + Send;
}

impl Tokens for crate::model_store::TokenizerStore {
    type Counter = PromptCounter;

    async fn load(
        &self,
        progress: &tokio::sync::watch::Sender<Fetch>,
    ) -> Result<Self::Counter, String> {
        let path = self.ensure(progress).await.map_err(|e| e.to_string())?;
        PromptCounter::open(path).map_err(|e| e.to_string())
    }
}

/// Counts the model's tokens for the chunker's cap and for query
/// truncation. The tokenizer file is the pinned `tokenizer.json` the
/// archive ships, and the prompts it formats are [`DOCUMENT`] and
/// [`QueryTask::prompt`] — the same the server tokenizes, so counts
/// here and encodes there can never skew.
pub struct PromptCounter {
    tokenizer: Tokenizer,
    /// Tokens the post-processor adds to every encoding (`<s>`, `</s>`).
    specials: usize,
}

impl PromptCounter {
    /// The counter over an already-loaded `tokenizer`.
    ///
    /// # Errors
    ///
    /// When the tokenizer cannot encode the empty string used to measure
    /// its added special tokens.
    pub fn of(tokenizer: Tokenizer) -> Result<Self, tokenizers::Error> {
        let specials = tokenizer.encode_fast("", true)?.len();
        Ok(Self {
            tokenizer,
            specials,
        })
    }

    /// Loads the tokenizer from `path` — the file
    /// [`crate::model_store::TokenizerStore`] caches.
    ///
    /// # Errors
    ///
    /// When the file cannot be read or parsed.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, tokenizers::Error> {
        Self::of(Tokenizer::from_file(path)?)
    }

    /// The model's bucket lengths in tokens, ascending.
    pub fn buckets(&self) -> &[usize] {
        &BUCKETS
    }

    /// The request `input` and its token ids for a query: `task`'s prompt for
    /// `query`, cut to the model's cap. The cut starts at the byte offset where
    /// the `MAX_TOKENS - specials`-th token begins, then shrinks a char at a
    /// time while `encode_fast` still disagrees — merges spanning the cut can
    /// push the encoding back over.
    #[must_use]
    pub fn query_tokens(&self, task: QueryTask, query: &str) -> (String, Box<[u32]>) {
        let mut prompt = task.prompt(query);
        let encoding = self
            .tokenizer
            .encode_fast(prompt.as_str(), true)
            .expect("a loaded tokenizer encodes every input");
        if encoding.len() <= MAX_TOKENS {
            return (prompt, encoding.get_ids().to_vec().into_boxed_slice());
        }
        let encoding = self
            .tokenizer
            .encode(&*prompt, true)
            .expect("a loaded tokenizer encodes every input");
        let mut cut = encoding
            .get_offsets()
            .get(MAX_TOKENS - self.specials)
            .map(|(start, _)| *start)
            .unwrap_or(prompt.len())
            .min(prompt.len());
        while !prompt.is_char_boundary(cut) {
            cut -= 1;
        }
        prompt.truncate(cut);
        loop {
            let encoding = self
                .tokenizer
                .encode_fast(prompt.as_str(), true)
                .expect("a loaded tokenizer encodes every input");
            if encoding.len() <= MAX_TOKENS || prompt.pop().is_none() {
                return (prompt, encoding.get_ids().to_vec().into_boxed_slice());
            }
        }
    }

    /// The request `input` for a query: `task`'s prompt for `query`, cut
    /// to the model's cap.
    #[must_use]
    pub fn query_input(&self, task: QueryTask, query: &str) -> String {
        self.query_tokens(task, query).0
    }

    /// Formats `title` and `text` under [`DOCUMENT`] with exact pre-allocation.
    fn format_document(title: &str, text: &[&str], bytes: usize) -> String {
        let mut doc = String::with_capacity(bytes);
        doc.push_str(DOCUMENT.before);
        doc.push_str(title);
        doc.push_str(DOCUMENT.between);
        for part in text {
            doc.push_str(part);
        }
        doc.push_str(DOCUMENT.after);
        doc
    }

    /// The document `title` and `text` encode to, when the byte bound
    /// does not decide it first: `None` when it fits `max` tokens, else
    /// the formatted prompt.
    fn document_over(&self, title: &str, text: &[&str], max: usize) -> Option<String> {
        let bytes = DOCUMENT.bytes(title, text);
        // Every token covers at least one byte, so a document whose bytes
        // plus the special tokens stay under `max` fits without an encode.
        if bytes + self.specials <= max {
            return None;
        }
        Some(Self::format_document(title, text, bytes))
    }
}

impl TokenCounter for PromptCounter {
    fn count(&self, text: &str) -> usize {
        self.tokenizer
            .encode_fast(text, true)
            .expect("a loaded tokenizer encodes every input")
            .len()
    }

    fn fits(&self, title: &str, text: &[&str], max: usize) -> bool {
        match self.document_over(title, text, max) {
            None => true,
            Some(doc) => self.count(&doc) <= max,
        }
    }

    fn fit_end(&self, title: &str, text: &[&str], max: usize) -> Option<usize> {
        let doc = self.document_over(title, text, max)?;
        let encoding = self
            .tokenizer
            .encode(&*doc, true)
            .expect("a loaded tokenizer encodes every input");
        if encoding.len() <= max {
            return None;
        }
        let head = DOCUMENT.head_len(title);
        // The end of the `max`-th token in the document, mapped back into
        // `text`. The estimate is exact only up to merges spanning the cut.
        Some(
            encoding.get_offsets()[max.saturating_sub(1)]
                .1
                .saturating_sub(head),
        )
    }

    fn document_tokens(&self, title: &str, text: &str) -> usize {
        let bytes = DOCUMENT.bytes(title, &[text]);
        self.count(&Self::format_document(title, &[text], bytes))
    }

    fn encode_document(&self, title: &str, text: &str) -> Option<Box<[u32]>> {
        let bytes = DOCUMENT.bytes(title, &[text]);
        let doc = Self::format_document(title, &[text], bytes);
        let encoding = self
            .tokenizer
            .encode_fast(doc.as_str(), true)
            .expect("a loaded tokenizer encodes every input");
        Some(encoding.get_ids().to_vec().into_boxed_slice())
    }
}
