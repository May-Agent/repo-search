//! Core ML token embedding for `repo-search` (Apple Silicon).
//!
//! A [`CoreMlEmbedder`] is the EmbeddingGemma 2 conversion's
//! [`ondevice_coreml::BucketModel`] — one function per bucket (`len_32`,
//! `len_64`, `len_128`, `len_256`, `len_512`) sharing the weights of one
//! `.mlmodelc` — plus optional true batched `[B, L]` functions loaded for
//! [`ComputeUnits::CpuAndGpu`] so GPU batches read model weights once per
//! batch instead of once per item. Embedding is blocking; the caller owns
//! the thread and its QoS.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use ondevice_coreml::{
    BucketModel, DataType, Dim, Function, Input, Inputs, Manifest, Model, Prediction, Sequence,
    Tensor, f16,
};
use repo_search_core::UnitVector;
use serde::Deserialize;
use tokenizers::Tokenizer;

pub use ondevice_coreml::{ComputeUnits, GpuBlocked, HeadroomMonitor, gpu_headroom};

/// The token-id input: `int32 [batch, length]`.
const INPUT_IDS: &str = "input_ids";

/// The attention-mask input: `float16 [batch, length]`, one over the tokens.
const ATTENTION_MASK: &str = "attention_mask";

/// A [`CoreMlEmbedder`] or [`Encoder`] failure.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The model directory or Core ML failed.
    #[error(transparent)]
    Model(ondevice_coreml::Error),
    /// The manifest describes a model the embedder cannot drive.
    #[error("the model is not an embedding model: {0}")]
    Contract(&'static str),
    /// `tokenizer.json` failed to load, or encoding failed.
    #[error("tokenizer: {0}")]
    Tokenizer(#[from] Box<dyn std::error::Error + Send + Sync>),
    /// The tokenizer has no `<pad>` token.
    #[error("tokenizer has no <pad> token")]
    NoPadToken,
    /// The tokenizer's vocabulary does not fit the `int32` model input.
    #[error("tokenizer vocabulary exceeds i32::MAX")]
    VocabTooLarge,
    /// A token id does not fit the `int32` model input.
    #[error("token id {0} exceeds i32::MAX")]
    TokenIdTooLarge(u32),
    /// The embedding's element count differs from the manifest.
    #[error("embedding has {got} elements, expected {want}")]
    EmbeddingDim {
        /// What the model produced.
        got: usize,
        /// What the manifest declared.
        want: usize,
    },
    /// The input exceeded the largest bucket; for documents that is a chunker
    /// bug (the chunker guarantees the cap), so this fails loudly.
    #[error("input has {tokens} tokens, over the {max}-token cap")]
    TooLong {
        /// Tokens in the input.
        tokens: usize,
        /// Largest bucket length.
        max: usize,
    },
    /// GPU compute units were requested without [`gpu_headroom`].
    #[error("GPU compute units unavailable: {0}")]
    GpuBlocked(#[from] GpuBlocked),
}

impl From<ondevice_coreml::Error> for Error {
    fn from(error: ondevice_coreml::Error) -> Self {
        match error {
            ondevice_coreml::Error::TooLong { len, max } => Self::TooLong { tokens: len, max },
            error => Self::Model(error),
        }
    }
}

/// Optional batched GPU functions declared in `manifest.json` alongside the
/// single-item `functions` map.
#[derive(Debug, Deserialize)]
struct ManifestExtra {
    #[serde(default)]
    batch_functions: Option<BatchFunctionsSpec>,
}

/// Static-batch Core ML functions sharing the model's weight blob.
#[derive(Debug, Deserialize)]
struct BatchFunctionsSpec {
    batch_size: usize,
    functions: BTreeMap<String, usize>,
}

/// Loaded static-batch GPU functions, ascending by sequence length.
struct BatchFunctions {
    batch_size: usize,
    /// `(sequence_len, function)` sorted ascending by `sequence_len`.
    functions: Vec<(usize, Function)>,
}

/// Locates the unique `*.mlmodelc` bundle inside `dir`.
fn compiled_bundle(dir: &Path) -> Result<PathBuf, Error> {
    let entries = std::fs::read_dir(dir).map_err(|source| {
        Error::Model(ondevice_coreml::Error::Io {
            path: dir.into(),
            source,
        })
    })?;
    let mut bundles = Vec::new();
    for entry in entries {
        let path = entry
            .map_err(|source| {
                Error::Model(ondevice_coreml::Error::Io {
                    path: dir.into(),
                    source,
                })
            })?
            .path();
        if path.extension().is_some_and(|ext| ext == "mlmodelc") {
            bundles.push(path);
        }
    }
    if bundles.len() != 1 {
        return Err(Error::Model(ondevice_coreml::Error::ModelDir(dir.into())));
    }
    Ok(bundles.remove(0))
}

/// Loads optional `[B, L]` batch functions for GPU execution from `dir/manifest.json`.
fn load_batch_functions(dir: &Path, units: ComputeUnits) -> Result<Option<BatchFunctions>, Error> {
    if !matches!(units, ComputeUnits::CpuAndGpu) {
        return Ok(None);
    }
    let manifest_path = dir.join("manifest.json");
    let bytes = std::fs::read(&manifest_path).map_err(|source| {
        Error::Model(ondevice_coreml::Error::Io {
            path: manifest_path.clone(),
            source,
        })
    })?;
    let extra: ManifestExtra = serde_json::from_slice(&bytes).map_err(|source| {
        Error::Model(ondevice_coreml::Error::Manifest {
            path: manifest_path,
            source,
        })
    })?;
    let Some(spec) = extra.batch_functions else {
        return Ok(None);
    };
    if spec.batch_size < 2 || spec.functions.is_empty() {
        return Err(Error::Contract(
            "batch_functions must declare batch_size >= 2 and at least one function",
        ));
    }
    let mut entries: Vec<(usize, String)> = spec
        .functions
        .into_iter()
        .map(|(name, len)| (len, name))
        .collect();
    entries.sort_unstable_by_key(|(len, _)| *len);
    if entries[0].0 == 0 || entries.windows(2).any(|w| w[0].0 == w[1].0) {
        return Err(Error::Contract(
            "batch_functions lengths must be positive and distinct",
        ));
    }
    let model = Model::open(compiled_bundle(dir)?)?;
    let mut functions = Vec::with_capacity(entries.len());
    for (len, name) in entries {
        let function = model.function(Some(&name), units)?;
        functions.push((len, function));
    }
    Ok(Some(BatchFunctions {
        batch_size: spec.batch_size,
        functions,
    }))
}

/// The embedding output's name and width, once `manifest` is checked
/// against what the embedder feeds and reads.
fn contract(manifest: &Manifest) -> Result<(String, usize), Error> {
    let typed = |name: &str, data_type: DataType| {
        manifest
            .inputs()
            .get(name)
            .is_some_and(|spec| spec.data_type == data_type)
    };
    if !typed(INPUT_IDS, DataType::Int32) || !typed(ATTENTION_MASK, DataType::Float16) {
        return Err(Error::Contract(
            "the inputs are not int32 input_ids and float16 attention_mask",
        ));
    }
    let mut outputs = manifest.outputs().iter();
    let (Some((name, spec)), None) = (outputs.next(), outputs.next()) else {
        return Err(Error::Contract("expected exactly one output"));
    };
    match (spec.data_type, spec.shape.as_slice()) {
        (DataType::Float16, [Dim::Fixed(1), Dim::Fixed(dim)]) => Ok((name.clone(), *dim)),
        _ => Err(Error::Contract("the output is not float16 [1, dim]")),
    }
}

/// Embeds token ids through the compiled multifunction Core ML model.
pub struct CoreMlEmbedder {
    model: BucketModel,
    /// True `[B, L]` batch functions when opened on [`ComputeUnits::CpuAndGpu`]
    /// and declared by the archive manifest.
    batch_fns: Option<BatchFunctions>,
    pad: i32,
    /// The single declared output's feature name.
    embedding: String,
    dim: usize,
    /// Reusable `int32` token-id buffer across calls.
    ids_buf: Vec<i32>,
    /// Reusable `float16` mask buffer for true `[B, L]` GPU batches.
    batch_mask_buf: Vec<f16>,
    /// Prefilled `f16::ONE` attention mask up to the largest bucket, sliced
    /// without allocation on every call.
    ones: Box<[f16]>,
}

/// Turns request text into token ids: the model's tokenizer loaded without
/// the compiled model, capped at the largest bucket.
pub struct Encoder {
    tokenizer: Tokenizer,
    /// Ascending.
    buckets: Box<[usize]>,
}

impl Encoder {
    /// Loads `tokenizer.json` and `manifest.json` from the model directory;
    /// the compiled model is not needed for encoding.
    ///
    /// # Errors
    ///
    /// The manifest and tokenizer failures of [`CoreMlEmbedder::open`].
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, Error> {
        let dir = dir.as_ref();
        let manifest = Manifest::load(dir)?;
        contract(&manifest)?;
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))?;
        Ok(Self {
            tokenizer,
            buckets: manifest.functions().iter().map(|f| f.len).collect(),
        })
    }

    /// The model's bucket lengths in tokens, ascending.
    pub fn buckets(&self) -> &[usize] {
        &self.buckets
    }

    /// Encodes `text` with special tokens on.
    ///
    /// # Errors
    ///
    /// [`Error::TooLong`] when the encoding exceeds the largest bucket, and
    /// [`Error::Tokenizer`] when encoding fails.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        let ids = self.tokenizer.encode_fast(text, true)?.get_ids().to_vec();
        let max = self.buckets[self.buckets.len() - 1];
        if ids.len() > max {
            return Err(Error::TooLong {
                tokens: ids.len(),
                max,
            });
        }
        Ok(ids)
    }
}

impl CoreMlEmbedder {
    /// Loads the model directory (the extracted archive: `*.mlmodelc`,
    /// `tokenizer.json`, `manifest.json`) for `units`.
    ///
    /// # Errors
    ///
    /// `GpuBlocked` when `units` is [`ComputeUnits::CpuAndGpu`] without
    /// [`gpu_headroom`]; the model, manifest-contract and tokenizer failures
    /// above.
    pub fn open(dir: impl AsRef<Path>, units: ComputeUnits) -> Result<Self, Error> {
        if let ComputeUnits::CpuAndGpu = units {
            gpu_headroom()?;
        }
        let dir = dir.as_ref();
        let model = BucketModel::open(dir, units)?;
        let (embedding, dim) = contract(model.manifest())?;
        let batch_fns = load_batch_functions(dir, units)?;
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))?;
        if tokenizer.get_vocab_size(true) > i32::MAX as usize {
            return Err(Error::VocabTooLarge);
        }
        let pad = i32::try_from(tokenizer.token_to_id("<pad>").ok_or(Error::NoPadToken)?)
            .expect("vocab fits i32");
        let max_len = model
            .manifest()
            .functions()
            .iter()
            .map(|f| f.len)
            .max()
            .unwrap_or(0);
        let batch_cap = batch_fns.as_ref().map_or(0, |bf| bf.batch_size * max_len);
        Ok(Self {
            model,
            batch_fns,
            pad,
            embedding,
            dim,
            ids_buf: Vec::with_capacity(batch_cap.max(max_len)),
            batch_mask_buf: Vec::with_capacity(batch_cap),
            ones: vec![f16::ONE; max_len].into_boxed_slice(),
        })
    }

    /// The bucket sequence lengths, ascending.
    pub fn buckets(&self) -> impl Iterator<Item = usize> + '_ {
        self.model.manifest().functions().iter().map(|f| f.len)
    }

    /// Embeds already-tokenized prompt text: `ids` are token ids of a string
    /// the prompt format already produced (document or query prompt), routed
    /// to the smallest bucket that holds them.
    ///
    /// # Errors
    ///
    /// [`Error::TooLong`] when `ids` exceeds the largest bucket, and the Core
    /// ML failures above.
    pub fn embed_tokens(&mut self, ids: &[u32]) -> Result<UnitVector, Error> {
        let max = self.ones.len();
        if ids.len() > max {
            return Err(Error::TooLong {
                tokens: ids.len(),
                max,
            });
        }
        self.ids_buf.clear();
        for &id in ids {
            self.ids_buf
                .push(i32::try_from(id).map_err(|_| Error::TokenIdTooLarge(id))?);
        }
        let ids_input = Sequence {
            name: INPUT_IDS,
            values: &self.ids_buf,
            pad: self.pad,
        };
        let mask_input = Self::mask(&self.ones[..self.ids_buf.len()]);
        let prediction = self.model.predict(&[&ids_input, &mask_input])?;
        self.read(&prediction)
    }

    /// One Core ML batch prediction over already-tokenized inputs, padded to
    /// the smallest bucket that holds the longest. When opened on the GPU
    /// with `[B, L]` batch functions, executes each chunk of up to `B` inputs
    /// in a single Core ML forward pass so weights are read once per batch.
    ///
    /// # Errors
    ///
    /// [`Error::TooLong`] when an input exceeds the largest bucket, and the
    /// Core ML failures above.
    pub fn embed_tokens_batch(&mut self, ids: &[Vec<u32>]) -> Result<Vec<UnitVector>, Error> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let max = self.ones.len();
        for item in ids {
            if item.len() > max {
                return Err(Error::TooLong {
                    tokens: item.len(),
                    max,
                });
            }
        }
        if ids.len() >= 2 && self.batch_fns.is_some() {
            let batch_size = self.batch_fns.as_ref().expect("checked").batch_size;
            let mut out = Vec::with_capacity(ids.len());
            for chunk in ids.chunks(batch_size) {
                if chunk.len() == 1 {
                    out.push(self.embed_tokens(&chunk[0])?);
                    continue;
                }
                let longest = chunk.iter().map(Vec::len).max().unwrap_or(0);
                let fn_index = self
                    .batch_fns
                    .as_ref()
                    .expect("checked")
                    .functions
                    .iter()
                    .position(|(len, _)| *len >= longest);
                if let Some(index) = fn_index {
                    self.run_static_batch(index, chunk, &mut out)?;
                } else {
                    out.extend(self.embed_batch_fallback(chunk)?);
                }
            }
            return Ok(out);
        }
        self.embed_batch_fallback(ids)
    }

    /// Runs `chunk` (`2..=batch_size`) through the `index`-th `[B, L]` static
    /// batch function, padding unused batch rows with a valid single-token mask
    /// and reading only the first `chunk.len()` embeddings.
    fn run_static_batch(
        &mut self,
        index: usize,
        chunk: &[Vec<u32>],
        out: &mut Vec<UnitVector>,
    ) -> Result<(), Error> {
        let (batch_size, bucket_len) = {
            let bf = self.batch_fns.as_ref().expect("batch functions loaded");
            (bf.batch_size, bf.functions[index].0)
        };
        let total = batch_size * bucket_len;
        self.ids_buf.clear();
        self.ids_buf.reserve(total);
        self.batch_mask_buf.clear();
        self.batch_mask_buf.reserve(total);

        for item in chunk {
            for &id in item {
                self.ids_buf
                    .push(i32::try_from(id).map_err(|_| Error::TokenIdTooLarge(id))?);
            }
            self.ids_buf
                .extend(std::iter::repeat_n(self.pad, bucket_len - item.len()));
            self.batch_mask_buf
                .extend(std::iter::repeat_n(f16::ONE, item.len()));
            self.batch_mask_buf
                .extend(std::iter::repeat_n(f16::ZERO, bucket_len - item.len()));
        }
        // Pad trailing unused batch rows with `<pad>` and a single `1.0` mask
        // entry so mean-pooling never divides by zero.
        for _ in chunk.len()..batch_size {
            self.ids_buf
                .extend(std::iter::repeat_n(self.pad, bucket_len));
            self.batch_mask_buf.push(f16::ONE);
            self.batch_mask_buf
                .extend(std::iter::repeat_n(f16::ZERO, bucket_len - 1));
        }

        let shape = [batch_size, bucket_len];
        let ids_tensor = Tensor::<i32>::from_slice(&shape, &self.ids_buf)?;
        let mask_tensor = Tensor::<f16>::from_slice(&shape, &self.batch_mask_buf)?;
        let mut inputs = Inputs::new();
        inputs.insert(INPUT_IDS, &ids_tensor)?;
        inputs.insert(ATTENTION_MASK, &mask_tensor)?;

        let prediction = self
            .batch_fns
            .as_mut()
            .expect("batch functions loaded")
            .functions[index]
            .1
            .predict(&inputs)?;
        let embedding = prediction.tensor::<f16>(&self.embedding)?.read();
        let expected = batch_size * self.dim;
        if embedding.data().len() != expected {
            return Err(Error::EmbeddingDim {
                got: embedding.data().len(),
                want: expected,
            });
        }
        for row in embedding.data().chunks_exact(self.dim).take(chunk.len()) {
            out.push(UnitVector::normalize(
                row.iter().map(|v| v.to_f32()).collect(),
            ));
        }
        Ok(())
    }

    /// Fallback batch path using `BucketModel::predict_batch` over `[1, L]`
    /// functions (used on ANE or archives without `batch_functions`).
    fn embed_batch_fallback(&mut self, ids: &[Vec<u32>]) -> Result<Vec<UnitVector>, Error> {
        let total: usize = ids.iter().map(Vec::len).sum();
        self.ids_buf.clear();
        self.ids_buf.reserve(total);
        let mut ranges = Vec::with_capacity(ids.len());
        for item in ids {
            let start = self.ids_buf.len();
            for &id in item {
                self.ids_buf
                    .push(i32::try_from(id).map_err(|_| Error::TokenIdTooLarge(id))?);
            }
            ranges.push(start..self.ids_buf.len());
        }
        let ids_inputs: Vec<Sequence<'_, i32>> = ranges
            .iter()
            .map(|range| Sequence {
                name: INPUT_IDS,
                values: &self.ids_buf[range.clone()],
                pad: self.pad,
            })
            .collect();
        let mask_inputs: Vec<Sequence<'_, f16>> = ranges
            .iter()
            .map(|range| Self::mask(&self.ones[..range.len()]))
            .collect();
        let items: Vec<[&dyn Input; 2]> = ids_inputs
            .iter()
            .zip(&mask_inputs)
            .map(|(ids, mask)| [ids as &dyn Input, mask as &dyn Input])
            .collect();
        let batch: Vec<&[&dyn Input]> = items.iter().map(|item| item.as_slice()).collect();
        let predictions = self.model.predict_batch(&batch)?;
        predictions
            .iter()
            .map(|prediction| self.read(prediction))
            .collect()
    }

    /// The attention-mask input over `mask`'s ones, padded with zeros.
    fn mask(mask: &[f16]) -> Sequence<'_, f16> {
        Sequence {
            name: ATTENTION_MASK,
            values: mask,
            pad: f16::ZERO,
        }
    }

    /// The prediction's embedding, normalized.
    fn read(&self, prediction: &Prediction) -> Result<UnitVector, Error> {
        let embedding = prediction.tensor::<f16>(&self.embedding)?.read();
        if embedding.data().len() != self.dim {
            return Err(Error::EmbeddingDim {
                got: embedding.data().len(),
                want: self.dim,
            });
        }
        Ok(UnitVector::normalize(
            embedding.data().iter().map(|v| v.to_f32()).collect(),
        ))
    }
}
