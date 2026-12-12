"""Constants for the EmbeddingGemma 2 Core ML conversion pipeline."""

REPO_ID = "google/embeddinggemma-2"
REVISION = "914f7f89142e33e77833254d9c9b90c3cef7303b"
SHORT_REVISION = REVISION[:8]

BUCKETS = (32, 64, 128, 256, 512)
FUNCTION_PREFIX = "len_"
DEFAULT_FUNCTION = "len_128"

# True static-batch functions loaded for GPU execution; share the compiled
# model's single deduplicated weight blob.
BATCH_SIZE = 8
BATCH_BUCKETS = (64, 128, 256, 512)
BATCH_FUNCTION_PREFIX = f"batch{BATCH_SIZE}_len_"

EMBEDDING_DIM = 768
DOCUMENT_FORMAT = "title: {title} | text: {text}"
QUERY_FORMAT = "task: code retrieval | query: {query}"

# Dropping the all-zero sliding-window band mask and moving the bias-free
# embedding projection past pooling yields 2359/2363 ops on Neural Engine.
MIN_ANE_OPS = 2350
MIN_COSINE = 0.9995

SAMPLES_PER_BUCKET = 4

# Bucket lengths declared in the off-macOS ONNX archive's manifest.
ONNX_BUCKETS = (32, 64, 128, 256, 512)

# The exported fp16 graph matches the fp32 PyTorch reference; only fp16
# rounding may differ.
ONNX_MIN_COSINE = 0.9999