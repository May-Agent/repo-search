# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.0.12](https://github.com/May-Agent/repo-search/compare/core/v0.0.11...core/v0.0.12) - 2026-12-12

### Other

- *(core,coreml,server)* [**breaking**] add len_32/len_64 Core ML buckets and true batched GPU functions
- Merge pull request #265 from May-Agent/perf-onnx-trt
- *(ort)* build text-only fp16 ONNX archive with zero-copy 5D GQA
- add pre-tokenized binary transport between daemon and server
- *(core,daemon)* index chunk filters, cache reconciler state, and batch query embeddings
- Merge pull request #258 from May-Agent/perf/store-knn-search
- Merge pull request #255 from May-Agent/perf/throughput-and-latency
- Merge pull request #257 from May-Agent/perf/embed-pipeline
- *(core,daemon)* optimize SQLite store, vector I/O, KNN scan, and lazy retrieval
- *(embed,daemon)* optimize ORT, Core ML, and daemon embedding pipeline
- *(core,daemon)* streamline scan, chunking and token counting
- *(cli,daemon)* avoid binary hashing, git spawns, and dir scans on warm searches

## [0.0.11](https://github.com/May-Agent/repo-search/compare/core/v0.0.10...core/v0.0.11) - 2026-11-17

### Other

- *(store)* rank with the built-in bm25() and drop the exact_bm25 statistics
- *(deps)* upgrade every dependency to its latest release

## [0.0.10](https://github.com/May-Agent/repo-search/compare/core/v0.0.9...core/v0.0.10) - 2026-11-07

### Added

- *(embed)* [**breaking**] size the indexing window and runs from the server's devices

### Other

- *(core)* pin the ONNX archive with MatMul -> Split unfused
- move the model store and Core ML runtime onto ondevice

## [0.0.9](https://github.com/May-Agent/repo-search/compare/core/v0.0.8...core/v0.0.9) - 2026-11-05

### Added

- seed a clone's index from its origin and never return stale chunks

## [0.0.8](https://github.com/May-Agent/repo-search/compare/core/v0.0.7...core/v0.0.8) - 2026-11-04

### Added

- *(ort)* make fp16 the default ONNX archive
- *(ort)* serve the fp16 archive whenever an NVIDIA GPU is present

## [0.0.7](https://github.com/May-Agent/repo-search/compare/core/v0.0.6...core/v0.0.7) - 2026-11-01

### Added

- *(search)* fold identical-content hits into one result
- *(search)* note the wait command when the index is incomplete
- *(reconcile)* index only git-tracked files

### Fixed

- *(chunk)* check doc split parts at their emitted range
- *(writer)* a full disk drops the write instead of killing the daemon

### Other

- Merge pull request #175 from May-Agent/fix/169-incomplete-note
- Merge pull request #174 from May-Agent/fix/171-writes-dont-crash
- *(search)* reconcile before embedding a newly tracked file

## [0.0.6](https://github.com/May-Agent/repo-search/compare/core/v0.0.5...core/v0.0.6) - 2026-10-31

### Added

- fp16 ONNX archive for NVIDIA hosts

### Fixed

- *(embed)* refused inputs never mark a chunk committed and never panic

## [0.0.5](https://github.com/May-Agent/repo-search/compare/core/v0.0.4...core/v0.0.5) - 2026-10-30

### Added

- packaged ONNX model, auto-download, and EP selection on non-macOS
- per-platform MODEL_ID so the Linux daemon accepts the ONNX server

## [0.0.4](https://github.com/May-Agent/repo-search/compare/core/v0.0.3...core/v0.0.4) - 2026-10-29

### Added

- document collections indexed for caller-supplied documents

## [0.0.3](https://github.com/May-Agent/repo-search/compare/core/v0.0.2...core/v0.0.3) - 2026-10-29

### Added

- build the library on Linux
- *(daemon)* seed a new worktree's index from a sibling
- *(server)* standard embeddings API and search --server
- *(core)* model card, prompt template and embeddings wire types
- *(daemon)* keep the index in the per-user state dir

### Fixed

- *(core)* gate the test re-export on the tests that use it
- *(core)* rank keywords by exact BM25 statistics
- *(search)* break score ties by content hash, not load order
- *(daemon)* run a waited or freshly seeded worktree's work at stage-1 urgency
- *(deps)* move tokio and pulldown-cmark to their patched releases

### Other

- Merge remote-tracking branch 'origin/dev' into fix/bm25-stats
- *(reconcile)* make an atomic save the way an editor does
- Merge remote-tracking branch 'origin/dev' into feat/linux-daemon
- Merge pull request #115 from May-Agent/fix/seed-stall
- Merge remote-tracking branch 'origin/dev' into feat/linux-daemon
- size thread pools from the CPU count
- drop the in-process embedder API
- Merge remote-tracking branch 'origin/dev' into feat/embedding-server
- *(qos)* hold an override while the worker demotes itself
- Merge remote-tracking branch 'origin/dev' into feat/embedding-server

## [0.0.2](https://github.com/May-Agent/repo-search/compare/core/v0.0.1...core/v0.0.2) - 2026-10-21

### Fixed

- *(core)* fingerprint the grammars from the crate's own manifest

## [0.0.1](https://github.com/May-Agent/repo-search/compare/core/v0.0.0...core/v0.0.1) - 2026-10-21

### Added

- the search CLI client
- *(core)* retrieval, fusion and output
- *(core)* documentation and configuration chunkers behind a file-level chunker trait
- *(core)* incremental worktree reconcile with freshness report
- *(core)* int8 KNN with fp16 re-rank and flat-file vector cache
- *(core)* tree-sitter based Rust chunker
- *(core)* per-worktree index store and shared vector cache
- workspace scaffold, CI and release tooling

### Fixed

- *(daemon)* keep a search's on-the-spot chunks away from the indexers
- make a no-change barrier cost nothing per pending chunk
- *(core)* budget selection takes one chunk per file per pass
- *(core)* satisfy clippy 1.99 in the vector cache

### Other

- *(daemon)* take a resync's missing set from the reconciler's books
- *(daemon)* answer vector search and status from the reconciler's books
- *(reconcile)* keep coverage bookkeeping between barriers
- Merge pull request #57 from May-Agent/fix/stale-multi-member
- Rebuild chunk text the way it was written when checking for staleness
- Keep Background-QoS daemon tests from starving on a loaded host
- Assemble the daemon: model loader, registry, worktree owners and watcher
- Schedule all embedding work through one actor
- Merge remote-tracking branch 'origin/dev' into feat/daemon
- Keep ignored files indexed across searches with and without --include-ignored
- Share one embedding service between search and indexing
- Merge origin/dev into feat/record-unchunkable
- Record files that fail to chunk instead of re-parsing them every pass
- Re-chunk an index built by a different chunker
- Gate the cap test file on the JavaScript chunker
- Estimate the cap's cut from one encode before probing it
- Cap chunks at 512 model tokens with signature-prefixed split parts
- Merge origin/dev
- Add Swift, TypeScript, JavaScript, Python, C, C++ and Go chunkers
- Merge origin/dev into feat/doc-config-chunkers
- *(core)* answer reconcile coverage from the index without reading vectors
- *(core)* drop the unused half dependency
- Merge origin/dev into feat/knn
- Merge origin/dev into feat/knn
- Merge origin/dev into feat/chunker
