# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.0.12](https://github.com/May-Agent/repo-search/compare/coreml/v0.0.11...coreml/v0.0.12) - 2026-12-12

### Other

- *(core,coreml,server)* [**breaking**] add len_32/len_64 Core ML buckets and true batched GPU functions
- *(embed,daemon)* optimize ORT, Core ML, and daemon embedding pipeline

## [0.0.11](https://github.com/May-Agent/repo-search/compare/coreml/v0.0.10...coreml/v0.0.11) - 2026-11-17

### Other

- *(coreml)* migrate embedding to general inference runtime

## [0.0.10](https://github.com/May-Agent/repo-search/compare/coreml/v0.0.9...coreml/v0.0.10) - 2026-11-07

### Other

- move the model store and Core ML runtime onto ondevice

## [0.0.9](https://github.com/May-Agent/repo-search/compare/coreml/v0.0.8...coreml/v0.0.9) - 2026-11-05

### Other

- updated the following local packages: repo-search-core

## [0.0.8](https://github.com/May-Agent/repo-search/compare/coreml/v0.0.7...coreml/v0.0.8) - 2026-11-04

### Other

- updated the following local packages: repo-search-core

## [0.0.7](https://github.com/May-Agent/repo-search/compare/coreml/v0.0.6...coreml/v0.0.7) - 2026-11-01

### Other

- updated the following local packages: repo-search-core

## [0.0.6](https://github.com/May-Agent/repo-search/compare/coreml/v0.0.5...coreml/v0.0.6) - 2026-10-31

### Other

- updated the following local packages: repo-search-core

## [0.0.5](https://github.com/May-Agent/repo-search/compare/coreml/v0.0.4...coreml/v0.0.5) - 2026-10-30

### Other

- updated the following local packages: repo-search-core

## [0.0.4](https://github.com/May-Agent/repo-search/compare/coreml/v0.0.3...coreml/v0.0.4) - 2026-10-29

### Other

- updated the following local packages: repo-search-core

## [0.0.3](https://github.com/May-Agent/repo-search/compare/coreml/v0.0.2...coreml/v0.0.3) - 2026-10-29

### Added

- *(daemon)* tokenizer store and prompt-aware token counter
- *(server)* embedding server crate with the hardware scheduler
- *(core)* model card, prompt template and embeddings wire types

### Other

- drop the in-process embedder API

## [0.0.2](https://github.com/May-Agent/repo-search/compare/coreml/v0.0.1...coreml/v0.0.2) - 2026-10-21

### Other

- updated the following local packages: repo-search-core

## [0.0.1](https://github.com/May-Agent/repo-search/compare/coreml/v0.0.0...coreml/v0.0.1) - 2026-10-21

### Added

- workspace scaffold, CI and release tooling

### Other

- Schedule all embedding work through one actor
- Batch Core ML predictions and watch GPU headroom
- Share one embedding service between search and indexing
- Estimate the cap's cut from one encode before probing it
- Cap chunks at 512 model tokens with signature-prefixed split parts
- Add Core ML embedder with ANE and GPU instances
