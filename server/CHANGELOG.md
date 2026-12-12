# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.0.12](https://github.com/May-Agent/repo-search/compare/server/v0.0.11...server/v0.0.12) - 2026-12-12

### Other

- *(core,coreml,server)* [**breaking**] add len_32/len_64 Core ML buckets and true batched GPU functions
- add pre-tokenized binary transport between daemon and server
- *(embed,daemon)* optimize ORT, Core ML, and daemon embedding pipeline

## [0.0.11](https://github.com/May-Agent/repo-search/compare/server/v0.0.10...server/v0.0.11) - 2026-11-17

### Other

- *(deps)* upgrade every dependency to its latest release

## [0.0.10](https://github.com/May-Agent/repo-search/compare/server/v0.0.9...server/v0.0.10) - 2026-11-07

### Added

- *(embed)* [**breaking**] size the indexing window and runs from the server's devices

### Fixed

- keep socket paths within sun_path for any home

## [0.0.9](https://github.com/May-Agent/repo-search/compare/server/v0.0.8...server/v0.0.9) - 2026-11-05

### Fixed

- *(server)* end the server on a listener accept error and refuse unbound sockets
- *(server)* end the refusal drain on a listener error and complete startup listen

## [0.0.8](https://github.com/May-Agent/repo-search/compare/server/v0.0.7...server/v0.0.8) - 2026-11-04

### Other

- updated the following local packages: repo-search-core, repo-search-coreml

## [0.0.7](https://github.com/May-Agent/repo-search/compare/server/v0.0.6...server/v0.0.7) - 2026-11-01

### Other

- updated the following local packages: repo-search-core, repo-search-coreml

## [0.0.6](https://github.com/May-Agent/repo-search/compare/server/v0.0.5...server/v0.0.6) - 2026-10-31

### Other

- updated the following local packages: repo-search-core, repo-search-coreml

## [0.0.5](https://github.com/May-Agent/repo-search/compare/server/v0.0.4...server/v0.0.5) - 2026-10-30

### Other

- updated the following local packages: repo-search-core, repo-search-coreml

## [0.0.4](https://github.com/May-Agent/repo-search/compare/server/v0.0.3...server/v0.0.4) - 2026-10-29

### Added

- *(client)* move the daemon launcher into the client crate

## [0.0.3](https://github.com/May-Agent/repo-search/compare/server/v0.0.2...server/v0.0.3) - 2026-10-29

### Other

- updated the following local packages: repo-search-core, repo-search-coreml

## [0.0.2](https://github.com/May-Agent/repo-search/releases/tag/server/v0.0.2) - 2026-10-29

### Added

- *(daemon)* embed through the server over HTTP
- *(server)* standard embeddings API and search --server
- *(server)* embedding server crate with the hardware scheduler

### Fixed

- *(deps)* move tokio and pulldown-cmark to their patched releases
- *(server)* keep the headroom monitor for the server's lifetime

### Other

- Merge remote-tracking branch 'origin/dev' into feat/linux-daemon
- Merge remote-tracking branch 'origin/dev' into feat/linux-daemon
- size thread pools from the CPU count
- *(server)* wait for the urgent item to queue before opening the gate
- drop the in-process embedder API
