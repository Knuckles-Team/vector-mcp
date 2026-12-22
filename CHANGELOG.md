# Changelog

All notable changes to `vector-mcp` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Breaking
- `vector_create_collection` and `vector_add_documents` are served as writes that need an approval, as `vector_delete_collection` already was. A call without an approval is refused.

### Fixed
- Creating a Couchbase collection waits while the cluster rebalances, which a new cluster also does right after its first start. It failed with `couchbase_query_failed_5000` before.

## [3.3.10] - 2026-12-03

### Added
- Collection statistics and get-by-id tools; vector_dimension_mismatch refusal for supplied embeddings; bound the vector indexing and search rows to proving tests.
- `vector_collection_stats` and `vector_get_item` are served tools with contract steps, prompt and skill links.

## [3.3.9] - 2026-12-03

### Changed
- Require scion-sdk 0.14.1. The server starts under the SDK's served-security profile and its owner-approval check.

## [3.3.8] - 2026-11-06

### Changed
- Replaced the action-routed `vector_collection_management` and `vector_search` tools (and the local action splitter) with seven typed tools: `vector_create_collection`, `vector_add_documents`, `vector_delete_collection`, `vector_list_collections`, `vector_semantic_search`, `vector_lexical_search`, `vector_search`. Each tool now takes only its own arguments.
- Declared tool-use contracts, links, data locations and business roles; replaced the two non-agent prompts with an operator prompt and two business-role prompts; raised `scion-sdk` to `>=0.9.0` (including the chromadb extra).

## [3.3.7] - 2026-10-30

### Changed
- Require `scion-sdk>=0.6.4,<0.7.0`; `uv.lock` relocked.

## [3.3.4] - 2026-10-26

### Added
- Central spec-delivery Pages dashboard and the `vector-mcp-development` skill.

## [1.14.0] - 2026-05-22

### Added
- Initial CHANGELOG.md creation
- docs/concepts.md with CONCEPT ID registry

### Changed
- Standardized project structure per agent-packages ecosystem conventions
