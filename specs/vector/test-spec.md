# VECTOR — Test specification

Governing spec: [spec.md](spec.md).

| Test ID | Requirement | Proving test | Expected observation |
|---|---|---|---|
| T-001 | `VECTOR-R001` | covered by the child rows | Integration tests pass dimension validation for each supported provider. |
| T-002 | `VECTOR-R001.1` | `tests/test_protocol_compliance.py::test_index_schema_matches_embedding_dimension` (planned) | `test_protocol_compliance.py` verifies schema against medulla, qdrant, postgresql, and mongodb. |
| T-003 | `VECTOR-R001.2` | `tests/test_vector_search.py::test_semantic_search_succeeds` (planned) | `test_vector_search.py::test_semantic_search_succeeds` validates query result shape and ranking. |
| T-004 | `VECTOR-R001.3` | `tests/test_mcp_server.py::test_vector_search_tools` | `test_mcp_server.py::test_vector_search_tool` traces call from MCP to provider. |
| T-005 | `VECTOR-R001.4` | `tests/test_error_handling.py::test_dimension_mismatch_and_unsupported_profile_are_typed_refusals` (planned) | `test_error_handling.py` verifies error type and message for each condition. |
| T-006 | `VECTOR-R001.5` | `tests/test_protocol_compliance.py::test_full_real_call_path` (planned) | `test_protocol_compliance.py::test_full_real_call_path` covers medulla (default), postgresql, qdrant, mongodb. |
| T-007 | `VECTOR-R001.6` | `tests/test_mcp_server.py::test_vector_search_tool` (planned) | Full path test passes for each declared profile. |
| T-008 | `VECTOR-R001.7` | `tests/test_store_extras.py::test_store_extras_come_from_the_sdk` | `tests/test_store_extras.py::test_store_extras_come_from_the_sdk` passes. |

## Negative and boundary cases

Each proving test above includes the refusal or error case that its row names. A vendor outage or an unauthorised call must return the SDK typed error.

## Quality and release proof

Run `uv run pytest tests` and `pre-commit run --all-files` from the repository root. A planned test is added by the code change that lands the row.

## Row test entries

- `VECTOR-R001.8`: `tests/test_couchbase_backend.py::test_new_collection_waits_for_the_end_of_a_rebalance` observes that the call returns after the server's rebalance answer has ended; the refusal and the other error have their own tests in the same file.
- `VECTOR-R001.9`: planned L2 `tests/test_base_install.py::test_the_base_install_serves_search_without_the_document_library`.

## Failure modes

| Row | Invalid input | Missing dependency | Concurrency or race | Partial failure | Retry and idempotency | Timeout or limit | Authz boundary | Upgrade, migration, rollback |
|---|---|---|---|---|---|---|---|---|
| `VECTOR-R001.8` | n/a: the collection name is checked before any call | VECTOR-R001.8 (an index service that stays unavailable ends in the refusal) | n/a: the index statement is `IF NOT EXISTS`, so two callers get the same index | VECTOR-R001.8 (another server error is refused at once) | n/a: a repeated create finds the collection and waits again | VECTOR-R001.8 (the number of attempts is fixed) | n/a: a refused credential keeps its own code | n/a: no stored data changes |
| `VECTOR-R001.9` | VECTOR-R001.9 (a document call without the extra is refused before it reads the file) | n/a: the row adds no dependency at run time | n/a: an import at run time | n/a: nothing is written | n/a: the install is the same each time | n/a: the row adds no bound | n/a: no right changes | VECTOR-R001.9 (an installation that reads documents names the extra after the upgrade) |
