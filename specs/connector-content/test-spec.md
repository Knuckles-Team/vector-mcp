# CONN-VECTOR-MCP-CONNECTOR-CONTENT — Test specification

Governing spec: [spec.md](spec.md).

| Test ID | Requirement | Proving test | Expected observation |
|---|---|---|---|
| T-001 | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R001` | `tests/test_default_content_surfaces.py::test_default_content_surfaces`, `tests/test_default_content_surfaces.py::test_the_installed_wheel_serves_its_release_report`, `tests/test_ontology_one_schema.py` | `resources/list` includes `skill://` and `ontology://`; `prompts/list` includes each packaged prompt; the installed wheel's server answers `connector://release`. |

## Negative and boundary cases

Each proving test above includes the refusal or error case that its row names. A vendor outage or an unauthorised call must return the SDK typed error.

## Quality and release proof

Run `uv run pytest tests` and `pre-commit run --all-files` from the repository root. A planned test is added by the code change that lands the row.

## Row test entries

- `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R002`: `tests/test_scion_0_17.py::test_the_scion_sdk_0_17_line_is_served` — parses pyproject.toml, asserts every scion-sdk requirement holds >=0.17.1,<0.18, reads uv.lock for a resolved 0.17.x scion-sdk, and imports the SDK RefusalError the served refusals ride on.
- `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R003`: `tests/test_link_emission.py::test_a_collection_carries_the_normalized_key_of_its_store_and_name`, `tests/test_link_emission.py::test_an_unusable_key_refuses_one_edge_not_the_run`, `tests/test_link_emission.py::test_the_collection_source_declares_the_anchor_edge` (the emitted record carries the edge with the contract and role, the key normalizes through the contract, and a record with an unusable key yields a counted per-edge refusal that does not fail the run), `tests/test_served_declaration.py::test_the_served_declaration_carries_the_declared_edges`

## Failure modes

| Row | Invalid input | Missing dependency | Concurrency or race | Partial failure | Retry and idempotency | Timeout or limit | Authz boundary | Upgrade, migration, rollback |
|---|---|---|---|---|---|---|---|---|
| `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R001` | n/a: the listings take no input | n/a: the content ships in the package itself | n/a: the content is read-only package data | n/a: one listing is answered whole or not at all | n/a: a listing is a pure read | n/a: no I/O beyond the package files | n/a: the content is public package data and the transport admits the caller | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R001` (the release report names the installed version, read from the wheel) |
| `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R002` | n/a: the row reads a manifest and a lock, it takes no input | n/a: the dependency set is fixed by pyproject.toml | n/a: resolution is single-threaded at build time | n/a: the manifest and the lock resolve whole or not at all | n/a: reading them is a pure read | n/a: no I/O beyond the local files | n/a: the row holds no credential | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R002` (the bound test fails when a pin leaves the 0.17 line or the lock resolves another line) |
| `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R003` | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R003` (a value that is no usable key refuses that one edge with LINK_KEY_INVALID; the run completes) | n/a: the key function ships in the pinned scion-sdk | n/a: the key is a pure function of the record's field | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R003` (a refused key leaves the record and its other edges in the batch) | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R003` (the key node id is a function of the contract and the normalized key, so a replay mints the same node) | n/a: the key is computed in process, no I/O | n/a: the edge reads a field of the record the read already returned | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R003` (the floor moves to scion-sdk 0.17, which carries the contract) |
