# CONN-VECTOR-MCP-CONNECTOR-CONTENT — Test specification

Governing spec: [spec.md](spec.md).

| Test ID | Requirement | Proving test | Expected observation |
|---|---|---|---|
| T-001 | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R001` | `tests/test_default_content_surfaces.py::test_default_content_surfaces`, `tests/test_ontology_one_schema.py` | `resources/list` includes `skill://` and `ontology://`; `prompts/list` includes each packaged prompt. |
| T-002 | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R004` | `tests/test_agent_rows.py` | The prompt `vector-mcp-knowledge-librarian` has exactly one row and the row names only tools the prompt holds. |
| T-003 | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R005` | `tests/test_agent_rows.py` | The prompt `vector-mcp-operator` has exactly one row and the row names only tools the prompt holds. |
| T-004 | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R006` | `tests/test_agent_rows.py` | The prompt `vector-mcp-research-analyst` has exactly one row and the row names only tools the prompt holds. |
| T-005 | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R007` | `tests/test_connector_declaration.py::test_the_declaration_names_only_what_the_connector_serves` | Test: every named tool and parameter is served. |

## Negative and boundary cases

Each proving test above includes the refusal or error case that its row names. A vendor outage or an unauthorised call must return the SDK typed error.

## Quality and release proof

Run `uv run pytest tests` and `pre-commit run --all-files` from the repository root. A planned test is added by the code change that lands the row.

## Row test entries

- `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R002`: `tests/test_scion_sdk_served.py::test_the_installed_scion_sdk_satisfies_every_declared_requirement` — reads every scion-sdk requirement from pyproject.toml, asserts the installed scion-sdk satisfies each, and drives the SDK RefusalError the served refusals ride on.
- `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R003`: `tests/test_link_emission.py::test_a_collection_carries_the_normalized_key_of_its_store_and_name`, `tests/test_link_emission.py::test_an_unusable_key_refuses_one_edge_not_the_run`, `tests/test_link_emission.py::test_the_collection_source_declares_the_anchor_edge` (the emitted record carries the edge with the contract and role, the key normalizes through the contract, and a record with an unusable key yields a counted per-edge refusal that does not fail the run), `tests/test_served_declaration.py::test_the_served_declaration_carries_the_declared_edges`
- `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R007`: `tests/test_tool_effects.py::test_every_served_tool_states_read_only_destructive_or_an_effect` — builds the real server and asserts every tool states its effect.

## Failure modes

| Row | Invalid input | Missing dependency | Concurrency or race | Partial failure | Retry and idempotency | Timeout or limit | Authz boundary | Upgrade, migration, rollback |
|---|---|---|---|---|---|---|---|---|
| `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R002` | n/a: the row reads a manifest and the installed distribution, it takes no input | n/a: the dependency set is fixed by pyproject.toml | n/a: resolution is single-threaded at build time | n/a: an unsatisfied requirement fails the bound test whole | n/a: reading them is a pure read | n/a: no I/O beyond the local files | n/a: the row holds no credential | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R002` (the bound test fails when the installed scion-sdk leaves a declared range) |
| `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R003` | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R003` (a value that is no usable key refuses that one edge with LINK_KEY_INVALID; the run completes) | n/a: the key function ships in the pinned scion-sdk | n/a: the key is a pure function of the record's field | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R003` (a refused key leaves the record and its other edges in the batch) | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R003` (the key node id is a function of the contract and the normalized key, so a replay mints the same node) | n/a: the key is computed in process, no I/O | n/a: the edge reads a field of the record the read already returned | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R003` (the floor moves to scion-sdk 0.17, which carries the contract) |
| `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R004` | n/a: the declaration is authored code | n/a: it needs only the SDK | n/a: read once at start | n/a: built whole | n/a: deterministic | n/a: bounded | n/a: it gates certification only | n/a: older SDKs never import the module |
| `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R008` | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R008` (a served tool that states no effect fails the proving test) | n/a: the row declares a static table; it holds no runtime state | n/a: the row declares a static table; it holds no runtime state | n/a: the declaration and the served tools are read together by the proving test | n/a: reading a declaration is repeatable | n/a: the row sets no limit | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R008` (the effect declaration is what the caller's approval rules read) | n/a: removing the row restores the prior declaration |
| `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R009` | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R009` (a delete without approval is refused and never reaches the client) | n/a: the approval is single use and held by the SDK verifier | n/a: the approval is single use and held by the SDK verifier | n/a: the refusal and the approved call are separate steps of one test | n/a: a spent approval refuses `approval_spent` | n/a: the row sets no limit | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R009` (the refusal code names the missing approval) | n/a: removing the row restores the unguarded tool |
