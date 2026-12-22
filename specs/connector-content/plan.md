# CONN-VECTOR-MCP-CONNECTOR-CONTENT — Implementation plan

Governing spec: [spec.md](spec.md). Rows: [requirements.md](requirements.md).

## Summary

Every server of the `vector_mcp` package serves the packaged skills, prompts, ontology and release report through the content helpers of `scion-sdk`. The live caller is the `vector-mcp` console script.

## Technical Context

- **Language/Version**: Python 3.14 (floor 3.12)
- **Primary Dependencies**: scion-sdk[mcp]>=0.17.1,<0.18; fastmcp
- **Storage**: N/A, the packaged content is read-only
- **Testing**: pytest; each row names the proving test as `path::name`
- **Target Platform**: Linux container and stdio or streamable HTTP MCP clients
- **Project Type**: connector
- **Performance Goals**: N/A, the vendor service sets the latency
- **Constraints**: vendor calls go through the SDK governed client; no connector-local transport
- **Scale/Scope**: 3 rows

## Constitution Check

- Organization constitution, spec-first change: pass. Every behaviour is a row of this spec with a bound test.
- Repository article R-I, connector scope: pass. The rows stay inside this connector and reuse the SDK for shared capabilities.

## Project Structure

- `pyproject.toml` (existing)
- `vector_mcp/__init__.py` (existing)
- `vector_mcp/mcp_server.py` (existing)
- `vector_mcp/connector_sources.py` (existing)
- `tests/test_default_content_surfaces.py` (existing)

## Phase 0: Research

No unknowns. Every row names its code and test; the caller chain of each row was read from the code.

## Phase 1: Design

The rows are delivered in place; the design is the caller chain below.

Owner: vector-mcp owns its packaged content and the record field that carries the collection key; scion-sdk owns the content helpers, the release report and the link contract.

Cohesion: `vector_mcp/mcp_server.py` builds the server, `vector_mcp/connector_sources.py` declares the ingest source, and the content directories hold data only.

Dependency direction: the connector depends on scion-sdk only; nothing in it imports the engine or arbora.

Interface depth: `get_mcp_instance` passes one `ConnectorContent` to `create_mcp_server`; the SDK registers every skill, prompt, ontology file and the release report behind that one argument.

Special cases: none; the server name holds no space, so each prompt address is a valid IRI without an escape.

State: none; the content is read from the installed package.

Environment: no new environment variable.

## Phase 2: Task approach

`tasks.md` holds one task per row, producer first. A task is checked when its `Spec:` trailer is on the default branch.

## Complexity Tracking

None. The constitution check passed.

## Build contract

The repository pre-commit hooks apply, and `uv run pytest tests` runs the proving tests. A change adds no scanner suppression and no duplicate implementation of an SDK helper.

## Production caller chain

- `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R001`: `vector-mcp` in `pyproject.toml` runs `vector_mcp.mcp_server:mcp_server`, which builds its server in `get_mcp_instance` with the package's `ConnectorContent`; a server built from the `scion_sdk.connector` entry point `vector_mcp:connector` lists the same content.
- `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R003`: connector-sync loads `vector_mcp/connector_sources.py`, whose `vector-collections` source carries the anchor edge of each collection.

## Cross-repo seams

- SCION-SOURCE-INGEST-R926.9 -> CONN-VECTOR-MCP-CONNECTOR-CONTENT-R003: the link contract `code-data-link` of the SDK; the contract document is contracts/code-data-link.md.
