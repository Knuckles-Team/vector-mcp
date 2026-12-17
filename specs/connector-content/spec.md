# CONN-VECTOR-MCP-CONNECTOR-CONTENT — The connector serves its packaged content

Owner: vector-mcp. Cross-repo IDs: `SCION-CONNECTOR-CONTROL-R071`, `SCION-CONNECTOR-CONTROL-R073`.

## Purpose and user stories

The `vector-mcp` server serves its packaged skills, prompts and ontology to any client, with no wiring of its own.

## Delivery mapping

Component: vector-mcp connector
Part: conn.data.vector-mcp — vector-mcp

Code: ../../vector_mcp/__init__.py

## Why a new spec

Searched `specs/` of `vector-mcp` with `git grep` for the terms of this spec. No other spec of this repository owns the capability, so this spec owns it.

## User Scenarios & Testing

### User Story 1 - Default content (Priority: P1)

The fleet operator and the engine rely on this behaviour of `vector-mcp`: `pyproject.toml` declares `vector-mcp` as the single `scion_sdk.connector` entry point. It is proven independently of the other stories.

**Acceptance Scenarios**:

1. **Given** the `vector-mcp` connector built from the default branch, **When** `tests/test_default_content_surfaces.py::test_default_content_surfaces` runs, **Then** `resources/list` includes `skill://` and `ontology://`; `prompts/list` includes each packaged prompt.

### Edge Cases

- The vendor service is unreachable or rejects the credential: the connector returns the SDK typed error and never a partial result.
- An argument outside the documented inputs is refused with the SDK typed refusal and causes no effect on the vendor service.

## Requirements

- **FR-001**: Default content. Rows: `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R001`.
- **FR-002**: Knowledge librarian agent: keep the vector collections complete, current and tidy. Rows: `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R004`.
- **FR-003**: Vector operator agent. Rows: `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R005`.
- **FR-004**: Research analyst agent: answer questions from indexed collections with ranked, cited chunks. Rows: `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R006`.

## Success Criteria

- **SC-001**: `resources/list` includes `skill://` and `ontology://`; `prompts/list` includes each packaged prompt. Rows: `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R001`.
- **SC-002**: The prompt `vector-mcp-knowledge-librarian` is named by exactly one row that states its outcome, tools, changes, approvals and refusals. Rows: `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R004`.
- **SC-003**: The prompt `vector-mcp-operator` is named by exactly one row that states its outcome, tools, changes, approvals and refusals. Rows: `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R005`.
- **SC-004**: The prompt `vector-mcp-research-analyst` is named by exactly one row that states its outcome, tools, changes, approvals and refusals. Rows: `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R006`.

## Assumptions

- The `vector-mcp` package keeps the entry point and module layout named in the rows.
- The shared SDK supplies the transport, authentication, retry and certification helpers the rows reuse.

## Cross-connector use cases

The vector collection classes join with the classes other fleet connectors serve through the shared key of the `code-data-link` contract.

### CQ-1 Which code reads a given table, collection or dataset?

- Join keys: sql-mcp serves DatabaseTable, vector-mcp serves VectorCollection, data-science-mcp serves Dataset; the repository index serves CodeSymbol
- OWL: CodeSymbol readsData LinkKey; DatabaseTable, VectorCollection and Dataset hasLinkKey LinkKey; core:readsData is derived over the shared key node
- SHACL: every data anchor carries exactly one hasLinkKey whose key matches its kind (table, topic or collection)
- UQL: SELECT ?s ?d WHERE { ?s core:readsData ?d }

### CQ-2 Which data stores hold the same logical table?

- Join keys: sql-mcp serves DatabaseTable, data-science-mcp serves Dataset, vector-mcp serves VectorCollection
- OWL: DatabaseTable hasLinkKey LinkKey; Dataset hasLinkKey LinkKey
- SHACL: two anchors of one logical name reach the same linkkey node id
- UQL: SELECT ?a ?b WHERE { ?a core:hasLinkKey ?k . ?b core:hasLinkKey ?k . FILTER(?a != ?b) }

### CQ-3 Which tables are tracked by a change-data-capture stream and read by code?

- Join keys: sql-mcp serves DatabaseTable, kafka-mcp serves CdcConnector, the repository index serves CodeSymbol
- OWL: CdcConnector tracksTable LinkKey; CodeSymbol readsData LinkKey; DatabaseTable hasLinkKey LinkKey
- SHACL: a table key matches table:<database>.<schema>.<table>
- UQL: SELECT ?t WHERE { ?c core:tracksTable ?t . ?s core:readsData ?t }

## Traceability

| Label | Rows | Design section | Test ID | Evidence |
|---|---|---|---|---|
| FR-001 | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R001` | plan.md Production caller chain | T-001 | tests/test_default_content_surfaces.py::test_default_content_surfaces |
| FR-002 | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R004` | [plan.md](plan.md) | T-002 | [test-spec.md](test-spec.md) |
| FR-003 | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R005` | [plan.md](plan.md) | T-003 | [test-spec.md](test-spec.md) |
| FR-004 | `CONN-VECTOR-MCP-CONNECTOR-CONTENT-R006` | [plan.md](plan.md) | T-004 | [test-spec.md](test-spec.md) |
