# Vector

[Pages](https://knuckles-team.github.io/vector-mcp/) | [Canopy](https://knuckles-team.github.io/architecture/#repo=vector-mcp) | [Organization](https://knuckles-team.github.io/)

[![PyPI](https://img.shields.io/pypi/v/vector-mcp)](https://pypi.org/project/vector-mcp/) [![License](https://img.shields.io/pypi/l/vector-mcp)](LICENSE) [![CI](https://github.com/Knuckles-Team/vector-mcp/actions/workflows/connector.yml/badge.svg)](https://github.com/Knuckles-Team/vector-mcp/actions/workflows/connector.yml)

Store documents in a vector database and search them by meaning, by exact words, or both together.

## What you can ask

- Create a collection called team-notes and add these three documents to it.
- Search my team-notes collection for what we decided about the release schedule.
- How many items are in the team-notes collection and which embedding model does it use?

## Use it through Arbora

```bash
arbora plugin install --harness <harness>
```

`<harness>` is one of `claude-code`, `opencode`, `codex`, `grok`. Then ask your harness to find the tools: `find(intent="Vector tools")`. Arbora serves this connector as the fleet server `vector-mcp`.

If `find` does not list the tools, the connector is not enabled in your Arbora yet. Ask the operator of your Arbora to enable `vector-mcp`, or start it yourself as below.

Without Arbora, install the package and start the server yourself:

```bash
pip install vector-mcp
vector-mcp --transport stdio
```

## Example

Lists the collections you own in the vector database; nothing is changed.

```python
act(
    op="fleet.call",
    params={
        "server": "vector-mcp",
        "tool": "vector_list_collections",
        "arguments": {},
    },
)
```

## Tools by purpose

9 tools; 6 only read and change nothing. The last column names every tool that changes or removes data.

| Purpose | What you can do | Tools that change or remove data |
|---|---|---|
| Collections | Create, list, inspect and delete collections of documents. | `vector_create_collection`, `vector_delete_collection` |
| Documents | Add documents to a collection and fetch one item by its id. | `vector_add_documents` |
| Search | Find documents by meaning, by indexed keywords, or by a fusion of both. | none |

## Settings

| Setting | Required | What it does |
|---|---|---|
| `DATABASE_TYPE` | no | Which vector database to use; defaults to the built-in medulla store. |
| `DB_HOST` | no | Address of the vector database server when you use an external provider. |
| `DBNAME` | no | Database name for providers that need one. |
| `DOCUMENT_DIRECTORY` | no | Folder that documents may be loaded from. |
| `VECTOR_MCP_DATA_DIR` | no | Folder where the local vector store keeps its data. |

Transport, port, TLS profile and telemetry settings that every connector shares come from the SDK (`SCION_*` and `MCP_*`; see the scion-sdk documentation). Secrets are never written to logs.

## Development

```bash
scripts/bootstrap.sh
uv run pytest
```

Architecture and the full environment-variable reference are in [`docs/`](docs/).

## License

MIT. See [LICENSE](LICENSE).
