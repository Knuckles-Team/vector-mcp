# code-data-link: vector collection anchor

Provider: scion-sdk SCION-SOURCE-INGEST-R926.9
Consumer: vector-mcp CONN-VECTOR-MCP-CONNECTOR-CONTENT-R003

## Wire shape

A vector collection record emits one `hasLinkKey` relationship to the shared key node `linkkey:code-data-link:table:<database>.<schema>.<table>`. The node carries `contract` = `code-data-link` and `key`. The key is lower-case; the database is the logical database name, never a host, so the key survives a host move. The role is anchor.

## Refusal codes

- `LINK_KEY_INVALID`: the field the key is read from is no usable key for the contract. The connector refuses that one edge, counts it in the run report and still writes the record.
- `LINK_ROLE_CLASS_MISMATCH`: the declared role or record type is not one the contract lists for it. The declaration refuses at load, before any sync.

## Authoritative types

- `scion_sdk/links/entries.py` in scion-sdk: the `code-data-link` contract entry, its classes and its derived property.
- `scion_sdk/links/keys.py` in scion-sdk: the key function the contract names.
- `scion_sdk/manifest/sources.py` in scion-sdk: `EdgeSpec`.

## Test vectors

- `tests/links/fixtures/code_data.json` in scion-sdk: the recorded pair of the contract.
- `tests/test_link_emission.py` in this repository.
