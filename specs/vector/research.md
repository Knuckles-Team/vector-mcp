# Research notes

## Retired backends: ChromaDB and Couchbase

Neither was a served backend: the backend policy and the factory already refused them. The adapters
were unsafe to keep. The Couchbase adapter spoke plaintext HTTP, tried an unauthenticated connection
first and swallowed connection errors. The ChromaDB adapter's `delete_documents` did not remove
documents. Their adapters, retrievers, extras, tests and documentation are removed (hard cutover).
The part of `VECTOR-R001.7` that named the `chromadb` extra is retired with them. Requests for
`chroma`, `chromadb` or `couchbase` are still refused with `vector_database_type_unsupported`.
