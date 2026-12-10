# Research notes

## The `chromadb` backend is served behind a gateway

The `chromadb` server (1.x) does not authenticate requests. The connector therefore dials a gateway that
terminates verified TLS and requires a bearer token, the same credential-plus-TLS contract as the other
service backends. The `Backends` workflow runs that shape against the pinned server image.

## Couchbase

Couchbase is not a supported backend. Its adapter spoke plaintext HTTP, tried an unauthenticated
connection first and swallowed connection errors, so it was removed; requests for it are refused with
`vector_database_type_unsupported`.
