# Research notes

## The `chromadb` backend is served behind a gateway

The `chromadb` server (1.x) does not authenticate requests. The connector therefore dials a gateway that
terminates verified TLS and requires a bearer token, the same credential-plus-TLS contract as the other
service backends. The `Backends` workflow runs that shape against the pinned server image.

## Couchbase is reached over HTTPS and queried with named parameters

The adapter uses the management REST API and N1QL over the TLS ports with the cluster credentials,
and no client library. Values are named parameters, so no value is ever statement text. Vectors are
stored unit-length and ranked by dot product in the query, which is the cosine similarity and needs no
vector index. The `Backends` workflow reaches the cluster through a gateway that terminates verified TLS.
