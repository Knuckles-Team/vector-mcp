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

The index service refuses a new index while the cluster rebalances. The query service reports that with
the general code 5000 and the text "Create index or Alter replica cannot proceed due to rebalance in
progress". A new cluster rebalances right after its first start: on three of three fresh servers the first
collection met this answer and was ready 11 to 12 seconds after its creation. Code 5000 covers every index
service error, so the adapter reads the text and waits only for this one.
