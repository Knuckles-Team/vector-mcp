"""Couchbase backend over verified HTTPS: management REST plus parameterized N1QL."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from functools import cached_property
from typing import Any

import requests
from scion_sdk.embeddings import create_embedding_model
from scion_sdk.http.egress import EgressOptions, check_egress_destination
from scion_sdk.tls.profile import ResolvedTLSProfile

from vector_mcp.vectordb.base import (
    Document,
    ItemID,
    QueryResults,
    VectorDB,
    document_embeddings,
)

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_%-]{0,250}")
_KEYSPACE_NOT_FOUND = 12003
_DUPLICATE_KEY = 12009
_INDEX_EXISTS = 4300
# The query service reports every index service error with this one code; only the
# message tells a passing state of the cluster from a real failure.
_INDEX_SERVICE = 5000
_REBALANCING = "rebalance in progress"
_NOT_YET = frozenset({"collection_not_found", "couchbase_rebalance_in_progress"})
_READY_ATTEMPTS = 30


def _identifier(value: str, code: str) -> str:
    """A name that is safe to place inside backticks in a statement."""
    if value == "_default" and code == "couchbase_scope_invalid":
        return value
    if not isinstance(value, str) or _NAME.fullmatch(value) is None:
        raise ValueError(code)
    return value


def _normalized(vector: list[float]) -> list[float]:
    values = [float(item) for item in vector]
    norm = math.sqrt(sum(item * item for item in values))
    if not math.isfinite(norm) or norm == 0.0:
        raise ValueError("embedding_vector_invalid")
    return [item / norm for item in values]


class CouchbaseVectorDB(VectorDB):
    """Couchbase provider.

    Every call is HTTPS with the shared TLS profile, the cluster credentials and
    the shared egress policy. Values travel as N1QL named parameters, never as
    statement text; only validated names are placed in a statement. Vectors are
    stored unit-length so a dot product is the cosine similarity.
    """

    def __init__(
        self,
        *,
        host: str,
        dbname: str,
        username: str,
        password: str,
        tls_profile: ResolvedTLSProfile,
        management_port: int = 18091,
        query_port: int = 18093,
        scope_name: str = "_default",
        allowed_private_hosts: list[str] | tuple[str, ...] = (),
        timeout: int = 30,
        embed_model: Any | None = None,
        collection_name: str = "memory",
        metadata: dict[str, Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        **_kwargs: Any,
    ) -> None:
        if not tls_profile.verify_enabled:
            raise ValueError("couchbase_tls_profile_invalid")
        if not username or not password:
            raise ValueError("couchbase_credentials_required")
        if tls_profile.proxy_url:
            raise ValueError("couchbase_proxy_unsupported")
        check_egress_destination(
            host, EgressOptions(allowed_private_hosts=allowed_private_hosts)
        )
        self.bucket_name = _identifier(dbname, "couchbase_bucket_invalid")
        self.scope_name = _identifier(scope_name, "couchbase_scope_invalid")
        self.collection_name = _identifier(collection_name, "collection_name_invalid")
        self.host = host
        self.management_port = int(management_port)
        self.query_port = int(query_port)
        self.timeout = int(timeout)
        self.embed_model = embed_model or create_embedding_model()
        self.metadata = metadata or {}
        self.type = "couchbase"
        self.active_collection = self.collection_name
        self._sleep = sleep
        self._session = requests.Session()
        tls_profile.configure_requests_session(self._session)
        self._session.trust_env = False
        self._session.auth = (username, password)

    @cached_property
    def _embedding_dimension(self) -> int:
        return len(self.embed_model.get_query_embedding("vector dimension probe"))

    def _dimension(self) -> int:
        return self._embedding_dimension

    def _management_url(self, suffix: str = "") -> str:
        return (
            f"https://{self.host}:{self.management_port}/pools/default/buckets/"
            f"{self.bucket_name}/scopes{suffix}"
        )

    def _keyspace(self, collection_name: str | None) -> str:
        name = _identifier(
            collection_name or self.collection_name, "collection_name_invalid"
        )
        return f"`{self.bucket_name}`.`{self.scope_name}`.`{name}`"

    def _query(self, statement: str, **parameters: Any) -> list[dict[str, Any]]:
        body: dict[str, Any] = {
            "statement": statement,
            "scan_consistency": "request_plus",
            "timeout": f"{self.timeout}s",
        }
        body.update({f"${key}": value for key, value in parameters.items()})
        response = self._session.post(
            f"https://{self.host}:{self.query_port}/query/service",
            json=body,
            timeout=self.timeout,
            allow_redirects=False,
        )
        if response.status_code in (401, 403):
            raise ValueError("couchbase_authentication_failed")
        try:
            payload = response.json()
        except ValueError:
            raise ValueError("couchbase_response_invalid") from None
        errors = payload.get("errors") or []
        if errors:
            code = int(errors[0].get("code", 0))
            if code == _KEYSPACE_NOT_FOUND:
                raise ValueError("collection_not_found")
            if code == _DUPLICATE_KEY:
                raise ValueError("document_exists")
            if code == _INDEX_EXISTS:
                return []
            if code == _INDEX_SERVICE and _REBALANCING in str(errors[0].get("msg")):
                raise ValueError("couchbase_rebalance_in_progress")
            raise ValueError(f"couchbase_query_failed_{code}")
        return list(payload.get("results") or [])

    def _manage(self, method: str, suffix: str = "", **form: str) -> Any:
        response = self._session.request(
            method,
            self._management_url(suffix),
            data=form or None,
            timeout=self.timeout,
            allow_redirects=False,
        )
        if response.status_code in (401, 403):
            raise ValueError("couchbase_authentication_failed")
        if response.status_code == 404:
            raise ValueError("collection_not_found")
        if response.status_code >= 400:
            raise ValueError(f"couchbase_management_failed_{response.status_code}")
        return response

    def get_collections(self) -> list[str]:
        scopes = self._manage("GET").json().get("scopes", [])
        for scope in scopes:
            if scope.get("name") == self.scope_name:
                return [str(item["name"]) for item in scope.get("collections", [])]
        return []

    def _await_primary_index(self, collection_name: str) -> None:
        """Wait until the collection can be queried.

        The query service learns of a new collection shortly after its creation,
        and the index service refuses a new index while the cluster rebalances,
        which a new cluster also does right after its first start.
        """
        statement = (
            f"CREATE PRIMARY INDEX IF NOT EXISTS ON {self._keyspace(collection_name)}"
        )
        for _ in range(_READY_ATTEMPTS):
            try:
                self._query(statement)
            except ValueError as exc:
                if str(exc) not in _NOT_YET:
                    raise
                self._sleep(1.0)
                continue
            return
        raise ValueError("collection_not_ready")

    def create_collection(
        self, collection_name: str, overwrite: bool = False, _get_or_create: bool = True
    ) -> Any:
        name = _identifier(collection_name, "collection_name_invalid")
        exists = name in self.get_collections()
        if exists and overwrite:
            self.delete_collection(name)
            exists = False
        if exists and not _get_or_create:
            raise ValueError("collection_exists")
        if not exists:
            self._manage("POST", f"/{self.scope_name}/collections", name=name)
        self._await_primary_index(name)
        self.collection_name = name
        self.active_collection = name
        return name

    def get_collection(self, collection_name: str | None = None) -> Any:
        name = _identifier(
            collection_name or self.collection_name, "collection_name_invalid"
        )
        if name not in self.get_collections():
            raise ValueError("collection_not_found")
        return name

    def delete_collection(self, collection_name: str) -> None:
        name = _identifier(collection_name, "collection_name_invalid")
        self._manage("DELETE", f"/{self.scope_name}/collections/{name}")
        if self.active_collection == name:
            self.active_collection = ""

    def insert_documents(
        self,
        docs: list[Document],
        collection_name: str | None = None,
        _upsert: bool = False,
        **_kwargs: Any,
    ) -> None:
        identifiers = [str(document["id"]) for document in docs]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("document_ids_duplicate")
        if not docs:
            return
        keyspace = self._keyspace(collection_name)
        vectors = document_embeddings(docs, self.embed_model, self._dimension)
        verb = "UPSERT" if _upsert else "INSERT"
        for document, identifier, vector in zip(
            docs, identifiers, vectors, strict=True
        ):
            self._query(
                f"{verb} INTO {keyspace} (KEY, VALUE) VALUES ($id, $doc)",
                id=identifier,
                doc={
                    "content": str(document["content"]),
                    "metadata": dict(document.get("metadata") or {}),
                    "embedding": _normalized(vector),
                },
            )

    def update_documents(
        self, docs: list[Document], collection_name: str | None = None, **kwargs: Any
    ) -> None:
        self.insert_documents(docs, collection_name, _upsert=True, **kwargs)

    def delete_documents(
        self, ids: list[ItemID], collection_name: str | None = None, **_kwargs: Any
    ) -> None:
        self._query(
            f"DELETE FROM {self._keyspace(collection_name)} AS d WHERE META(d).id IN $ids",
            ids=[str(item) for item in ids],
        )

    @staticmethod
    def _document(row: dict[str, Any]) -> Document:
        return Document(
            id=str(row["id"]),
            content=str(row.get("content") or ""),
            metadata=dict(row.get("metadata") or {}),
        )

    def get_documents_by_ids(
        self,
        ids: list[ItemID] | None = None,
        collection_name: str | None = None,
        include: list[str] | None = None,
        **_kwargs: Any,
    ) -> list[Document]:
        del include
        if not ids:
            raise ValueError("document_ids_required")
        rows = self._query(
            "SELECT META(d).id AS id, d.content AS content, d.metadata AS metadata "
            f"FROM {self._keyspace(collection_name)} AS d WHERE META(d).id IN $ids",
            ids=[str(item) for item in ids],
        )
        return [self._document(row) for row in rows]

    def semantic_search(
        self,
        queries: list[str],
        collection_name: str | None = None,
        n_results: int = 10,
        distance_threshold: float = -1,
        **_kwargs: Any,
    ) -> QueryResults:
        keyspace = self._keyspace(collection_name)
        results: QueryResults = []
        for query in queries:
            vector = _normalized(self.embed_model.get_query_embedding(query))
            rows = self._query(
                "SELECT META(d).id AS id, d.content AS content, d.metadata AS metadata, "
                "ARRAY_SUM(ARRAY v * $vector[p] FOR p:v IN d.embedding END) AS score "
                f"FROM {keyspace} AS d ORDER BY score DESC LIMIT $limit",
                vector=vector,
                limit=int(n_results),
            )
            values: list[tuple[Document, float]] = []
            for row in rows:
                similarity = float(row["score"])
                if distance_threshold >= 0 and 1.0 - similarity > distance_threshold:
                    continue
                values.append((self._document(row), similarity))
            results.append(values)
        return results

    def lexical_search(
        self,
        queries: list[str],
        collection_name: str | None = None,
        n_results: int = 10,
        **_kwargs: Any,
    ) -> QueryResults:
        keyspace = self._keyspace(collection_name)
        results: QueryResults = []
        for query in queries:
            rows = self._query(
                "SELECT META(d).id AS id, d.content AS content, d.metadata AS metadata "
                f"FROM {keyspace} AS d WHERE CONTAINS(LOWER(d.content), LOWER($text)) "
                "ORDER BY META(d).id LIMIT $limit",
                text=query,
                limit=int(n_results),
            )
            results.append(
                [
                    (self._document(row), 1.0 / rank)
                    for rank, row in enumerate(rows, start=1)
                ]
            )
        return results

    def collection_stats(self, collection_name: str | None = None) -> dict[str, Any]:
        [row] = self._query(
            f"SELECT COUNT(*) AS n FROM {self._keyspace(collection_name)}"
        )
        return {
            "count": int(row["n"]),
            "dimension": self._dimension(),
            "distance_metric": "cosine",
        }

    def close(self) -> None:
        self._session.close()
