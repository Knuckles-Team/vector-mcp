"""ChromaDB backend: a verified-TLS, token-authenticated server or an embedded store."""

from __future__ import annotations

import os
import shutil
from functools import cached_property
from pathlib import Path
from typing import Any

import platformdirs
from scion_sdk.embeddings import create_embedding_model
from scion_sdk.exceptions import RefusalError
from scion_sdk.http.egress import EgressOptions, check_egress_destination
from scion_sdk.tls.profile import ResolvedTLSProfile

from vector_mcp.vectordb.base import (
    Document,
    ItemID,
    QueryResults,
    VectorDB,
    document_embeddings,
)
from vector_mcp.vectordb.db_utils import optional_import_block, require_optional_import

with optional_import_block():
    import chromadb
    from chromadb.config import Settings
    from chromadb.errors import NotFoundError

_COSINE = {"hnsw": {"space": "cosine"}}


def _migrate_legacy_chromadb_directory(legacy_dir: Path, new_dir: Path) -> None:
    """Copy the pre-XDG directory once; a failed copy is a typed refusal."""
    if not legacy_dir.exists() or legacy_dir == new_dir or new_dir.exists():
        return
    try:
        new_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(legacy_dir, new_dir, symlinks=True, dirs_exist_ok=True)
    except OSError:
        raise ValueError("chromadb_legacy_migration_failed") from None


def _data_dir() -> Path:
    """The XDG data directory owned by this connector.

    Default: ``~/.local/share/vector-mcp/``. Override via ``VECTOR_MCP_DATA_DIR``.
    """
    override = os.environ.get("VECTOR_MCP_DATA_DIR")
    if override:
        return Path(override).expanduser()
    return Path(platformdirs.user_data_path("vector-mcp", "knuckles-team"))


def _default_chromadb_dir() -> Path:
    legacy_dir = Path.home() / "Documents" / "ChromaDB"
    new_dir = _data_dir() / "vectordb"
    _migrate_legacy_chromadb_directory(legacy_dir, new_dir)
    return new_dir


def _metadata(document: Document) -> dict[str, Any] | None:
    """Chroma refuses an empty metadata mapping; absent metadata is ``None``."""
    return dict(document.get("metadata") or {}) or None


@require_optional_import(["chromadb"], "chromadb")
class ChromaVectorDB(VectorDB):
    """ChromaDB provider.

    A networked store is reached over verified TLS with a bearer token and the
    shared egress policy. Embedded use (a local ``path``) is for single-process
    deployments and speaks no network.
    """

    def __init__(
        self,
        *,
        host: str | None = None,
        port: int = 8000,
        tls_profile: ResolvedTLSProfile | None = None,
        api_key: str | None = None,
        allowed_private_hosts: list[str] | tuple[str, ...] = (),
        client: Any | None = None,
        path: str | None = None,
        embed_model: Any | None = None,
        collection_name: str = "memory",
        metadata: dict[str, Any] | None = None,
        **_kwargs: Any,
    ) -> None:
        self.embed_model = embed_model or create_embedding_model()
        self.collection_name = collection_name
        self.metadata = metadata or {}
        self.type = "chroma"
        self.active_collection = collection_name
        if client is not None:
            self.client = client
        elif host:
            self.client = self._server_client(
                host, int(port), tls_profile, api_key, allowed_private_hosts
            )
        else:
            self.path = path or str(_default_chromadb_dir())
            self.client = chromadb.PersistentClient(path=self.path)

    @staticmethod
    def _server_client(
        host: str,
        port: int,
        tls_profile: ResolvedTLSProfile | None,
        api_key: str | None,
        allowed_private_hosts: list[str] | tuple[str, ...],
    ) -> Any:
        if tls_profile is None or not tls_profile.verify_enabled:
            raise ValueError("chromadb_tls_profile_invalid")
        if not api_key:
            raise ValueError("chromadb_api_key_required")
        if tls_profile.proxy_url:
            raise ValueError("chromadb_proxy_unsupported")
        check_egress_destination(
            host,
            EgressOptions(allowed_private_hosts=allowed_private_hosts),
        )
        return chromadb.HttpClient(
            host=host,
            port=port,
            ssl=True,
            headers={"Authorization": f"Bearer {api_key}"},
            settings=Settings(
                anonymized_telemetry=False,
                chroma_server_ssl_verify=tls_profile.requests_kwargs()["verify"],
            ),
        )

    @cached_property
    def _embedding_dimension(self) -> int:
        return len(self.embed_model.get_query_embedding("vector dimension probe"))

    def _dimension(self) -> int:
        return self._embedding_dimension

    def _collection(self, collection_name: str | None = None) -> Any:
        try:
            return self.client.get_collection(
                collection_name or self.collection_name, embedding_function=None
            )
        except NotFoundError:
            raise RefusalError("NOT_FOUND", "collection_not_found") from None

    def create_collection(
        self, collection_name: str, overwrite: bool = False, _get_or_create: bool = True
    ) -> Any:
        if overwrite and collection_name in self.get_collections():
            self.client.delete_collection(collection_name)
        if not _get_or_create and collection_name in self.get_collections():
            raise ValueError("collection_exists")
        collection = self.client.get_or_create_collection(
            collection_name, configuration=_COSINE, embedding_function=None
        )
        self.collection_name = collection_name
        self.active_collection = collection_name
        return collection

    def get_collection(self, collection_name: str | None = None) -> Any:
        return self._collection(collection_name)

    def get_collections(self) -> list[str]:
        return [str(item.name) for item in self.client.list_collections()]

    def delete_collection(self, collection_name: str) -> None:
        self.client.delete_collection(collection_name)
        if self.active_collection == collection_name:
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
        collection = self._collection(collection_name)
        vectors = document_embeddings(docs, self.embed_model, self._dimension)
        if not _upsert and collection.get(ids=identifiers, include=[])["ids"]:
            raise ValueError("document_exists")
        collection.upsert(
            ids=identifiers,
            embeddings=vectors,
            documents=[str(document["content"]) for document in docs],
            metadatas=[_metadata(document) for document in docs],
        )

    def update_documents(
        self, docs: list[Document], collection_name: str | None = None, **kwargs: Any
    ) -> None:
        self.insert_documents(docs, collection_name, _upsert=True, **kwargs)

    def delete_documents(
        self, ids: list[ItemID], collection_name: str | None = None, **_kwargs: Any
    ) -> None:
        self._collection(collection_name).delete(ids=[str(item) for item in ids])

    @staticmethod
    def _document(identifier: str, content: Any, metadata: Any) -> Document:
        return Document(
            id=identifier,
            content=str(content or ""),
            metadata=dict(metadata or {}),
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
        found = self._collection(collection_name).get(
            ids=[str(item) for item in ids], include=["documents", "metadatas"]
        )
        return [
            self._document(identifier, content, metadata)
            for identifier, content, metadata in zip(
                found["ids"], found["documents"], found["metadatas"], strict=True
            )
        ]

    def semantic_search(
        self,
        queries: list[str],
        collection_name: str | None = None,
        n_results: int = 10,
        distance_threshold: float = -1,
        **_kwargs: Any,
    ) -> QueryResults:
        collection = self._collection(collection_name)
        results: QueryResults = []
        for query in queries:
            response = collection.query(
                query_embeddings=[
                    [
                        float(value)
                        for value in self.embed_model.get_query_embedding(query)
                    ]
                ],
                n_results=int(n_results),
                include=["documents", "metadatas", "distances"],
            )
            values: list[tuple[Document, float]] = []
            for identifier, content, metadata, distance in zip(
                response["ids"][0],
                response["documents"][0],
                response["metadatas"][0],
                response["distances"][0],
                strict=True,
            ):
                if distance_threshold >= 0 and distance > distance_threshold:
                    continue
                values.append(
                    (self._document(identifier, content, metadata), 1.0 - distance)
                )
            results.append(values)
        return results

    def lexical_search(
        self,
        queries: list[str],
        collection_name: str | None = None,
        n_results: int = 10,
        **_kwargs: Any,
    ) -> QueryResults:
        collection = self._collection(collection_name)
        results: QueryResults = []
        for query in queries:
            found = collection.get(
                where_document={"$contains": query},
                include=["documents", "metadatas"],
                limit=int(n_results),
            )
            results.append(
                [
                    (self._document(identifier, content, metadata), 1.0 / rank)
                    for rank, (identifier, content, metadata) in enumerate(
                        zip(
                            found["ids"],
                            found["documents"],
                            found["metadatas"],
                            strict=True,
                        ),
                        start=1,
                    )
                ]
            )
        return results

    def collection_stats(self, collection_name: str | None = None) -> dict[str, Any]:
        collection = self._collection(collection_name)
        return {
            "count": int(collection.count()),
            "dimension": self._dimension(),
            "distance_metric": "cosine",
        }
