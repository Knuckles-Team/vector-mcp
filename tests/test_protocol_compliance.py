from __future__ import annotations

from vector_mcp.vectordb.base import VectorDBFactory


def test_factory_advertises_only_current_contract_backends() -> None:
    assert VectorDBFactory.PREDEFINED_VECTOR_DB == [
        "medulla",
        "postgres",
        "mongodb",
        "qdrant",
        "chromadb",
        "couchbase",
    ]
    assert VectorDBFactory.DEFAULT_VECTOR_DB == "medulla"


def test_factory_rejects_removed_backend() -> None:
    try:
        VectorDBFactory.create_vector_database("chroma")
    except ValueError as exc:
        assert str(exc) == "vector_database_type_unsupported"
    else:
        raise AssertionError("removed backend was accepted")


import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastmcp import Client

from vector_mcp import mcp_server as server_module
from vector_mcp.vector_api import Api


def _tls():
    return SimpleNamespace(
        verify_enabled=True,
        httpx_kwargs=lambda: {"verify": "shared-context", "trust_env": False},
    )


def _embedder(dimension: int = 3):
    model = MagicMock()
    model.get_query_embedding.return_value = [0.1] * dimension
    model.get_text_embedding.return_value = [0.1] * dimension
    model.get_text_embedding_batch = None
    return model


@pytest.mark.spec("VECTOR-R001")
@pytest.mark.spec("VECTOR-R001.1")
def test_index_schema_matches_embedding_dimension(monkeypatch) -> None:
    from vector_mcp.vectordb import qdrant
    from vector_mcp.vectordb.mongodb import MongoDBAtlasVectorDB

    client = MagicMock()
    client.collection_exists.return_value = False
    monkeypatch.setattr(qdrant, "QdrantClient", MagicMock(return_value=client))
    monkeypatch.setattr(qdrant, "_pinned_transport", MagicMock())
    for dimension in (3, 8):
        client.create_collection.reset_mock()
        database = qdrant.QdrantVectorDB(
            host="vector.example.invalid",
            port=6333,
            api_key="runtime-only",
            tls_profile=_tls(),
            embed_model=_embedder(dimension),
        )
        database.create_collection("schema_probe")
        vectors = client.create_collection.call_args.kwargs["vectors_config"]
        assert vectors.size == dimension

    index = {
        "latestDefinition": {
            "fields": [
                {
                    "type": "vector",
                    "path": "embedding",
                    "numDimensions": 3,
                    "similarity": "cosine",
                }
            ]
        }
    }
    assert MongoDBAtlasVectorDB._vector_index_valid(index, 3)
    assert not MongoDBAtlasVectorDB._vector_index_valid(index, 8)


class _MemoryDatabase:
    """An in-memory backend honouring the VectorDB surface the API uses."""

    def __init__(self, profile: str) -> None:
        self.type = profile
        self.collections: dict[str, dict[str, dict]] = {}

    def create_collection(self, name, overwrite=False, _get_or_create=True):
        self.collections.setdefault(name, {})

    def insert_documents(self, docs, collection_name=None, _upsert=False, **_kw):
        store = self.collections[collection_name]
        for document in docs:
            store[document["id"]] = document

    def semantic_search(self, queries, collection_name=None, n_results=10, **_kw):
        documents = list(self.collections[collection_name].values())[:n_results]
        return [[(d, 1.0 / (rank + 1)) for rank, d in enumerate(documents)]]

    def get_collections(self):
        return list(self.collections)


@pytest.mark.spec("VECTOR-R001")
@pytest.mark.spec("VECTOR-R001.5")
@pytest.mark.parametrize("profile", ["medulla", "postgres", "qdrant", "mongodb"])
def test_full_real_call_path(profile, monkeypatch) -> None:
    """The MCP tools index and query through the API for each supported profile."""
    database = _MemoryDatabase(profile)
    monkeypatch.setattr(
        Api, "_partition_prefix", staticmethod(lambda _scope: "t_partition_")
    )
    monkeypatch.setattr(
        "vector_mcp.vector_api._create_database", lambda *_a, **_k: database
    )
    api = Api(embed_model=_embedder())
    monkeypatch.setattr(server_module, "get_client", lambda: api)

    async def run():
        mcp, _, _ = server_module.get_mcp_instance()
        async with Client(mcp) as client:
            await client.call_tool(
                "vector_create_collection",
                {"db_type": profile, "collection_name": "evidence"},
                meta={"arbora/approval_ref": "approval-test"},
            )
            await client.call_tool(
                "vector_add_documents",
                {
                    "db_type": profile,
                    "collection_name": "evidence",
                    "document_contents": ["alpha document"],
                },
                meta={"arbora/approval_ref": "approval-test"},
            )
            return await client.call_tool(
                "vector_semantic_search",
                {
                    "db_type": profile,
                    "collection_name": "evidence",
                    "question": "alpha",
                    "number_results": 1,
                },
            )

    result = asyncio.run(run())
    assert "alpha document" in result.content[0].text
    assert list(database.collections) == ["t_partition_evidence"]
