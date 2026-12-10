"""Fixtures that build each service backend through its production constructor.

The CI job (and ``docker/gen-test-backends.sh`` locally) provides a throwaway
CA, a TLS server certificate per service, random credentials and a Qdrant API
key. Tests read them from the env file named by ``VECTOR_BACKENDS_ENV_FILE``;
nothing is mutated in the process environment.
"""

import os
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from llama_index.core.embeddings import BaseEmbedding
from scion_sdk.tls.profile import ResolvedTLSProfile
from scion_sdk.tls.resolve import resolve_tls_profile

from vector_mcp.vectordb.chromadb import ChromaVectorDB
from vector_mcp.vectordb.couchbase import CouchbaseVectorDB
from vector_mcp.vectordb.mongodb import MongoDBAtlasVectorDB
from vector_mcp.vectordb.postgres import PostgreSQL
from vector_mcp.vectordb.qdrant import QdrantVectorDB

BACKENDS_ENV_FILE = "VECTOR_BACKENDS_ENV_FILE"


class MockEmbedding(BaseEmbedding):
    """Mock embedding model for testing purposes."""

    def __init__(self):
        super().__init__(embed_batch_size=10)

    def _get_query_embedding(self, query: str) -> list[float]:
        # Return a simple hash-based embedding for consistent results
        return [float(hash(query + str(i)) % 100) / 100.0 for i in range(768)]

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._get_query_embedding(text)

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return [self._get_text_embedding(text) for text in texts]

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return self._get_text_embedding(text)


@pytest.fixture(scope="session")
def embed_model():
    return MockEmbedding()


@pytest.fixture(scope="session")
def backends() -> dict[str, str]:
    """The generated stack description; a missing stack fails the run."""
    path = os.environ[BACKENDS_ENV_FILE]
    values: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            values[key] = value
    return values


@pytest.fixture(scope="session")
def tls_profile(backends) -> ResolvedTLSProfile:
    """Verified TLS trusting only the throwaway CA."""
    ca = Path(backends["BACKEND_PKI_DIR"]) / "ca.pem"
    return resolve_tls_profile("vectortest", settings={"VECTORTEST_CA_BUNDLE": str(ca)})


@pytest.fixture(scope="session")
def postgres_db(backends, tls_profile, embed_model):
    db = PostgreSQL(
        host=backends["POSTGRES_HOST"],
        port=5432,
        dbname=backends["POSTGRES_DB"],
        username=backends["POSTGRES_USER"],
        password=backends["POSTGRES_PASSWORD"],
        tls_profile=tls_profile,
        collection_name="test_collection",
        embed_model=embed_model,
    )
    db.create_collection("test_connection", overwrite=True)
    db.delete_collection("test_connection")
    return db


@pytest.fixture(scope="session")
def mongodb_db(backends, tls_profile, embed_model):
    uri = (
        f"mongodb://{backends['MONGO_INITDB_ROOT_USERNAME']}:"
        f"{backends['MONGO_INITDB_ROOT_PASSWORD']}@{backends['MONGODB_HOST']}:27017"
        "/?authSource=admin&directConnection=true"
    )
    db = MongoDBAtlasVectorDB(
        uri=uri,
        dbname="vectordb",
        tls_profile=tls_profile,
        collection_name="test_collection",
        embed_model=embed_model,
    )
    db.mongo_client.admin.command("ping")
    return db


@pytest.fixture(scope="session")
def qdrant_db(backends, tls_profile, embed_model):
    db = QdrantVectorDB(
        host=backends["QDRANT_HOST"],
        port=6333,
        tls_profile=tls_profile,
        api_key=backends["QDRANT_API_KEY"],
        allowed_private_hosts=[backends["QDRANT_HOST"]],
        collection_name="test_collection",
        embed_model=embed_model,
    )
    db.client.get_collections()
    return db


@pytest.fixture(scope="session")
def search_indexed() -> Callable[..., list]:
    """Search until the backend's index has caught up with the writes.

    Atlas Search and Qdrant index asynchronously, so a search straight after an
    insert can legitimately return nothing. The wait is a bounded number of
    attempts; an index that never catches up still fails the caller's assertion.
    """

    def search(db, collection_name, query, *, attempts=60, pause=1.0, sleep=time.sleep):
        results: list = []
        for _ in range(attempts):
            results = db.semantic_search(
                queries=[query], collection_name=collection_name, n_results=5
            )
            if results and results[0]:
                return results
            sleep(pause)
        return results

    return search


@pytest.fixture(scope="session")
def chromadb_db(backends, tls_profile, embed_model):
    db = ChromaVectorDB(
        host=backends["CHROMADB_HOST"],
        port=8000,
        tls_profile=tls_profile,
        api_key=backends["CHROMADB_API_KEY"],
        allowed_private_hosts=[backends["CHROMADB_HOST"]],
        collection_name="test_collection",
        embed_model=embed_model,
    )
    db.get_collections()
    return db


@pytest.fixture(scope="session")
def couchbase_db(backends, tls_profile, embed_model):
    db = CouchbaseVectorDB(
        host=backends["COUCHBASE_HOST"],
        dbname=backends["COUCHBASE_BUCKET"],
        username=backends["COUCHBASE_ADMIN_USER"],
        password=backends["COUCHBASE_ADMIN_PASSWORD"],
        tls_profile=tls_profile,
        allowed_private_hosts=[backends["COUCHBASE_HOST"]],
        collection_name="test_collection",
        embed_model=embed_model,
    )
    db.get_collections()
    return db
