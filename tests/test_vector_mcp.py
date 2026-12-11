"""ChromaVectorDB behaviour against a real embedded store."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
from scion_sdk.exceptions import RefusalError

from vector_mcp.vectordb.chromadb import ChromaVectorDB


class _Embedder:
    """Deterministic embeddings: identical text gives an identical vector."""

    def get_query_embedding(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        return [byte / 255.0 for byte in digest[:8]]

    get_text_embedding = get_query_embedding

    def get_text_embedding_batch(
        self, texts: list[str], **_kwargs
    ) -> list[list[float]]:
        return [self.get_query_embedding(text) for text in texts]


@pytest.fixture
def database(tmp_path):
    return ChromaVectorDB(
        path=str(tmp_path / "store"),
        embed_model=_Embedder(),
        collection_name="test_collection",
    )


@pytest.fixture
def sample_docs():
    return [
        {"id": "1", "content": "Test document 1", "metadata": {"source": "test"}},
        {"id": "2", "content": "Test document 2", "metadata": {"source": "test"}},
    ]


def test_create_collection_lists_it(database):
    database.create_collection("test_collection_new", overwrite=False)
    assert "test_collection_new" in database.get_collections()


def test_get_missing_collection_is_a_typed_refusal(database):
    with pytest.raises(RefusalError, match="collection_not_found"):
        database.get_collection("never_created")


def test_insert_then_read_back(database, sample_docs):
    database.create_collection("docs")
    database.insert_documents(sample_docs, collection_name="docs")
    found = database.get_documents_by_ids(ids=["1", "2"], collection_name="docs")
    assert {doc["id"] for doc in found} == {"1", "2"}
    assert {doc["content"] for doc in found} == {"Test document 1", "Test document 2"}


def test_insert_existing_document_is_refused(database, sample_docs):
    database.create_collection("docs")
    database.insert_documents(sample_docs, collection_name="docs")
    with pytest.raises(ValueError, match="document_exists"):
        database.insert_documents(sample_docs, collection_name="docs")


def test_update_replaces_content(database, sample_docs):
    database.create_collection("docs")
    database.insert_documents(sample_docs, collection_name="docs")
    database.update_documents(
        [{"id": "1", "content": "Changed text", "metadata": {"source": "edit"}}],
        collection_name="docs",
    )
    [doc] = database.get_documents_by_ids(ids=["1"], collection_name="docs")
    assert doc["content"] == "Changed text"
    assert doc["metadata"] == {"source": "edit"}


def test_delete_removes_the_documents(database, sample_docs):
    database.create_collection("docs")
    database.insert_documents(sample_docs, collection_name="docs")
    database.delete_documents(ids=["1"], collection_name="docs")
    remaining = database.get_documents_by_ids(ids=["1", "2"], collection_name="docs")
    assert [doc["id"] for doc in remaining] == ["2"]


def test_unbounded_read_is_refused(database):
    database.create_collection("docs")
    with pytest.raises(ValueError, match="document_ids_required"):
        database.get_documents_by_ids(collection_name="docs")


def test_semantic_search_finds_the_identical_text(database, sample_docs):
    database.create_collection("docs")
    database.insert_documents(sample_docs, collection_name="docs")
    [matches] = database.semantic_search(
        ["Test document 2"], collection_name="docs", n_results=2
    )
    assert matches[0][0]["id"] == "2"
    assert matches[0][1] == pytest.approx(1.0)


def test_lexical_search_matches_content(database, sample_docs):
    database.create_collection("docs")
    database.insert_documents(sample_docs, collection_name="docs")
    [matches] = database.lexical_search(["document 1"], collection_name="docs")
    assert [doc["id"] for doc, _score in matches] == ["1"]


def test_collection_stats_counts_documents(database, sample_docs):
    database.create_collection("docs")
    database.insert_documents(sample_docs, collection_name="docs")
    assert database.collection_stats("docs") == {
        "count": 2,
        "dimension": 8,
        "distance_metric": "cosine",
    }


def _profile(*, verify: bool = True, proxy: str | None = None):
    return SimpleNamespace(verify_enabled=verify, proxy_url=proxy)


@pytest.mark.parametrize(
    ("profile", "key", "code"),
    [
        (None, "token", "chromadb_tls_profile_invalid"),
        (_profile(verify=False), "token", "chromadb_tls_profile_invalid"),
        (_profile(), "", "chromadb_api_key_required"),
        (
            _profile(proxy="http://proxy.example.invalid"),
            "token",
            "chromadb_proxy_unsupported",
        ),
    ],
)
def test_server_mode_refuses_unsafe_configuration(profile, key, code):
    with pytest.raises(ValueError, match=code):
        ChromaVectorDB(
            host="vector.example.invalid",
            tls_profile=profile,
            api_key=key,
            embed_model=_Embedder(),
        )
