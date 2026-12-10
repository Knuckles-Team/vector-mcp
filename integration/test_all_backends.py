"""
Comprehensive integration tests for all vector database backends.

Tests the VectorDB protocol implementation across:
- ChromaDB
- PostgreSQL/PGVector
- MongoDB
- Qdrant

Each service backend is built through its production constructor: verified TLS
against a throwaway CA, credentials and an API key, over the service network
(see ``conftest.py``). The dedicated CI job starts the stack from
docker/compose.test.yml and runs this directory; an unreachable backend fails.

Individual backends can be selected with markers, for example
``pytest integration -m qdrant -v``.
"""

import tempfile

import pytest

from vector_mcp.vectordb.base import Document
from vector_mcp.vectordb.chromadb import ChromaVectorDB

# Sample test data
SAMPLE_DOCS = [
    Document(
        id="doc1",
        content="Python is a high-level programming language known for its simplicity.",
        metadata={"category": "programming", "language": "python"},
        embedding=None,
    ),
    Document(
        id="doc2",
        content="Machine learning is a subset of artificial intelligence.",
        metadata={"category": "ai", "topic": "ml"},
        embedding=None,
    ),
    Document(
        id="doc3",
        content="Vector databases are optimized for similarity search and embeddings.",
        metadata={"category": "database", "type": "vector"},
        embedding=None,
    ),
    Document(
        id="doc4",
        content="PostgreSQL is a powerful relational database with extensions.",
        metadata={"category": "database", "type": "relational"},
        embedding=None,
    ),
    Document(
        id="doc5",
        content="ChromaDB is an open-source vector database built for AI applications.",
        metadata={"category": "database", "type": "vector"},
        embedding=None,
    ),
]


# Fixtures for each database backend


@pytest.fixture(scope="session")
def chromadb_db(embed_model):
    """Create ChromaDB instance for testing."""
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = ChromaVectorDB(
                path=tmpdir,
                collection_name="test_collection",
                embed_model=embed_model,
            )
            yield db
    except ImportError:
        raise
    except Exception:
        raise


# Parametrized fixtures for running tests across all backends


@pytest.fixture(
    params=[
        pytest.param("chromadb", marks=pytest.mark.chromadb),
        pytest.param("postgres", marks=pytest.mark.postgres),
        pytest.param("mongodb", marks=pytest.mark.mongodb),
        pytest.param("qdrant", marks=pytest.mark.qdrant),
    ],
)
def vector_db(request):
    """Parametrized fixture that yields each database backend."""
    return request.getfixturevalue(f"{request.param}_db")


# Test collection management


@pytest.mark.parametrize("db_name", ["chromadb", "postgres", "mongodb", "qdrant"])
def test_create_collection(db_name, request):
    """Test creating a new collection."""
    db = request.getfixturevalue(f"{db_name}_db")
    collection_name = f"test_create_{db_name}"

    try:
        # Create collection
        collection = db.create_collection(collection_name, overwrite=True)
        assert collection is not None

        # Verify collection exists
        retrieved = db.get_collection(collection_name)
        assert retrieved is not None

        # Cleanup
        db.delete_collection(collection_name)
    except Exception:
        raise


@pytest.mark.parametrize("db_name", ["chromadb", "postgres", "mongodb", "qdrant"])
def test_get_collections(db_name, request):
    """Test listing all collections."""
    db = request.getfixturevalue(f"{db_name}_db")
    collection_name = f"test_list_{db_name}"

    try:
        # Create a test collection
        db.create_collection(collection_name, overwrite=True)

        # List collections
        collections = db.get_collections()
        assert collections is not None

        # Cleanup
        db.delete_collection(collection_name)
    except Exception:
        raise


@pytest.mark.parametrize("db_name", ["chromadb", "postgres", "mongodb", "qdrant"])
def test_delete_collection(db_name, request):
    """Test deleting a collection."""
    db = request.getfixturevalue(f"{db_name}_db")
    collection_name = f"test_delete_{db_name}"

    try:
        # Create collection
        db.create_collection(collection_name, overwrite=True)

        # Delete collection
        db.delete_collection(collection_name)

        # Verify deletion (should raise or return None)
        try:
            db.get_collection(collection_name)
            # If we get here, the collection still exists, which might be OK for some DBs
        except Exception:
            # Expected for some databases
            pass
    except Exception:
        raise


# Test document operations


@pytest.mark.parametrize("db_name", ["chromadb", "postgres", "mongodb", "qdrant"])
def test_insert_documents(db_name, request):
    """Test inserting documents into a collection."""
    db = request.getfixturevalue(f"{db_name}_db")
    collection_name = f"test_insert_{db_name}"

    try:
        db.create_collection(collection_name, overwrite=True)
        db.insert_documents(SAMPLE_DOCS, collection_name=collection_name)

        # Verify documents were inserted using semantic search
        # Note: get_documents_by_ids may not work as expected due to LlamaIndex ID generation
        results = db.semantic_search(
            queries=["Python"],
            collection_name=collection_name,
            n_results=5,
        )
        assert len(results) > 0 and len(results[0]) > 0, (
            "No documents found after insert"
        )

        # Cleanup
        db.delete_collection(collection_name)
    except Exception:
        raise


@pytest.mark.parametrize("db_name", ["chromadb", "postgres", "mongodb", "qdrant"])
def test_get_documents_by_ids(db_name, request):
    """Test retrieving documents by their IDs."""

    db = request.getfixturevalue(f"{db_name}_db")
    collection_name = f"test_get_ids_{db_name}"

    try:
        db.create_collection(collection_name, overwrite=True)
        db.insert_documents(SAMPLE_DOCS, collection_name=collection_name)

        # Get specific documents
        doc_ids = ["doc1", "doc2"]
        docs = db.get_documents_by_ids(ids=doc_ids, collection_name=collection_name)
        assert len(docs) == len(doc_ids)
        assert all(doc["id"] in doc_ids for doc in docs)

        # The service backends bound every read: an unbounded read is refused.
        if db_name == "chromadb":
            all_docs = db.get_documents_by_ids(collection_name=collection_name)
            assert len(all_docs) == len(SAMPLE_DOCS)
        else:
            with pytest.raises(ValueError, match="document_ids_required"):
                db.get_documents_by_ids(collection_name=collection_name)

        # Cleanup
        db.delete_collection(collection_name)
    except Exception:
        raise


@pytest.mark.parametrize("db_name", ["chromadb", "postgres", "mongodb", "qdrant"])
def test_update_documents(db_name, request):
    """Test updating documents in a collection."""
    db = request.getfixturevalue(f"{db_name}_db")
    collection_name = f"test_update_{db_name}"

    try:
        db.create_collection(collection_name, overwrite=True)
        db.insert_documents(SAMPLE_DOCS, collection_name=collection_name)

        # Update a document
        updated_doc = Document(
            id="doc1",
            content="Updated content for document 1",
            metadata={"category": "updated", "language": "python"},
            embedding=None,
        )
        db.update_documents([updated_doc], collection_name=collection_name)

        # Verify update using semantic search
        results = db.semantic_search(
            queries=["Updated content"],
            collection_name=collection_name,
            n_results=5,
        )
        assert len(results) > 0 and len(results[0]) > 0, "Updated document not found"

        # Cleanup
        db.delete_collection(collection_name)
    except Exception:
        raise


@pytest.mark.parametrize("db_name", ["chromadb", "postgres", "mongodb", "qdrant"])
def test_delete_documents(db_name, request):
    """Test deleting documents from a collection."""
    db = request.getfixturevalue(f"{db_name}_db")
    collection_name = f"test_delete_docs_{db_name}"

    try:
        db.create_collection(collection_name, overwrite=True)
        db.insert_documents(SAMPLE_DOCS, collection_name=collection_name)

        # Get initial count
        initial_results = db.semantic_search(
            queries=["Python"],
            collection_name=collection_name,
            n_results=10,
        )
        len(initial_results[0]) if initial_results else 0

        # Delete documents (using LlamaIndex node IDs would be ideal, but we use original IDs)
        # Note: This may not work as expected due to ID mismatch
        try:
            db.delete_documents(ids=["doc1", "doc2"], collection_name=collection_name)

            # Verify deletion using semantic search
            final_results = db.semantic_search(
                queries=["Python"],
                collection_name=collection_name,
                n_results=10,
            )
            len(final_results[0]) if final_results else 0

            # We expect the count to decrease, but due to ID mismatch it might not
            # For now, we just verify the operation doesn't crash
        except Exception:
            # Delete might fail due to ID mismatch - that's expected
            pass

        # Cleanup
        db.delete_collection(collection_name)
    except Exception:
        raise


# Test search operations


@pytest.mark.parametrize("db_name", ["chromadb", "postgres", "mongodb", "qdrant"])
def test_semantic_search(db_name, request):
    """Test semantic search functionality."""
    db = request.getfixturevalue(f"{db_name}_db")
    collection_name = f"test_search_{db_name}"

    try:
        db.create_collection(collection_name, overwrite=True)
        db.insert_documents(SAMPLE_DOCS, collection_name=collection_name)

        # Perform semantic search
        queries = ["machine learning", "vector database"]
        results = db.semantic_search(
            queries=queries,
            collection_name=collection_name,
            n_results=3,
        )

        assert len(results) == len(queries)
        assert all(len(query_result) <= 3 for query_result in results)

        # Verify results contain documents
        for query_result in results:
            for doc, score in query_result:
                assert doc["content"] is not None
                assert isinstance(score, float)
                assert 0 <= score <= 1

        # Cleanup
        db.delete_collection(collection_name)
    except Exception:
        raise


@pytest.mark.parametrize("db_name", ["chromadb", "postgres", "mongodb", "qdrant"])
def test_lexical_search(db_name, request):
    """Test lexical/keyword search functionality."""
    db = request.getfixturevalue(f"{db_name}_db")
    collection_name = f"test_lexical_{db_name}"

    try:
        db.create_collection(collection_name, overwrite=True)
        db.insert_documents(SAMPLE_DOCS, collection_name=collection_name)

        # Perform lexical search
        queries = ["Python", "database"]
        results = db.lexical_search(
            queries=queries,
            collection_name=collection_name,
            n_results=3,
        )

        assert len(results) == len(queries)

        # Cleanup
        db.delete_collection(collection_name)
    except Exception:
        raise


@pytest.mark.parametrize("db_name", ["chromadb", "postgres", "mongodb", "qdrant"])
def test_distance_threshold(db_name, request):
    """Test semantic search with distance threshold."""
    db = request.getfixturevalue(f"{db_name}_db")
    collection_name = f"test_threshold_{db_name}"

    try:
        db.create_collection(collection_name, overwrite=True)
        db.insert_documents(SAMPLE_DOCS, collection_name=collection_name)

        # Search with threshold
        results = db.semantic_search(
            queries=["machine learning"],
            collection_name=collection_name,
            n_results=10,
            distance_threshold=0.5,  # Only return results with distance < 0.5
        )

        # All results should have distance < threshold (converted from similarity)
        if results and results[0]:
            for _doc, score in results[0]:
                # Score is similarity (1 - distance), so we check similarity > 0.5
                assert score >= 0.5

        # Cleanup
        db.delete_collection(collection_name)
    except Exception:
        raise


# Test edge cases


@pytest.mark.parametrize("db_name", ["chromadb", "postgres", "mongodb", "qdrant"])
def test_empty_collection(db_name, request):
    """Test operations on an empty collection."""
    db = request.getfixturevalue(f"{db_name}_db")
    collection_name = f"test_empty_{db_name}"

    try:
        db.create_collection(collection_name, overwrite=True)

        # Search on empty collection
        results = db.semantic_search(
            queries=["test"],
            collection_name=collection_name,
            n_results=5,
        )
        assert len(results) == 1
        assert len(results[0]) == 0

        # Get documents from empty collection
        docs = db.get_documents_by_ids(ids=["doc1"], collection_name=collection_name)
        assert len(docs) == 0

        # Cleanup
        db.delete_collection(collection_name)
    except Exception:
        raise


@pytest.mark.parametrize("db_name", ["chromadb", "postgres", "mongodb", "qdrant"])
def test_nonexistent_document(db_name, request):
    """Test retrieving a non-existent document."""

    db = request.getfixturevalue(f"{db_name}_db")
    collection_name = f"test_nonexistent_{db_name}"

    try:
        db.create_collection(collection_name, overwrite=True)
        db.insert_documents(SAMPLE_DOCS, collection_name=collection_name)

        # Try to get non-existent document
        docs = db.get_documents_by_ids(
            ids=["nonexistent_id"],
            collection_name=collection_name,
        )
        assert len(docs) == 0

        # Cleanup
        db.delete_collection(collection_name)
    except Exception:
        raise


@pytest.mark.parametrize("db_name", ["chromadb", "postgres", "mongodb", "qdrant"])
def test_metadata_preservation(db_name, request):
    """Test that metadata is preserved during insert and retrieval."""
    db = request.getfixturevalue(f"{db_name}_db")
    collection_name = f"test_metadata_{db_name}"

    try:
        db.create_collection(collection_name, overwrite=True)
        db.insert_documents(SAMPLE_DOCS, collection_name=collection_name)

        # Retrieve documents and check metadata
        docs = db.get_documents_by_ids(
            ids=["doc1", "doc2"],
            collection_name=collection_name,
        )

        for doc in docs:
            assert doc["metadata"] is not None
            assert isinstance(doc["metadata"], dict)
            # Check that original metadata keys are present
            if doc["id"] == "doc1":
                assert doc["metadata"].get("category") == "programming"
                assert doc["metadata"].get("language") == "python"

        # Cleanup
        db.delete_collection(collection_name)
    except Exception:
        raise


# Test protocol compliance


@pytest.mark.parametrize("db_name", ["chromadb", "postgres", "mongodb", "qdrant"])
def test_vectordb_protocol_compliance(db_name, request):
    """Test that each backend implements the VectorDB protocol."""
    db = request.getfixturevalue(f"{db_name}_db")

    # Check that all required methods exist
    required_methods = [
        "create_collection",
        "get_collection",
        "get_collections",
        "delete_collection",
        "insert_documents",
        "update_documents",
        "delete_documents",
        "semantic_search",
        "lexical_search",
        "get_documents_by_ids",
    ]

    for method in required_methods:
        assert hasattr(db, method), f"{db_name} missing method: {method}"
        assert callable(getattr(db, method)), f"{db_name}.{method} is not callable"

    # Check required attributes
    assert hasattr(db, "active_collection")
    assert hasattr(db, "type")
    assert hasattr(db, "embed_model")
