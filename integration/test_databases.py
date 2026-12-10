"""Smoke tests that drive each service backend through its production constructor."""

import time

import pytest


@pytest.fixture
def sample_docs():
    return [
        {"id": "1", "content": "Test doc 1", "metadata": {"key": "val1"}},
        {"id": "2", "content": "Test doc 2", "metadata": {"key": "val2"}},
    ]


def test_pgvector_integration(postgres_db, sample_docs):
    postgres_db.create_collection("test_col_int", overwrite=True)
    postgres_db.insert_documents(sample_docs, collection_name="test_col_int")
    results = postgres_db.semantic_search(["Test"], collection_name="test_col_int")
    assert len(results) > 0


def test_mongodb_integration(mongodb_db, sample_docs):
    mongodb_db.create_collection("test_col_mongo", overwrite=True)
    mongodb_db.insert_documents(sample_docs, collection_name="test_col_mongo")
    count = mongodb_db.get_collection("test_col_mongo").count_documents({})
    assert count == 2


def test_qdrant_integration(qdrant_db, sample_docs):
    qdrant_db.create_collection("test_col_qdrant", overwrite=True)
    qdrant_db.insert_documents(sample_docs, collection_name="test_col_qdrant")
    time.sleep(1)
    results = qdrant_db.semantic_search(["Test"], collection_name="test_col_qdrant")
    assert len(results) > 0
