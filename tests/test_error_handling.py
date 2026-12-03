"""VECTOR-R001.4: a dimension mismatch and an unsupported profile are typed refusals."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from vector_mcp.vectordb.base import VectorDBFactory, document_embeddings


@pytest.mark.spec("VECTOR-R001.4")
def test_dimension_mismatch_and_unsupported_profile_are_typed_refusals() -> None:
    embedder = MagicMock()
    embedder.get_text_embedding_batch = None
    embedder.get_query_embedding.return_value = [0.1, 0.2, 0.3]
    docs = [{"id": "a", "content": "text", "embedding": [0.1, 0.2]}]

    with pytest.raises(ValueError, match="^vector_dimension_mismatch$"):
        document_embeddings(docs, embedder, 3)
    assert document_embeddings(docs, embedder, 2) == [[0.1, 0.2]]

    with pytest.raises(ValueError, match="^vector_database_type_unsupported$"):
        VectorDBFactory.create_vector_database("removed_profile")
