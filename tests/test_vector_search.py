"""VECTOR-R001.2: semantic search embeds the query, asks the backend and returns ranked results."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from vector_mcp.vector_api import Api


@pytest.mark.spec("VECTOR-R001.2")
def test_semantic_search_succeeds(monkeypatch) -> None:
    database = MagicMock()
    monkeypatch.setattr(
        Api, "_partition_prefix", staticmethod(lambda _scope: "t_partition_")
    )
    monkeypatch.setattr(
        "vector_mcp.vector_api._create_database", lambda *_a, **_k: database
    )
    first = {"id": "a", "content": "first", "metadata": {"k": "v"}}
    second = {"id": "b", "content": "second", "metadata": {}}
    database.semantic_search.return_value = [[(first, 0.9), (second, 0.4)]]

    response = Api(embed_model=MagicMock()).semantic_search(
        db_type="medulla",
        collection_name="knowledge",
        question="topic",
        number_results=2,
    )

    assert [item["id"] for item in response["results"]] == ["a", "b"]
    assert [item["score"] for item in response["results"]] == [0.9, 0.4]
    assert set(response["results"][0]) == {"id", "content", "metadata", "score"}
    database.semantic_search.assert_called_once_with(
        ["topic"], "t_partition_knowledge", 2
    )
