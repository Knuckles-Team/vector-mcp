import importlib
import json
from unittest.mock import MagicMock, patch

import pytest
from fastmcp import Client


class MockApiClient:
    def __init__(self):
        self.create_collection = MagicMock()
        self.add_documents = MagicMock()
        self.delete_collection = MagicMock()
        self.list_collections = MagicMock()
        self.collection_stats = MagicMock()
        self.get_item = MagicMock()
        self.semantic_search = MagicMock()
        self.lexical_search = MagicMock()
        self.search = MagicMock()

    def reset_mock(self):
        self.create_collection.reset_mock()
        self.add_documents.reset_mock()
        self.delete_collection.reset_mock()
        self.list_collections.reset_mock()
        self.collection_stats.reset_mock()
        self.get_item.reset_mock()
        self.semantic_search.reset_mock()
        self.lexical_search.reset_mock()
        self.search.reset_mock()


mock_api_instance = MockApiClient()
_APPROVED = {"arbora/approval_ref": "approval-test"}

mcp_server_module = importlib.import_module("vector_mcp.mcp_server")
get_mcp_instance = mcp_server_module.get_mcp_instance
mcp_server = mcp_server_module.mcp_server


@pytest.fixture
def mock_client_methods(monkeypatch):
    """Reset the mock client methods."""
    mock_api_instance.reset_mock()
    monkeypatch.setattr(mcp_server_module, "get_client", lambda: mock_api_instance)
    yield mock_api_instance


@pytest.mark.asyncio
async def test_health_check_route():
    """Assert the /health custom endpoint returns OK."""
    mcp, _, _ = get_mcp_instance()
    route = next(
        route for route in mcp._additional_http_routes if route.path == "/health"
    )
    response = await route.endpoint(None)
    assert response.status_code == 200
    assert json.loads(response.body.decode()) == {"status": "ok"}


@pytest.mark.asyncio
async def test_vector_collection_management_tools(mock_client_methods):
    """Verify tool registration and dependency execution for collection management."""
    mcp, _, _ = get_mcp_instance()
    # one client for the whole test: the session's request ids are the replay ledger's keys
    async with Client(mcp) as client:
        # 1. Test create_collection
        mock_client_methods.create_collection.return_value = {"status": "created"}
        res = await client.call_tool(
            "vector_create_collection",
            {
                "db_type": "medulla",
                "collection_name": "test_collection",
                "overwrite": True,
            },
            # a destructive tool runs only with an approval reference
            meta=_APPROVED,
        )
        # FastMCP call_tool returns a ToolResult. Inspect res.content[0].text
        assert "status" in res.content[0].text
        assert "created" in res.content[0].text
        mock_client_methods.create_collection.assert_called_once_with(
            db_type="medulla", collection_name="test_collection", overwrite=True
        )

        # 2. Test add_documents
        mock_client_methods.add_documents.return_value = {"status": "added"}
        mock_client_methods.reset_mock()
        res = await client.call_tool(
            "vector_add_documents",
            {
                "db_type": "medulla",
                "collection_name": "test_collection",
                "document_contents": ["Hello world"],
            },
            meta=_APPROVED,
        )
        assert "status" in res.content[0].text
        assert "added" in res.content[0].text
        mock_client_methods.add_documents.assert_called_once_with(
            db_type="medulla",
            collection_name="test_collection",
            document_contents=["Hello world"],
        )

        # 3. Test delete_collection
        mock_client_methods.delete_collection.return_value = {"status": "deleted"}
        mock_client_methods.reset_mock()
        res = await client.call_tool(
            "vector_delete_collection",
            {
                "db_type": "medulla",
                "collection_name": "test_collection",
                "confirm": True,
            },
            meta=_APPROVED,
        )
        assert "status" in res.content[0].text
        assert "deleted" in res.content[0].text
        mock_client_methods.delete_collection.assert_called_once_with(
            db_type="medulla", collection_name="test_collection", confirm=True
        )

        # 4. Test list_collections
        mock_client_methods.list_collections.return_value = {
            "collections": ["col1", "col2"]
        }
        mock_client_methods.reset_mock()
        res = await client.call_tool(
            "vector_list_collections",
            {
                "db_type": "medulla",
            },
        )
        assert "col1" in res.content[0].text
        mock_client_methods.list_collections.assert_called_once_with(db_type="medulla")

        # 5. The action-routed tool is gone
        with pytest.raises(Exception, match="Unknown tool"):
            await client.call_tool("vector_collection_management", {})


@pytest.mark.asyncio
@pytest.mark.spec("VECTOR-R001.3")
@pytest.mark.spec("VECTOR-R001.6")
async def test_vector_search_tools(mock_client_methods):
    """Verify tool registration and dependency execution for vector search."""
    mcp, _, _ = get_mcp_instance()
    # one client for the whole test: the session's request ids are the replay ledger's keys
    async with Client(mcp) as client:
        # 1. Test semantic_search
        mock_client_methods.semantic_search.return_value = {"results": []}
        res = await client.call_tool(
            "vector_semantic_search",
            {
                "db_type": "medulla",
                "collection_name": "test_collection",
                "question": "What is AI?",
                "number_results": 5,
            },
        )
        assert "results" in res.content[0].text
        mock_client_methods.semantic_search.assert_called_once_with(
            db_type="medulla",
            collection_name="test_collection",
            question="What is AI?",
            number_results=5,
        )

        # 2. Test lexical_search
        mock_client_methods.lexical_search.return_value = {"results": []}
        mock_client_methods.reset_mock()
        res = await client.call_tool(
            "vector_lexical_search",
            {
                "db_type": "medulla",
                "collection_name": "test_collection",
                "question": "What is AI?",
                "number_results": 3,
            },
        )
        assert "results" in res.content[0].text
        mock_client_methods.lexical_search.assert_called_once_with(
            db_type="medulla",
            collection_name="test_collection",
            question="What is AI?",
            number_results=3,
        )

        # 3. Test hybrid search
        mock_client_methods.search.return_value = {"results": []}
        mock_client_methods.reset_mock()
        res = await client.call_tool(
            "vector_search",
            {
                "db_type": "medulla",
                "collection_name": "test_collection",
                "question": "What is AI?",
                "number_results": 2,
                "semantic_weight": 0.7,
                "lexical_weight": 0.3,
                "rrf_k": 60,
            },
        )
        assert "results" in res.content[0].text
        mock_client_methods.search.assert_called_once_with(
            db_type="medulla",
            collection_name="test_collection",
            question="What is AI?",
            number_results=2,
            semantic_weight=0.7,
            lexical_weight=0.3,
            rrf_k=60,
        )

        # 4. Arguments the tool does not declare are rejected
        with pytest.raises(Exception, match="action"):
            await client.call_tool("vector_search", {"action": "invalid_action"})


@pytest.mark.asyncio
@pytest.mark.spec("CONN-VECTOR-MCP-DATA-PLATFORM-OPERATIONS-R001")
async def test_collection_stats_and_get_by_id(mock_client_methods):
    """Stats return the four fields and a get fetches one item by id."""
    mcp, _, _ = get_mcp_instance()
    stats = {
        "collection": "docs",
        "count": 4,
        "dimension": 3,
        "embedding_model": "embed-model",
        "distance_metric": "cosine",
    }
    mock_client_methods.collection_stats.return_value = stats
    mock_client_methods.get_item.return_value = {
        "collection": "docs",
        "item": {"id": "a", "content": "text", "metadata": {}},
    }
    async with Client(mcp) as client:
        res = await client.call_tool(
            "vector_collection_stats",
            {"db_type": "medulla", "collection_name": "docs"},
        )
        assert json.loads(res.content[0].text) == stats
        mock_client_methods.collection_stats.assert_called_once_with(
            db_type="medulla", collection_name="docs"
        )
        res = await client.call_tool(
            "vector_get_item",
            {"db_type": "medulla", "collection_name": "docs", "item_id": "a"},
        )
        assert json.loads(res.content[0].text)["item"]["id"] == "a"
        mock_client_methods.get_item.assert_called_once_with(
            db_type="medulla", collection_name="docs", item_id="a"
        )


def test_mcp_server_cli_execution():
    """Verify that mcp_server CLI runs as expected with mocked transport runs."""
    # Test stdio transport
    with (
        patch("sys.argv", ["mcp_server", "--transport", "stdio"]),
        patch("fastmcp.FastMCP.run") as mock_run,
    ):
        mcp_server()
        mock_run.assert_called_once_with(transport="stdio")

    # Network transports refuse to serve without client authentication
    # (scion-sdk served-security profile) ...
    for transport in ("sse", "streamable-http"):
        with (
            patch(
                "sys.argv",
                [
                    "mcp_server",
                    "--transport",
                    transport,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8000",
                ],
            ),
            patch("fastmcp.FastMCP.run") as mock_run,
            pytest.raises(SystemExit),
        ):
            mcp_server()
        mock_run.assert_not_called()

    # ... and serve once a JWT verifier and audience are configured.
    jwt_env = {
        "FASTMCP_SERVER_AUTH_JWT_JWKS_URI": "https://issuer.example.test/jwks",
        "FASTMCP_SERVER_AUTH_JWT_ISSUER": "https://issuer.example.test",
        "FASTMCP_SERVER_AUTH_JWT_AUDIENCE": "vector-mcp",
    }
    for transport in ("sse", "streamable-http"):
        with (
            patch.dict("os.environ", jwt_env),
            patch(
                "sys.argv",
                [
                    "mcp_server",
                    "--transport",
                    transport,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8000",
                    "--auth-type",
                    "jwt",
                ],
            ),
            patch("fastmcp.FastMCP.run") as mock_run,
        ):
            mcp_server()
            mock_run.assert_called_once_with(
                transport=transport, host="127.0.0.1", port=8000
            )

    # Test invalid transport (which results in SystemExit 2 via argparse parsing)
    with (
        patch("sys.argv", ["mcp_server", "--transport", "invalid-transport"]),
        pytest.raises(SystemExit) as exc_info,
    ):
        mcp_server()
    assert exc_info.value.code == 2


@pytest.mark.asyncio
async def test_every_tool_that_changes_a_collection_needs_an_approval(
    mock_client_methods,
):
    """Create, add and delete are served destructive and refuse an unapproved call."""
    mcp, _, _ = get_mcp_instance()
    writes = {
        "vector_create_collection": mock_client_methods.create_collection,
        "vector_add_documents": mock_client_methods.add_documents,
        "vector_delete_collection": mock_client_methods.delete_collection,
    }
    async with Client(mcp) as client:
        served = {tool.name: tool for tool in await client.list_tools()}
        for name, method in writes.items():
            assert served[name].annotations.destructive_hint is True
            assert served[name].annotations.read_only_hint is False
            method.reset_mock()
            with pytest.raises(Exception, match="approval_required"):
                await client.call_tool(name, {"db_type": "medulla"})
            method.assert_not_called()
