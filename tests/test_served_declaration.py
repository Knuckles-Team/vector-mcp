"""The served `connector://resources` declaration round-trips its link edges (CONN-VECTOR-MCP-CONNECTOR-CONTENT-R003)."""

from __future__ import annotations

import asyncio

import pytest
from fastmcp import Client
from scion_sdk.connector import build_server
from scion_sdk.manifest.sources import IngestSourceDeclaration

EXPECTED = [("vector-collections", "code-data-link", "anchor")]


@pytest.mark.spec("CONN-VECTOR-MCP-CONNECTOR-CONTENT-R003")
def test_the_served_declaration_carries_the_declared_edges() -> None:
    mcp = build_server("vector_mcp", command_args=[])[1]

    async def read() -> str:
        async with Client(mcp) as client:
            return (await client.read_resource("connector://resources"))[0].text

    declaration = IngestSourceDeclaration.model_validate_json(asyncio.run(read()))
    edges = sorted(
        (s.source_id, e.contract, e.role) for s in declaration.sources for e in s.edges
    )
    assert edges == sorted(EXPECTED)
