"""A collection anchors the shared data key (CONN-VECTOR-MCP-CONNECTOR-CONTENT-R003)."""

from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import pytest
from scion_sdk.ingest import ContractSource, load_declaration
from scion_sdk.ingest.source_sync import SourceCheckpointState, SourceSyncRunner
from scion_sdk.links import get_contract, key_node_id, normalize_key

CONTRACT = get_contract("code-data-link")
SOURCE_ID = "vector-collections"


def _record(name: str, key: str) -> dict[str, str]:
    return {"collection_name": name, "collection_key": key}


class _Session:
    def __init__(self, records: list[dict[str, str]]) -> None:
        self.records, self.calls = records, 0

    async def tool_is_read_only(self, name: str) -> bool:
        return True

    async def call_tool(self, name: str, arguments: Mapping[str, Any]) -> Any:
        self.calls += 1
        return {"collections": self.records if self.calls == 1 else []}


class _Ingest:
    def __init__(self) -> None:
        self.batches: list[Any] = []

    async def submit(self, binding: Any, changes: Any) -> Any:
        self.batches.append(changes)
        return SimpleNamespace(batch_digest=f"digest-{len(self.batches)}")


class _Checkpoints:
    def __init__(self) -> None:
        self.stored: dict[tuple[str, str], tuple[Any, int]] = {}

    async def load(self, connector: str, source_id: str) -> Any:
        return self.stored.get(
            (connector, source_id),
            (SourceCheckpointState(connector=connector, source_id=source_id), 0),
        )

    async def store(self, state: Any, version: int) -> int:
        self.stored[(state.connector, state.source_id)] = (state, version + 1)
        return version + 1


async def _sync(records: list[dict[str, str]]) -> tuple[Any, Any]:
    ingest = _Ingest()
    runner = SourceSyncRunner(
        connector="vector-mcp",
        server="vector-mcp",
        session=_Session(records),
        ingest=ingest,
        checkpoints=_Checkpoints(),
        contract=ContractSource(digest="a" * 64),
    )
    spec = load_declaration("vector_mcp").source(SOURCE_ID)
    report = await runner.sync(spec, mode="full")
    assert report.state == "completed", report.reason
    return report, ingest.batches[0]


@pytest.mark.spec("CONN-VECTOR-MCP-CONNECTOR-CONTENT-R003")
def test_the_collection_source_declares_the_anchor_edge() -> None:
    spec = load_declaration("vector_mcp").source(SOURCE_ID)
    assert spec.record_type == "VectorCollection"
    (edge,) = spec.edges
    assert (edge.contract, edge.role, edge.relationship, edge.target_field) == (
        "code-data-link",
        "anchor",
        "hasLinkKey",
        "collection_key",
    )


@pytest.mark.spec("CONN-VECTOR-MCP-CONNECTOR-CONTENT-R003")
async def test_a_collection_carries_the_normalized_key_of_its_store_and_name() -> None:
    report, changes = await _sync(
        [
            _record("Knowledge", "collection:Qdrant.Knowledge"),
            _record("notes", "collection:qdrant.notes"),
        ]
    )
    expected = {
        "Knowledge": key_node_id(
            CONTRACT, normalize_key(CONTRACT, "collection:qdrant.knowledge")
        ),
        "notes": key_node_id(
            CONTRACT, normalize_key(CONTRACT, "collection:qdrant.notes")
        ),
    }
    assert {
        (r.source.id, r.target)
        for r in changes.relationships
        if r.relationship == "hasLinkKey"
    } == set(expected.items())
    keys = {e.id: e for e in changes.entities if e.node_type == "LinkKey"}
    assert keys[expected["notes"]].properties == {
        "contract": "code-data-link",
        "key": "collection:qdrant.notes",
    }
    assert report.link_refusals == 0


@pytest.mark.spec("CONN-VECTOR-MCP-CONNECTOR-CONTENT-R003")
async def test_an_unusable_key_refuses_one_edge_not_the_run() -> None:
    report, changes = await _sync(
        [_record("ok", "collection:qdrant.ok"), _record("a.b", "collection:qdrant.a.b")]
    )
    assert report.state == "completed"
    assert report.link_refusals == 1
    (sample,) = report.link_refusal_samples
    assert (sample.record_id, sample.code) == ("a.b", "LINK_KEY_INVALID")
    assert {
        r.source.id for r in changes.relationships if r.relationship == "hasLinkKey"
    } == {"ok"}
    assert {e.id for e in changes.entities if e.node_type == "VectorCollection"} >= {
        "ok",
        "a.b",
    }
