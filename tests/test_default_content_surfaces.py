"""CONN-VECTOR-MCP-CONNECTOR-CONTENT-R001: the server lists its packaged skills, ontology and prompts by default."""

from __future__ import annotations

import asyncio
import importlib
import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from fastmcp import Client

PACKAGE = "vector_mcp"
ROOT = Path(list(importlib.import_module(PACKAGE).__path__)[0])

pytestmark = pytest.mark.spec("CONN-VECTOR-MCP-CONNECTOR-CONTENT-R001")


def _declared():
    from scion_sdk.connector import build_server

    return build_server(PACKAGE, command_args=[])[1]


def _command():
    from vector_mcp.mcp_server import get_mcp_instance

    return get_mcp_instance([])[0]


async def _listings(server):
    async with Client(server) as client:
        resources = {str(r.uri) for r in await client.list_resources()}
        prompts = {p.name for p in await client.list_prompts()}
    return resources, prompts


@pytest.mark.parametrize("server", [_declared, _command])
def test_default_content_surfaces(server) -> None:
    resources, prompts = asyncio.run(_listings(server()))
    if list(ROOT.glob("skills/*/SKILL.md")):
        assert any(u.startswith("skill://") for u in resources)
    if list(ROOT.glob("ontology/*.ttl")):
        assert any(u.startswith("ontology://vector-mcp/") for u in resources)
    for path in ROOT.glob("prompts/*.json"):
        if not path.name.startswith("_"):
            assert path.stem in prompts


READ_RELEASE = """
import asyncio, sys
sys.path.insert(0, sys.argv[1])
import vector_mcp
assert vector_mcp.__file__.startswith(sys.argv[1]), vector_mcp.__file__
from fastmcp import Client
from vector_mcp.mcp_server import get_mcp_instance

async def main():
    async with Client(get_mcp_instance([])[0]) as client:
        assert "connector://release" in {str(r.uri) for r in await client.list_resources()}
        print((await client.read_resource("connector://release"))[0].text)

asyncio.run(main())
"""


def test_the_installed_wheel_serves_its_release_report(tmp_path) -> None:
    """The wheel is built and installed into a directory of its own, and its server is asked."""
    source, uv = Path(__file__).resolve().parents[1], shutil.which("uv")
    assert uv, "uv builds the wheel"
    subprocess.run(
        [uv, "build", "--wheel", "--out-dir", tmp_path / "dist", source],
        check=True,
        cwd=tmp_path,
    )
    (wheel,) = (tmp_path / "dist").glob("*.whl")
    site = tmp_path / "site"
    subprocess.run(
        [uv, "pip", "install", "--python", sys.executable, "--no-deps", "--target", site, wheel],
        check=True,
        cwd=tmp_path,
    )
    installed = {p.name for p in site.iterdir() if not p.name.endswith(".dist-info")}
    assert installed - {"bin", ".lock"} == {"vector_mcp"}, "the wheel installs only its own package"
    asked = subprocess.run(
        [sys.executable, "-c", READ_RELEASE, str(site)],
        check=True,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    project = tomllib.loads((source / "pyproject.toml").read_text())["project"]
    report = json.loads(asked.stdout.strip().splitlines()[-1])
    assert project["version"] in report.values()
