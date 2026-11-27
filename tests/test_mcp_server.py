"""Tests for filesystem_mcp_server.py: resource/tool discovery, reads, errors,
batch_process, watch_directory - via a real stdio MCP client/server round trip.
"""
import json
import os
import sys

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import AnyUrl

SERVER_SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "filesystem_mcp_server.py")


@pytest.fixture
def resume_dir(tmp_path):
    d = tmp_path / "resumes"
    d.mkdir()
    (d / "alice.txt").write_text("Alice resume: Python, 5 years experience.")
    (d / "bob.txt").write_text("Bob resume: Java, 3 years experience.")
    return str(d)


def _server_params(resume_dir: str, **extra_env: str) -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=[SERVER_SCRIPT],
        env={"RESUME_DIR": resume_dir, **extra_env},
    )


def _tool_value(result):
    """Unwrap a CallToolResult into plain Python data (structured content or parsed JSON text)."""
    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        return structured
    text = "".join(getattr(block, "text", "") for block in result.content)
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return text


async def test_resource_and_tool_discovery(resume_dir):
    async with stdio_client(_server_params(resume_dir)) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            tool_names = {t.name for t in tools.tools}
            assert {"list_resume_files", "read_resume_file", "batch_process", "watch_directory"} <= tool_names

            resources = await session.list_resources()
            resource_uris = {str(r.uri) for r in resources.resources}
            assert "resume://list" in resource_uris

            templates = await session.list_resource_templates()
            template_uris = {t.uriTemplate for t in templates.resourceTemplates}
            assert "resume://{filename}" in template_uris


async def test_read_resource_matches_disk(resume_dir):
    async with stdio_client(_server_params(resume_dir)) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.read_resource(AnyUrl("resume://alice.txt"))
            content = "".join(c.text for c in result.contents if hasattr(c, "text"))
            with open(os.path.join(resume_dir, "alice.txt"), encoding="utf-8") as f:
                assert content == f.read()


async def test_read_missing_resource_raises(resume_dir):
    async with stdio_client(_server_params(resume_dir)) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            with pytest.raises(Exception):
                await session.read_resource(AnyUrl("resume://missing.txt"))


async def test_batch_process_partial_failure(resume_dir):
    async with stdio_client(_server_params(resume_dir)) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(
                "batch_process", {"filenames": ["alice.txt", "does_not_exist.txt"]}
            )
            data = _tool_value(result)
            by_name = {r["filename"]: r for r in data["results"]}
            assert by_name["alice.txt"]["status"] == "ok"
            assert by_name["does_not_exist.txt"]["status"] == "not_found"
            assert data["ok"] == 1


async def test_watch_directory_detects_new_file(resume_dir):
    import asyncio

    async def _write_new_file_soon():
        await asyncio.sleep(1.0)
        with open(os.path.join(resume_dir, "carol.txt"), "w", encoding="utf-8") as f:
            f.write("Carol resume: Go, 2 years experience.")

    async with stdio_client(_server_params(resume_dir)) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            _, result = await asyncio.gather(
                _write_new_file_soon(),
                session.call_tool(
                    "watch_directory", {"timeout_seconds": 4, "poll_interval": 0.5}
                ),
            )
            data = _tool_value(result)
            assert "carol.txt" in data["new_files"]


async def test_path_traversal_rejected(resume_dir):
    async with stdio_client(_server_params(resume_dir)) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("read_resume_file", {"filename": "../../etc/passwd"})
            assert result.isError
