"""Sync bridge from the (synchronous) LangGraph agent to the filesystem MCP server.

MCP clients are async; the rest of this codebase (matching_agent.py, cli.py,
streamlit_app.py) is synchronous. Rather than converting the whole app to async,
this module owns ONE background thread running a persistent asyncio event loop and a
single long-lived MCP ClientSession to filesystem_mcp_server.py (spawned once and
reused for every call, instead of paying subprocess-startup cost per call). It exposes
plain synchronous functions that the rest of the app calls like any other function.
"""
import asyncio
import atexit
import json
import os
import sys
import threading
from contextlib import AsyncExitStack

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

_SERVER_SCRIPT = os.path.join(os.path.dirname(__file__), "filesystem_mcp_server.py")

FILESYSTEM_SERVER = {
    "filesystem": {
        "command": sys.executable,
        "args": [_SERVER_SCRIPT],
        "transport": "stdio",
    }
}


class _FilesystemBridge:
    """Owns the background thread/event loop/session; call_tool() is the sync entrypoint."""

    def __init__(self):
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._tools_by_name: dict[str, object] = {}
        self._ready = threading.Event()
        self._stop_event: asyncio.Event | None = None
        self._start_lock = threading.Lock()
        self._error: BaseException | None = None

    def _ensure_started(self) -> None:
        with self._start_lock:
            if self._thread is not None:
                if self._error is not None:
                    raise RuntimeError("filesystem MCP server failed to start") from self._error
                return
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(target=self._run_loop, daemon=True, name="mcp-filesystem-bridge")
            self._thread.start()
            if not self._ready.wait(timeout=30):
                raise RuntimeError("Timed out starting filesystem MCP server")
            if self._error is not None:
                raise RuntimeError("filesystem MCP server failed to start") from self._error

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._main())
        except BaseException as exc:  # noqa: BLE001 - surface startup failure to caller thread
            self._error = exc
            self._ready.set()

    async def _main(self) -> None:
        self._stop_event = asyncio.Event()
        client = MultiServerMCPClient(FILESYSTEM_SERVER)
        async with AsyncExitStack() as stack:
            session = await stack.enter_async_context(client.session("filesystem"))
            tools = await load_mcp_tools(session)
            self._tools_by_name = {t.name: t for t in tools}
            self._ready.set()
            await self._stop_event.wait()

    def call_tool(self, name: str, arguments: dict):
        self._ensure_started()
        if name not in self._tools_by_name:
            raise ValueError(f"Unknown MCP tool: {name} (available: {sorted(self._tools_by_name)})")
        future = asyncio.run_coroutine_threadsafe(self._tools_by_name[name].ainvoke(arguments), self._loop)
        return future.result()

    def shutdown(self, timeout: float = 5.0) -> None:
        if self._loop is None or self._stop_event is None:
            return
        self._loop.call_soon_threadsafe(self._stop_event.set)
        if self._thread is not None:
            self._thread.join(timeout=timeout)


def content_texts(result) -> list[str]:
    """langchain_mcp_adapters returns tool results as a list of content blocks
    (dicts with a "type"/"text" key) rather than a plain string - normalize to text.
    Public so other MCP client scripts (e.g. demo_multi_mcp.py) can reuse it.
    """
    if isinstance(result, str):
        return [result]
    if isinstance(result, list):
        return [block.get("text", "") for block in result if isinstance(block, dict) and block.get("type") == "text"]
    return [str(result)]


_bridge = _FilesystemBridge()
atexit.register(_bridge.shutdown)


def list_resume_files() -> list[str]:
    """List all resume filenames, via the filesystem MCP server."""
    result = _bridge.call_tool("list_resume_files", {})
    return content_texts(result)


def read_resume_file(filename: str) -> str:
    """Read one resume's raw text content, via the filesystem MCP server."""
    result = _bridge.call_tool("read_resume_file", {"filename": filename})
    return "".join(content_texts(result))


def batch_process(filenames: list[str] | None = None) -> dict:
    """Read multiple (or all) resumes in one round trip, via the filesystem MCP server."""
    result = _bridge.call_tool("batch_process", {"filenames": filenames})
    return json.loads("".join(content_texts(result)))


def watch_directory(timeout_seconds: float | None = None, poll_interval: float | None = None) -> dict:
    """Poll the resume directory for new/modified files, via the filesystem MCP server."""
    result = _bridge.call_tool(
        "watch_directory",
        {"timeout_seconds": timeout_seconds, "poll_interval": poll_interval},
    )
    return json.loads("".join(content_texts(result)))


def shutdown() -> None:
    """Stop the background bridge thread and close the MCP session/subprocess."""
    _bridge.shutdown()
