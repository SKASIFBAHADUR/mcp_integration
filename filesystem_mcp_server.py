"""MCP server exposing the resume file system as MCP resources/tools (JSON-RPC 2.0 over stdio).

Wraps file_tools.py (Milestone 1) and adds two MCP-specific capabilities:
  - batch_process(): read many resumes concurrently, with per-file status.
  - watch_directory(): poll the resume directory for new/changed files.

Resources (`resource://` URIs, discoverable via resources/list + resources/templates/list):
  - resume://list          -> JSON array of resume filenames
  - resume://{filename}    -> raw text content of one resume

Tools (discoverable via tools/list, invoked via tools/call) mirror the resources so the
agent side (which loads MCP *tools*, not resources, via langchain-mcp-adapters) can call
the same functionality: list_resume_files, read_resume_file, batch_process, watch_directory.

Run standalone: `python filesystem_mcp_server.py` (stdio transport).
"""
import asyncio
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from mcp.server.fastmcp import FastMCP

import file_tools

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("filesystem_mcp_server")


@dataclass
class ServerConfig:
    """Configuration for this server, loaded from environment variables."""

    resume_dir: str = file_tools.RESUME_DIR
    default_watch_timeout: float = float(os.environ.get("WATCH_DEFAULT_TIMEOUT", "10"))
    default_poll_interval: float = float(os.environ.get("WATCH_POLL_INTERVAL", "1.0"))
    max_batch_size: int = int(os.environ.get("MAX_BATCH_SIZE", "100"))


config = ServerConfig()
mcp = FastMCP("filesystem-resume-server")

_executor = ThreadPoolExecutor(max_workers=8)


# --------------------------------------------------------------------------
# Resources - read-only, URI-addressable, discovered via resources/list
# --------------------------------------------------------------------------

@mcp.resource("resume://list")
def resource_list_resumes() -> str:
    """List all resume filenames available on the server, as a JSON array."""
    return json.dumps(file_tools.list_resume_files.func())


@mcp.resource("resume://{filename}")
def resource_read_resume(filename: str) -> str:
    """Read the raw text content of a single resume file by filename."""
    return file_tools.read_resume_file.func(filename)


# --------------------------------------------------------------------------
# Tools - callable actions, discovered via tools/list, invoked via tools/call
# --------------------------------------------------------------------------

@mcp.tool()
def list_resume_files() -> list[str]:
    """List all resume filenames available in the resume directory."""
    return file_tools.list_resume_files.func()


@mcp.tool()
def read_resume_file(filename: str) -> str:
    """Read and return the raw text content of a single resume file by filename."""
    return file_tools.read_resume_file.func(filename)


@mcp.tool()
async def batch_process(filenames: list[str] | None = None) -> dict:
    """Read multiple resumes concurrently.

    If `filenames` is omitted, processes every resume on disk. Never raises for an
    individual bad filename - each result carries its own status so the caller gets
    partial results instead of a failed batch.
    """
    if filenames is None:
        filenames = file_tools.list_resume_files.func()
    if len(filenames) > config.max_batch_size:
        raise ValueError(f"Batch too large: {len(filenames)} > max {config.max_batch_size}")

    loop = asyncio.get_running_loop()

    def _read_one(name: str) -> dict:
        try:
            return {"filename": name, "status": "ok", "content": file_tools.read_resume_file.func(name)}
        except FileNotFoundError:
            return {"filename": name, "status": "not_found", "content": None}
        except Exception as exc:  # noqa: BLE001 - isolate per-file failures
            return {"filename": name, "status": "error", "content": None, "error": str(exc)}

    results = await asyncio.gather(*(loop.run_in_executor(_executor, _read_one, name) for name in filenames))
    return {
        "results": results,
        "processed": len(results),
        "ok": sum(1 for r in results if r["status"] == "ok"),
    }


@mcp.tool()
async def watch_directory(timeout_seconds: float | None = None, poll_interval: float | None = None) -> dict:
    """Poll the resume directory for new/modified resumes for up to `timeout_seconds`.

    Blocking (bounded) poll rather than a push subscription: simpler and deterministic
    to demo/test, at the cost of only detecting changes while the call is in flight.
    """
    timeout_seconds = timeout_seconds if timeout_seconds is not None else config.default_watch_timeout
    poll_interval = poll_interval if poll_interval is not None else config.default_poll_interval

    def _snapshot() -> dict[str, float]:
        if not os.path.isdir(config.resume_dir):
            return {}
        return {
            f: os.stat(os.path.join(config.resume_dir, f)).st_mtime
            for f in os.listdir(config.resume_dir)
            if f.endswith(".txt")
        }

    baseline = _snapshot()
    new_files: set[str] = set()
    modified_files: set[str] = set()
    start = time.monotonic()

    while time.monotonic() - start < timeout_seconds:
        await asyncio.sleep(poll_interval)
        current = _snapshot()
        for name, mtime in current.items():
            if name not in baseline:
                new_files.add(name)
            elif mtime != baseline[name] and name not in new_files:
                modified_files.add(name)
        baseline = current

    return {
        "new_files": sorted(new_files),
        "modified_files": sorted(modified_files),
        "watched_seconds": timeout_seconds,
        "directory": config.resume_dir,
    }


if __name__ == "__main__":
    logger.info("Starting filesystem_mcp_server (resume_dir=%s)", config.resume_dir)
    mcp.run(transport="stdio")
