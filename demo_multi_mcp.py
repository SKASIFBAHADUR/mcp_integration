"""Bonus (Part B.2): multi-MCP demo - one agent-side client talking to TWO MCP servers.

Standalone script (not wired into the core LangGraph flow) so the graded test suite
stays network-independent: `python demo_multi_mcp.py [URL]`.

Servers:
  - filesystem: our filesystem_mcp_server.py (resume files)
  - fetch: the official `mcp-server-fetch` reference server (web content), started via
    `python -m mcp_server_fetch` - requires `pip install mcp-server-fetch`.
"""
import asyncio
import os
import sys

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from mcp_client import content_texts

_SERVER_SCRIPT = os.path.join(os.path.dirname(__file__), "filesystem_mcp_server.py")

SERVERS = {
    "filesystem": {
        "command": sys.executable,
        "args": [_SERVER_SCRIPT],
        "transport": "stdio",
    },
    "fetch": {
        "command": sys.executable,
        "args": ["-m", "mcp_server_fetch"],
        "transport": "stdio",
    },
}


async def demo_filesystem(client: MultiServerMCPClient) -> None:
    async with client.session("filesystem") as session:
        tools = {t.name: t for t in await load_mcp_tools(session)}
        filenames = content_texts(await tools["list_resume_files"].ainvoke({}))
        print(f"[filesystem] resumes on server: {filenames}")
        first = filenames[0] if filenames else None
        if first:
            content = "".join(content_texts(await tools["read_resume_file"].ainvoke({"filename": first})))
            print(f"[filesystem] first ~120 chars of {first}: {content[:120]!r}")


async def demo_fetch(client: MultiServerMCPClient, url: str) -> None:
    try:
        async with client.session("fetch") as session:
            tools = {t.name: t for t in await load_mcp_tools(session)}
            if "fetch" not in tools:
                print(f"[fetch] server exposes: {sorted(tools)} (no 'fetch' tool found)")
                return
            result = await tools["fetch"].ainvoke({"url": url})
            text = "".join(content_texts(result))
            print(f"[fetch] {url} -> {text[:200]!r}...")
    except Exception as exc:  # noqa: BLE001 - demo script, report and continue
        print(f"[fetch] could not reach the fetch MCP server ({exc}). "
              f"Install it with: pip install mcp-server-fetch")


async def main() -> None:
    url = sys.argv[1] if len(sys.argv) > 1 else "https://example.com"
    client = MultiServerMCPClient(SERVERS)
    await demo_filesystem(client)
    await demo_fetch(client, url)


if __name__ == "__main__":
    asyncio.run(main())
