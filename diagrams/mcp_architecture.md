# MCP Architecture — Agent ↔ MCP Interaction

How the LangGraph agent, the filesystem MCP server, and the bonus fetch MCP server
fit together at runtime.

```mermaid
flowchart LR
    subgraph App["Sync process: cli.py / streamlit_app.py"]
        Graph["matching_agent.py\n(LangGraph StateGraph)"]
        RAG["resume_rag.py\n(ResumeRAG)"]
        Bridge["mcp_client.py\n(background thread +\npersistent asyncio loop)"]
    end

    subgraph FSProc["stdio subprocess"]
        FSServer["filesystem_mcp_server.py\n(FastMCP)"]
        Disk[("sample_data/resumes/*.txt")]
    end

    subgraph FetchProc["stdio subprocess (bonus)"]
        FetchServer["mcp-server-fetch"]
        Web[("public URLs")]
    end

    Graph --> RAG
    RAG -- "batch_process()" --> Bridge
    Bridge <-- "JSON-RPC 2.0 over stdio\n(tools/list, tools/call)" --> FSServer
    FSServer --> Disk

    Demo["demo_multi_mcp.py\n(bonus, standalone)"] -- "tools/call: fetch" --> FetchServer
    Demo -- "tools/call: list/read/batch_process" --> FSServer
    FetchServer --> Web
```

## Sequence: a single `search_resumes` node execution

```mermaid
sequenceDiagram
    participant Node as nodes/search_resumes.py
    participant RAG as resume_rag.ResumeRAG
    participant Bridge as mcp_client.py (bg thread)
    participant Server as filesystem_mcp_server.py

    Node->>RAG: index_resumes()
    RAG->>Bridge: batch_process(filenames=None)
    Note over Bridge: background loop already holds an open\nMCP ClientSession (started lazily on first call)
    Bridge->>Server: tools/call batch_process (JSON-RPC 2.0)
    Server->>Server: read every resume concurrently,\nper-file ok/not_found/error status
    Server-->>Bridge: CallToolResult (JSON content)
    Bridge-->>RAG: {"results": [...], "processed": N, "ok": N}
    RAG->>RAG: embed + upsert into Chroma collection
    Node->>RAG: search(query, top_k=10)
    RAG-->>Node: candidate_pool
```

## Notes

- Transport is **stdio**: `mcp_client.py` spawns `filesystem_mcp_server.py` as a
  subprocess once and keeps the session open for the life of the process (see
  `_FilesystemBridge` in [mcp_client.py](../mcp_client.py)) rather than re-spawning it
  per call.
- `filesystem_mcp_server.py` exposes the same functionality twice, deliberately:
  as **MCP resources** (`resume://list`, `resume://{filename}`, discoverable via
  `resources/list`) for generic MCP clients/inspectors, and as **MCP tools**
  (`list_resume_files`, `read_resume_file`, `batch_process`, `watch_directory`)
  because `langchain-mcp-adapters` loads tools (not resources) into LangChain/LangGraph.
- The bonus `fetch` server ([demo_multi_mcp.py](../demo_multi_mcp.py)) is intentionally
  kept out of the core graph/bridge so the graded test suite never depends on network
  access; it's a standalone script demonstrating multi-MCP usage.
