# MCP Integration — Filesystem MCP Server for a LangGraph Recruiting Agent

This project's main deliverable is an **MCP (Model Context Protocol) integration**:
convert a set of custom file system tools into a standards-compliant MCP server,
refactor a LangGraph agent to consume that server through an MCP client instead of
importing the tools directly, and demonstrate an agent using more than one MCP server.
It's built on top of an existing LangGraph recruiting agent (job description → resume
search/ranking → conversational refinement) that serves as the concrete use case the
MCP server backs - see [The recruiting agent](#the-recruiting-agent-background) below
for that context.

## What's implemented

| Requirement | Where |
|---|---|
| Convert file system tools to MCP | [filesystem_mcp_server.py](filesystem_mcp_server.py) wraps `file_tools.py` |
| JSON-RPC 2.0 compliant interface, resource discovery, error handling | `FastMCP` server over stdio - resources + tools, both auto-discoverable |
| `watch_directory()` | bounded poll for new/modified resumes |
| `batch_process()` | concurrent multi-file read with per-file status |
| Configuration management | `ServerConfig` (env-var driven) |
| Replace custom tools in the agent | `mcp_client.py` replaces the direct `file_tools` import in `resume_rag.py` |
| Multi-MCP integration (bonus) | [demo_multi_mcp.py](demo_multi_mcp.py) - filesystem server + `mcp-server-fetch` |
| State machine / workflow diagram | [diagrams/mcp_architecture.md](diagrams/mcp_architecture.md) |
| Test scenarios | [tests/test_mcp_server.py](tests/test_mcp_server.py), [tests/test_agent_mcp_integration.py](tests/test_agent_mcp_integration.py) |

## Part A — `filesystem_mcp_server.py`

A `FastMCP` server (JSON-RPC 2.0 over stdio):

- **Resources** (discoverable via `resources/list` / `resources/templates/list`):
  `resume://list`, `resume://{filename}`.
- **Tools** (discoverable via `tools/list`): `list_resume_files`, `read_resume_file`,
  and two new MCP-specific capabilities —
  - `batch_process(filenames=None)` — reads many/all resumes concurrently, returning
    a per-file `ok` / `not_found` / `error` status instead of failing the whole call.
  - `watch_directory(timeout_seconds, poll_interval)` — bounded poll of the resume
    directory, reporting new/modified files detected during the window.
- **Configuration**: `ServerConfig` (resume directory, poll interval, max batch size)
  loaded from environment variables.
- **Error handling / security**: bad filenames raise clean MCP errors (not crashes);
  `file_tools._safe_path` rejects path traversal.

Run it standalone (e.g. to inspect with the
[MCP Inspector](https://github.com/modelcontextprotocol/inspector)):

```bash
source .venv/bin/activate
python filesystem_mcp_server.py
```

## Part B — agent refactor (`mcp_client.py`, `resume_rag.py`, `cli.py`)

- **`mcp_client.py`** replaces the direct `file_tools` import: it owns a background
  thread running a persistent asyncio event loop and a single long-lived MCP session
  to `filesystem_mcp_server.py` (started lazily, reused for every call — no per-call
  subprocess spawn), exposing plain sync functions (`list_resume_files`,
  `read_resume_file`, `batch_process`, `watch_directory`) that the rest of this
  (synchronous) codebase calls like any other function.
- **`resume_rag.py`** now indexes resumes via `mcp_client.batch_process()` instead of
  `file_tools.load_all_resumes()` — `file_tools.py` itself is only imported *inside*
  `filesystem_mcp_server.py` now.
- **`cli.py --watch [SECONDS]`** demonstrates `watch_directory()` by checking for new
  resumes before the initial screening run:
  ```bash
  python cli.py --watch          # watches for 10s (default)
  python cli.py --watch 30       # custom duration
  ```

## Bonus — multi-MCP (`demo_multi_mcp.py`)

One client, two independent MCP servers: `filesystem_mcp_server.py` plus the official
`mcp-server-fetch` reference server, demonstrating an agent-side client using multiple
MCP resources in one script (kept standalone so the graded test suite stays
network-independent):

```bash
python demo_multi_mcp.py https://example.com
```

## Diagrams & tests

- [diagrams/mcp_architecture.md](diagrams/mcp_architecture.md) — component + sequence
  diagram of the agent ↔ MCP interaction.
- [tests/test_mcp_server.py](tests/test_mcp_server.py) — resource/tool discovery,
  reads matching disk, missing-file errors, `batch_process` partial failure,
  `watch_directory` detection, path-traversal rejection (all against a real stdio
  client/server round trip).
- [tests/test_agent_mcp_integration.py](tests/test_agent_mcp_integration.py) — the
  agent-side path (`mcp_client.py` / `resume_rag.py`) end-to-end through MCP.

## Prerequisites & versioning note

No new API keys are required — MCP servers here make no LLM calls;
`OPENROUTER_API_KEY` is only used by `agent_tools.py`, as before.

```bash
pip install -r requirements.txt   # now also installs mcp, langchain-mcp-adapters, mcp-server-fetch
```

`requirements.txt` pins `mcp>=1.6.0,<2.0.0` and `langchain-mcp-adapters>=0.1.0,<0.4.0`.
The `mcp` SDK's v2 line (default on a bare `pip install mcp`) renamed
`FastMCP`→`MCPServer` and reworked the client API, and `langchain-mcp-adapters` is
archived upstream in favor of a beta `langchain[mcp]` namespace that would require
bumping the core `langchain` dependency. Pinning to the stable v1-style API keeps
this project on well-documented, non-beta releases.

## Setup

```bash
# 1. Create/activate the virtual environment (Python 3.12 via Homebrew)
python3.12 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure your LLM key (OpenRouter, OpenAI-compatible)
cp .env.example .env
# then edit .env and set OPENROUTER_API_KEY (and optionally OPENROUTER_MODEL)
```

Resume search embeddings run **locally** via ChromaDB's default ONNX embedding model —
no embeddings API key is required. Only chat completions (requirement extraction, intent
routing, comparisons, interview questions, deep-dive/final recommendation) call out to
OpenRouter.

## Running it

```bash
source .venv/bin/activate

# CLI chat
python cli.py

# Streamlit chat UI
streamlit run streamlit_app.py

# Tests (structural tests always run; conversation tests need OPENROUTER_API_KEY)
pytest
```

The CLI/Streamlit apps default to [sample_data/job_description.txt](sample_data/job_description.txt)
and the 6 sample resumes in [sample_data/resumes/](sample_data/resumes/).

## The recruiting agent (background)

The MCP server/client above exist to serve this agent - included here as context for
how the MCP layer is used, not the main point of this repo.

The agent implements three capability areas:

- **Agent architecture** — a LangGraph `StateGraph` (`matching_agent.py`) tracking
  conversation history, parsed job requirements, and the current candidate shortlist
  through the workflow `Parse JD → Extract Requirements → Search Resumes → Rank
  Candidates → Generate Report → Human Feedback Loop`, plus tools for requirement
  extraction, head-to-head candidate comparison, and interview question generation.
- **Interactive features** — a conversational interface that accepts natural language
  queries ("Find me candidates with React and 3+ years experience", "Compare the top 3
  matches side by side", "Why did John rank higher than Jane?") and iteratively
  re-ranks/explains changes as requirements evolve mid-conversation.
- **Advanced capabilities** — a multi-round screening funnel (initial shortlist → deep-dive
  second round → final hire/no-hire recommendation) with explainability: matched/missing
  requirements, resume excerpts, and improvement suggestions for borderline candidates.

### Architecture

```
START → parse_jd → extract_requirements → search_resumes → rank_candidates
      → generate_report → human_feedback ⇄ (refine / compare / explain /
        interview questions / advance round / end)
```

- **`agent_state.py`** — `AgentState` TypedDict threaded through every node (messages,
  requirements, candidate pool, shortlist, round, comparison result, recommendation,
  change history).
- **`matching_agent.py`** — builds and compiles the LangGraph `StateGraph`, using
  `interrupt_before=["human_feedback"]` so each user turn resumes exactly at the router
  node instead of re-running the pipeline from `START`.
- **`nodes/`** — one module per graph node (`parse_jd`, `extract_requirements`,
  `search_resumes`, `rank_candidates`, `generate_report`, `human_feedback` (intent
  router), `compare_candidates`, `generate_questions`, `second_round`,
  `final_recommendation`).
- **`agent_tools.py`** — `extract_requirements`, `compare_candidates`,
  `generate_interview_questions` — the new tools for this milestone, backed by the
  OpenRouter LLM.
- **`file_tools.py`** — Milestone 1 file system tools (list/read resumes). Now used
  only *inside* `filesystem_mcp_server.py`; the agent no longer imports it directly
  (see [Part A](#part-a--filesystem_mcp_serverpy) above).
- **`filesystem_mcp_server.py`** — MCP server (JSON-RPC 2.0 over stdio) exposing the
  resume file system as MCP resources/tools, plus `batch_process()` and
  `watch_directory()`.
- **`mcp_client.py`** — sync bridge the agent uses to call the MCP server without
  converting the whole (synchronous) app to async.
- **`resume_rag.py`** — Milestone 2 semantic search over resumes via a local ChromaDB
  collection; loads resume content via `mcp_client.batch_process()`.
- **`job_matcher.py`** — Milestone 2 scoring/ranking (must-have/nice-to-have keyword
  matching + years-of-experience heuristic).
- **`config.py`** — loads `.env` and builds the shared `ChatOpenAI` client pointed at
  OpenRouter.
- **`cli.py`** / **`streamlit_app.py`** — chat front-ends over the same compiled graph.
- **`diagrams/state_machine.md`** — Mermaid state diagram (see also section below).
- **`diagrams/mcp_architecture.md`** — agent ↔ MCP interaction diagram.
- **`tests/`** — `test_graph_structure.py` (structural, no LLM calls) and
  `test_conversations.py` (6 scripted end-to-end conversation flows, live LLM calls,
  auto-skipped without `OPENROUTER_API_KEY`), plus `test_mcp_server.py` and
  `test_agent_mcp_integration.py` for the MCP layer.

## State machine

See [diagrams/state_machine.md](diagrams/state_machine.md) for the full Mermaid diagram
and instructions to render a PNG from the live compiled graph.

## Demo script (e.g. for recording a walkthrough video)

1. Show the MCP server standalone (optional, for narration):
   ```bash
   source .venv/bin/activate
   python filesystem_mcp_server.py   # Ctrl+C to stop once you've shown it
   ```
2. Show `watch_directory()` detecting a new resume (single terminal, no second tab
   needed - the copy is backgrounded 3s in the future):
   ```bash
   (sleep 3 && cp sample_data/resumes/jane_doe.txt sample_data/resumes/demo_new_candidate.txt) &
   python cli.py --watch 10
   ```
   Wait for "New resumes detected: demo_new_candidate.txt", then press Enter at the
   job-description prompt to continue into the normal flow below. Afterwards clean up:
   `rm -f sample_data/resumes/demo_new_candidate.txt`.
   (Or start plainly with `streamlit run streamlit_app.py` / `python cli.py` if you
   don't need the watch step - paste in `sample_data/job_description.txt` for Streamlit.)
3. Once the initial report appears, drive the conversation with prompts such as:
   - `Find me candidates with React and 3+ years experience` — natural language
     refinement, re-ranks against `jane_doe.txt` (has React).
   - `Compare the top 3 matches side by side` — head-to-head comparison.
   - `Why did John rank higher than Jane?` — explains a ranking using
     `john_smith.txt` / `jane_doe.txt` score breakdowns.
   - `Let's move to the second round.` then `Move to the final round and give
     recommendations.` — advances the multi-round screening funnel.
   - `Generate interview questions for maria_garcia.txt` — targeted interview questions.
   - `quit` — ends the session.
4. Bonus multi-MCP demo: `python demo_multi_mcp.py https://example.com` — one
   client, two independent MCP servers (filesystem + fetch).
5. Run `pytest -v` to show all test scenarios (below) passing on screen.

## Test scenarios

Agent conversation flows, implemented in [tests/test_conversations.py](tests/test_conversations.py):

1. Happy path end-to-end (all 3 rounds → final recommendation)
2. Natural language search refinement ("Find me candidates with React and 3+ years experience")
3. Comparison request ("Compare the top 3 matches side by side")
4. Explain a ranking ("Why did X rank higher than Y?")
5. Mid-conversation criteria change triggering a re-rank
6. Interview question generation for a named candidate
7. Borderline candidate receiving improvement suggestions instead of a flat rejection

MCP layer, implemented in [tests/test_mcp_server.py](tests/test_mcp_server.py) and
[tests/test_agent_mcp_integration.py](tests/test_agent_mcp_integration.py):

8. Resource/tool discovery (`resources/list`, `resources/templates/list`, `tools/list`)
9. Reading a resource matches the file on disk; reading a missing resume raises cleanly
10. `batch_process` returns per-file ok/not_found status instead of failing the whole batch
11. `watch_directory` detects a file created mid-poll-window
12. Path traversal in `read_resume_file` is rejected
13. `resume_rag.py`/`mcp_client.py` reads match the resumes on disk end-to-end through MCP
