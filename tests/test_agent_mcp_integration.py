"""Integration tests: the agent side (mcp_client.py / resume_rag.py) talking to the
filesystem MCP server, exercising the same path nodes/search_resumes.py uses.
"""
import os

import mcp_client

SAMPLE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sample_data", "resumes"
)


def test_list_resume_files_matches_disk():
    on_disk = sorted(f for f in os.listdir(SAMPLE_DIR) if f.endswith(".txt"))
    assert mcp_client.list_resume_files() == on_disk


def test_read_resume_file_matches_disk():
    filenames = mcp_client.list_resume_files()
    assert filenames, "expected sample_data/resumes to be non-empty"
    name = filenames[0]
    with open(os.path.join(SAMPLE_DIR, name), encoding="utf-8") as f:
        expected = f.read()
    assert mcp_client.read_resume_file(name) == expected


def test_batch_process_returns_all_resumes():
    filenames = mcp_client.list_resume_files()
    result = mcp_client.batch_process()
    ok_names = {r["filename"] for r in result["results"] if r["status"] == "ok"}
    assert ok_names == set(filenames)


def test_resume_rag_indexes_via_mcp(tmp_path):
    from resume_rag import ResumeRAG

    rag = ResumeRAG(persist_dir=str(tmp_path / "chroma"))
    count = rag.index_resumes()
    assert count == len(mcp_client.list_resume_files())
