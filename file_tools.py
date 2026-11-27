"""Milestone 1: file system tools for listing and reading resume files."""
import os

from langchain_core.tools import tool

RESUME_DIR = os.environ.get(
    "RESUME_DIR", os.path.join(os.path.dirname(__file__), "sample_data", "resumes")
)


def _safe_path(filename: str) -> str:
    """Resolve filename inside RESUME_DIR, rejecting path traversal / absolute paths."""
    candidate = os.path.realpath(os.path.join(RESUME_DIR, os.path.basename(filename)))
    resume_root = os.path.realpath(RESUME_DIR)
    if os.path.commonpath([candidate, resume_root]) != resume_root:
        raise ValueError(f"Invalid filename: {filename}")
    return candidate


@tool
def list_resume_files() -> list[str]:
    """List all resume filenames available in the resume directory."""
    if not os.path.isdir(RESUME_DIR):
        return []
    return sorted(f for f in os.listdir(RESUME_DIR) if f.endswith(".txt"))


@tool
def read_resume_file(filename: str) -> str:
    """Read and return the raw text content of a single resume file by filename."""
    path = _safe_path(filename)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Resume file not found: {filename}")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()
