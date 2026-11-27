"""Milestone 2: RAG search over the resume corpus using ChromaDB (local embeddings).

Resume content is loaded via the filesystem MCP server (mcp_client.batch_process),
not by importing file_tools directly - file_tools.py is now server-internal only.
"""
import os

import chromadb

import mcp_client

CHROMA_DIR = os.path.join(os.path.dirname(__file__), ".chroma")
COLLECTION_NAME = "resumes"


class ResumeRAG:
    """Thin wrapper around a persistent Chroma collection of indexed resumes."""

    def __init__(self, persist_dir: str = CHROMA_DIR):
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(COLLECTION_NAME)

    def index_resumes(self, force: bool = False) -> int:
        """(Re)build the vector index from every resume file on disk. Returns count indexed."""
        if force:
            existing_ids = self._collection.get()["ids"]
            if existing_ids:
                self._collection.delete(ids=existing_ids)
        elif self._collection.count() > 0:
            return self._collection.count()

        batch = mcp_client.batch_process()
        resumes = {r["filename"]: r["content"] for r in batch["results"] if r["status"] == "ok"}
        if not resumes:
            return 0
        self._collection.add(
            ids=list(resumes.keys()),
            documents=list(resumes.values()),
            metadatas=[{"filename": fn} for fn in resumes],
        )
        return len(resumes)

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """Semantic search over resumes; returns [{id, filename, text, distance}, ...]."""
        if self._collection.count() == 0:
            self.index_resumes()
        n_results = min(top_k, max(self._collection.count(), 1))
        results = self._collection.query(query_texts=[query], n_results=n_results)

        hits = []
        for i, doc_id in enumerate(results["ids"][0]):
            hits.append({
                "id": doc_id,
                "filename": results["metadatas"][0][i]["filename"],
                "text": results["documents"][0][i],
                "distance": results["distances"][0][i],
            })
        return hits
