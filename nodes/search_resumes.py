"""Populate state['candidate_pool'] via RAG search over the resume corpus."""
from agent_state import AgentState
from resume_rag import ResumeRAG

_rag = ResumeRAG()


def search_resumes(state: AgentState) -> dict:
    requirements = state["requirements"]
    query_terms = requirements.get("must_have", []) + requirements.get("nice_to_have", [])
    query = ", ".join(query_terms) or state["job_description"][:200]

    _rag.index_resumes()
    hits = _rag.search(query, top_k=10)
    candidate_pool = [{"filename": h["filename"], "text": h["text"]} for h in hits]
    return {"candidate_pool": candidate_pool}
