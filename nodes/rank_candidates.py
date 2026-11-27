"""Score and rank the candidate pool into the current shortlist."""
from agent_state import AgentState
from job_matcher import rank_candidates as rank_candidates_impl


def rank_candidates(state: AgentState) -> dict:
    ranked = rank_candidates_impl(state["candidate_pool"], state["requirements"])
    return {"shortlist": ranked}
