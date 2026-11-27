"""Round 2: deeper per-candidate analysis of the current top-10 shortlist."""
from langchain_core.messages import HumanMessage, SystemMessage

from agent_state import AgentState
from config import get_llm

_SYSTEM = """You are a senior technical recruiter doing a deep-dive review of one candidate
against the job requirements. Write 2-3 sentences of detailed reasoning covering strengths,
gaps, and overall fit. Be concrete and reference specific skills."""


def second_round_analysis(state: AgentState) -> dict:
    requirements = state["requirements"]
    top10 = state["shortlist"][:10]

    llm = get_llm()
    deep_dived = []
    for c in top10:
        prompt = f"Requirements: {requirements}\n\nCandidate resume excerpt:\n{c['text'][:2000]}"
        response = llm.invoke([SystemMessage(content=_SYSTEM), HumanMessage(content=prompt)])
        deep_dived.append({**c, "deep_dive_notes": response.content})

    return {"shortlist": deep_dived, "round": "second"}
