"""Normalize/clean raw JD text before requirement extraction."""
from agent_state import AgentState


def parse_jd(state: AgentState) -> dict:
    return {"job_description": state["job_description"].strip()}
