"""Populate state['requirements'] via the extract_requirements tool."""
from agent_state import AgentState
from agent_tools import extract_requirements as extract_requirements_tool


def extract_requirements(state: AgentState) -> dict:
    requirements = extract_requirements_tool(state["job_description"])
    return {"requirements": requirements}
