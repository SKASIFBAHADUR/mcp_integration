"""Head-to-head comparison node — calls the compare_candidates tool and appends a message."""
from langchain_core.messages import AIMessage

from agent_state import AgentState
from agent_tools import compare_candidates as compare_candidates_tool


def compare_candidates(state: AgentState) -> dict:
    ids = state["comparison_result"]["requested_ids"]
    result = compare_candidates_tool(ids, state["shortlist"])
    return {
        "comparison_result": result,
        "messages": [AIMessage(content=result["summary"])],
    }
