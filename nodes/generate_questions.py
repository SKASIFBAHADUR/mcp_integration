"""Interview question generation node — calls the generate_interview_questions tool."""
from langchain_core.messages import AIMessage

from agent_state import AgentState
from agent_tools import generate_interview_questions as generate_questions_tool


def generate_questions(state: AgentState) -> dict:
    candidate_id = state["comparison_result"]["requested_ids"][0]
    questions = generate_questions_tool(candidate_id, state["shortlist"], state["requirements"])
    formatted = "\n".join(f"- {q}" for q in questions)
    return {
        "messages": [AIMessage(content=f"Interview questions for {candidate_id}:\n{formatted}")],
    }
