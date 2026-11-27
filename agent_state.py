"""Shared state schema threaded through every LangGraph node."""
from typing import Annotated, Optional, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    job_description: str
    requirements: dict
    candidate_pool: list[dict]
    shortlist: list[dict]
    round: str  # "initial" | "second" | "final"
    comparison_result: Optional[dict]
    pending_feedback: Optional[str]
    report: Optional[str]
    recommendation: Optional[dict]
    history_of_changes: list[str]
    next_action: Optional[str]
