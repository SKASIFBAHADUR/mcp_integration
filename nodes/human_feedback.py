"""Conditional router: classifies the user's latest message and preps state for the next node."""
import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent_state import AgentState
from config import get_llm

_ROUTER_SYSTEM = """You are the router for a recruiting agent. Classify the user's latest message
into exactly one intent: REFINE, COMPARE, EXPLAIN, INTERVIEW_QS, ADVANCE_ROUND, FINAL, END, or CLARIFY.

- REFINE: the user wants to add/change a search criterion or requirement.
- COMPARE: the user wants a side-by-side comparison of specific candidates (or "top N").
- EXPLAIN: the user asks why one candidate ranked above/below another.
- INTERVIEW_QS: the user wants interview questions for a candidate.
- ADVANCE_ROUND: the user wants to move to the next screening round.
- FINAL: the user explicitly wants the final hire/no-hire recommendation.
- END: the user wants to stop/quit/end the conversation.
- CLARIFY: the request is ambiguous or you cannot map it to any of the above.

When candidate IDs are needed, match names/references in the message against the
"Current shortlist candidate IDs" provided to you. Return ONLY valid JSON:
{"intent": "...", "candidate_ids": ["..."], "new_requirement": "...", "notes": "..."}
Omit fields that don't apply (use [] or "" as appropriate)."""


def human_feedback(state: AgentState) -> dict:
    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None,
    )
    if last_human is None:
        return {"next_action": "END"}

    shortlist_ids = [c["filename"] for c in state.get("shortlist", [])]
    context = f"Current shortlist candidate IDs: {shortlist_ids}\n\nUser message: {last_human.content}"

    llm = get_llm()
    response = llm.invoke([
        SystemMessage(content=_ROUTER_SYSTEM),
        HumanMessage(content=context),
    ])
    parsed = _safe_json(response.content)
    intent = parsed.get("intent", "CLARIFY")

    updates: dict = {"next_action": intent, "pending_feedback": last_human.content}

    if intent == "REFINE" and parsed.get("new_requirement"):
        requirements = {
            **state["requirements"],
            "must_have": [*state["requirements"].get("must_have", []), parsed["new_requirement"]],
        }
        updates["requirements"] = requirements
        updates["history_of_changes"] = [
            *state.get("history_of_changes", []),
            f"Added requirement: {parsed['new_requirement']}",
        ]
    elif intent in ("COMPARE", "EXPLAIN"):
        ids = parsed.get("candidate_ids") or shortlist_ids[:3]
        updates["comparison_result"] = {"requested_ids": ids}
    elif intent == "INTERVIEW_QS":
        ids = parsed.get("candidate_ids") or (shortlist_ids[:1] if shortlist_ids else [])
        updates["comparison_result"] = {"requested_ids": ids}
    elif intent == "CLARIFY":
        updates["messages"] = [
            AIMessage(content=(
                "Could you clarify what you'd like me to do? I can refine the search "
                "criteria, compare candidates, explain a ranking, generate interview "
                "questions, advance to the next round, or end the conversation."
            ))
        ]

    return updates


def route_from_feedback(state: AgentState) -> str:
    """Conditional-edge selector: reads state['next_action'] and resolves round-aware targets."""
    intent = state.get("next_action", "END")
    if intent in ("ADVANCE_ROUND", "FINAL"):
        return "TO_FINAL" if (intent == "FINAL" or state.get("round") == "second") else "TO_SECOND"
    return intent


def _safe_json(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return {"intent": "CLARIFY"}
