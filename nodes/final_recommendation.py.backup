"""Round 3: hire/no-hire recommendation with confidence and rationale."""
import json

from langchain_core.messages import HumanMessage, SystemMessage

from agent_state import AgentState
from config import get_llm

_SYSTEM = """You are the hiring panel lead. Given a candidate's score breakdown and deep-dive
notes, produce a JSON object: {"recommendation": "hire"|"no-hire"|"borderline",
"confidence": <0-100>, "rationale": "...", "improvement_suggestions": ["..."]}.
Use "borderline" plus improvement_suggestions when the score is in the 60-75 band. Return ONLY JSON."""


def final_recommendation(state: AgentState) -> dict:
    requirements = state["requirements"]
    finalists = state["shortlist"][:5]

    llm = get_llm()
    recommendation = {}
    for c in finalists:
        prompt = (
            f"Requirements: {requirements}\n\nCandidate: {c['filename']}\n"
            f"Score breakdown: score={c['score']}, matched_must_have={c['matched_must_have']}, "
            f"missing_must_have={c['missing_must_have']}\n"
            f"Deep dive notes: {c.get('deep_dive_notes', 'n/a')}"
        )
        response = llm.invoke([SystemMessage(content=_SYSTEM), HumanMessage(content=prompt)])
        recommendation[c["filename"]] = _safe_json(response.content)

    return {"recommendation": recommendation, "round": "final"}


def _safe_json(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return {"recommendation": "borderline", "confidence": 0, "rationale": raw, "improvement_suggestions": []}
