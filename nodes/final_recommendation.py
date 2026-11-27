
"""Round 3: evidence-based candidate assessment for human review."""
import json

from langchain_core.messages import HumanMessage, SystemMessage

from agent_state import AgentState
from config import get_llm


_SYSTEM = """You are assisting a human recruiting panel.

Review the candidate's supplied screening evidence and deep-dive notes.
Return ONLY a valid JSON object with these fields:
{
  "rationale": "A concise evidence-based summary",
  "improvement_suggestions": ["suggestion 1"]
}

Do not make a hiring decision.
Do not invent qualifications or experience.
Distinguish between missing evidence and confirmed lack of a qualification.
"""


def final_recommendation(state: AgentState) -> dict:
    requirements = state["requirements"]
    finalists = state["shortlist"][:5]

    llm = get_llm()
    recommendations = {}

    for candidate in finalists:
        missing = candidate.get("missing_must_have", [])
        matched = candidate.get("matched_must_have", [])

        prompt = (
            f"Requirements: {requirements}\n\n"
            f"Candidate: {candidate['filename']}\n"
            f"Score: {candidate['score']}\n"
            f"Matched must-have evidence: {matched}\n"
            f"Missing must-have evidence: {missing}\n"
            f"Detected experience: "
            f"{candidate.get('years_experience_detected', 0)} years\n"
            f"Deep-dive notes: {candidate.get('deep_dive_notes', 'Not available')}\n\n"
            "Summarize the evidence and identify points requiring human verification."
        )

        try:
            response = llm.invoke([
                SystemMessage(content=_SYSTEM),
                HumanMessage(content=prompt),
            ])
            parsed = _safe_json(response.content)
        except Exception as exc:
            parsed = {
                "rationale": f"AI analysis unavailable: {exc}",
                "improvement_suggestions": [],
            }

        recommendations[candidate["filename"]] = {
            "assessment": (
                "missing_must_have_evidence"
                if missing
                else "all_must_have_evidence_found"
            ),
            "recommendation": "human_review_required",
            "confidence": parsed.get("confidence", None),
            "matched_must_have": matched,
            "missing_must_have": missing,
            "rationale": parsed.get(
                "rationale", "Human review required; AI analysis was unavailable."
            ),
            "improvement_suggestions": parsed.get(
                "improvement_suggestions", []
            ),
        }

    return {
        "recommendation": recommendations,
        "round": "final",
    }


def _safe_json(raw: str) -> dict:
    """Parse a JSON object, including one surrounded by Markdown or extra text."""
    if isinstance(raw, list):
        raw = "".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in raw
        )

    text = str(raw).strip()

    # Remove common Markdown code fences.
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    # Find and parse the first valid JSON object.
    decoder = json.JSONDecoder()

    for index, character in enumerate(text):
        if character == "{":
            try:
                result, _ = decoder.raw_decode(text[index:])
                if isinstance(result, dict):
                    return result
            except json.JSONDecodeError:
                continue

    return {
        "rationale": text or "No valid AI analysis was returned.",
        "improvement_suggestions": [],
    }
