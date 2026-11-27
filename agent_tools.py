"""New tools for the matching agent: requirement extraction, comparison, interview questions."""
import json

from langchain_core.messages import HumanMessage, SystemMessage

from config import get_llm

_EXTRACT_SYSTEM = """You are a technical recruiter. Extract structured hiring requirements from a
job description. Keep each requirement a short, concrete skill/qualification phrase (2-4 words,
e.g. "Python", "AWS", "5+ years experience") so they can be matched as keywords against resumes -
do not return full sentences. Return ONLY valid JSON with keys:
{"must_have": [...], "nice_to_have": [...], "years_experience": <int>, "role_level": "junior|mid|senior"}"""


def extract_requirements(jd: str) -> dict:
    """Parse a job description into must-have vs nice-to-have requirements."""
    llm = get_llm()
    response = llm.invoke([
        SystemMessage(content=_EXTRACT_SYSTEM),
        HumanMessage(content=jd),
    ])
    return _safe_json(response.content, default={
        "must_have": [], "nice_to_have": [], "years_experience": 0, "role_level": "unspecified",
    })


_COMPARE_SYSTEM = """You are a technical recruiter comparing candidates head-to-head.
Given structured score breakdowns for each candidate, write a short natural-language summary
(3-5 sentences) of who is stronger where and why. Be specific and reference concrete skills,
score gaps, and years of experience - do not write a generic answer."""


def compare_candidates(candidate_ids: list[str], shortlist: list[dict]) -> dict:
    """Produce a structured + narrative side-by-side comparison of the given candidates."""
    by_id = {c["filename"]: c for c in shortlist}
    missing = [cid for cid in candidate_ids if cid not in by_id]
    if missing:
        raise ValueError(f"Unknown candidate id(s): {missing}")

    selected = [by_id[cid] for cid in candidate_ids]
    llm = get_llm()
    prompt = json.dumps(selected, indent=2)
    response = llm.invoke([
        SystemMessage(content=_COMPARE_SYSTEM),
        HumanMessage(content=prompt),
    ])
    return {
        "candidates": selected,
        "summary": response.content,
    }


_QUESTIONS_SYSTEM = """You are a technical interviewer. Given a candidate's resume excerpt and the
job's requirements (must-have/nice-to-have/gaps), generate 6-8 targeted screening questions: a mix
of technical (probing claimed skills), gap-probing (missing/unclear requirements), and behavioral
(based on described experience). Return ONLY a JSON list of question strings."""


def generate_interview_questions(candidate_id: str, shortlist: list[dict], requirements: dict) -> list[str]:
    """Generate targeted interview questions for one candidate."""
    by_id = {c["filename"]: c for c in shortlist}
    candidate = by_id.get(candidate_id)
    if candidate is None:
        raise ValueError(f"Unknown candidate id: {candidate_id}")

    llm = get_llm()
    prompt = json.dumps({"candidate": candidate, "requirements": requirements}, indent=2)
    response = llm.invoke([
        SystemMessage(content=_QUESTIONS_SYSTEM),
        HumanMessage(content=prompt),
    ])
    return _safe_json(response.content, default=[])


def _safe_json(raw: str, default):
    """Best-effort JSON parse of an LLM response, stripping markdown code fences."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return default
