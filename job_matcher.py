"""Milestone 2: rule-based scoring/ranking of candidates against parsed JD requirements."""
import re


def _extract_years_experience(text: str) -> int:
    """Best-effort parse of the largest 'N years' figure mentioned in resume text."""
    matches = re.findall(r"(\d+)\+?\s*years?", text, flags=re.IGNORECASE)
    years = [int(m) for m in matches]
    return max(years) if years else 0


def _keyword_hits(text: str, keywords: list[str]) -> list[str]:
    text_lower = text.lower()
    return [kw for kw in keywords if kw.lower() in text_lower]



def score_candidate(resume_text: str, requirements: dict) -> dict:
    """Score a resume against job requirements using keyword and evidence checks."""
    must_have = requirements.get("must_have", [])
    nice_to_have = requirements.get("nice_to_have", [])
    min_years = requirements.get("years_experience", 0) or 0

    matched_must = _keyword_hits(resume_text, must_have)
    matched_nice = _keyword_hits(resume_text, nice_to_have)
    years = _extract_years_experience(resume_text)

    resume_lower = resume_text.lower()

    for requirement in must_have:
        req = requirement.lower()

        # Handle experience requirements separately.
        if "year" in req and "experience" in req:
            if min_years and years >= min_years:
                if requirement not in matched_must:
                    matched_must.append(requirement)

        # Recognize common bachelor's degree abbreviations.
        elif "bachelor" in req:
            degree_patterns = [
                r"\bb\.?\s*s\.?\b",
                r"\bb\.?\s*sc\.?\b",
                r"\bb\.?\s*e\.?\b",
                r"\bb\.?\s*tech\.?\b",
                r"\bbachelor'?s?\b",
            ]
            if any(re.search(pattern, resume_lower) for pattern in degree_patterns):
                if requirement not in matched_must:
                    matched_must.append(requirement)

    must_score = (len(matched_must) / len(must_have) * 60) if must_have else 60
    nice_score = (len(matched_nice) / len(nice_to_have) * 25) if nice_to_have else 25
    years_score = 15 if years >= min_years else max(0, 15 - (min_years - years) * 3)

    total = round(must_score + nice_score + years_score, 1)

    return {
        "score": min(total, 100),
        "matched_must_have": matched_must,
        "missing_must_have": [k for k in must_have if k not in matched_must],
        "matched_nice_to_have": matched_nice,
        "missing_nice_to_have": [k for k in nice_to_have if k not in matched_nice],
        "years_experience_detected": years,
    }



def rank_candidates(candidates: list[dict], requirements: dict) -> list[dict]:
    """Score and sort candidates (each dict needs 'filename' and 'text') by descending score."""
    ranked = []
    for c in candidates:
        breakdown = score_candidate(c["text"], requirements)
        ranked.append({**c, **breakdown})
    ranked.sort(key=lambda c: c["score"], reverse=True)
    return ranked
