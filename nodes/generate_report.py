"""Build an explainability report (markdown) summarizing the current shortlist."""
from agent_state import AgentState


def generate_report(state: AgentState) -> dict:
    shortlist = state["shortlist"]
    requirements = state["requirements"]

    lines = [f"# Match Report — Round: {state.get('round', 'initial')}", ""]
    lines.append(f"**Must-have:** {', '.join(requirements.get('must_have', [])) or 'n/a'}")
    lines.append(f"**Nice-to-have:** {', '.join(requirements.get('nice_to_have', [])) or 'n/a'}")
    lines.append("")

    for i, c in enumerate(shortlist, start=1):
        lines.append(f"## {i}. {c['filename']} — score {c['score']}")
        lines.append(f"- Matched must-have: {', '.join(c['matched_must_have']) or 'none'}")
        lines.append(f"- Missing must-have: {', '.join(c['missing_must_have']) or 'none'}")
        lines.append(f"- Matched nice-to-have: {', '.join(c['matched_nice_to_have']) or 'none'}")
        lines.append(f"- Years of experience detected: {c['years_experience_detected']}")
        if c.get("deep_dive_notes"):
            lines.append(f"- Deep dive: {c['deep_dive_notes']}")
        if 60 <= c["score"] <= 75:
            gap = c["missing_must_have"][0] if c["missing_must_have"] else "additional relevant experience"
            lines.append(f"- **Improvement suggestion:** would be a stronger match with {gap}")
        lines.append("")

    return {"report": "\n".join(lines)}
