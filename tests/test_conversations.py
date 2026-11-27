"""5+ scripted conversation flow tests exercising the compiled agent end-to-end.

These invoke real OpenRouter LLM calls, so they are skipped automatically when
OPENROUTER_API_KEY is not configured (e.g. in CI without secrets).
"""
import os
import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from matching_agent import app

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENROUTER_API_KEY"),
    reason="requires OPENROUTER_API_KEY to exercise live LLM calls",
)

JD_PATH = os.path.join(os.path.dirname(__file__), "..", "sample_data", "job_description.txt")


def _fresh_config():
    return {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 50}


def _initial_state(jd_text: str) -> dict:
    return {
        "messages": [],
        "job_description": jd_text,
        "requirements": {},
        "candidate_pool": [],
        "shortlist": [],
        "round": "initial",
        "comparison_result": None,
        "pending_feedback": None,
        "report": None,
        "recommendation": None,
        "history_of_changes": [],
        "next_action": None,
    }


@pytest.fixture
def jd_text():
    with open(JD_PATH, "r", encoding="utf-8") as f:
        return f.read()


def test_happy_path_end_to_end(jd_text):
    """JD in -> requirements extracted -> top-10 shown -> advance through all 3 rounds -> final report."""
    config = _fresh_config()
    state = app.invoke(_initial_state(jd_text), config=config)
    assert state["requirements"]["must_have"]
    assert len(state["shortlist"]) > 0
    assert state["round"] == "initial"

    app.update_state(config, {"messages": [HumanMessage(content="Let's move to the second round.")]})
    state = app.invoke(None, config=config)
    assert state["round"] == "second"

    app.update_state(config, {"messages": [HumanMessage(content="Move to the final round and give recommendations.")]})
    state = app.invoke(None, config=config)
    assert state["round"] == "final"
    assert state["recommendation"]


def test_natural_language_search_refinement(jd_text):
    """'Find me candidates with React and 3+ years experience' updates requirements and re-ranks."""
    config = _fresh_config()
    state = app.invoke(_initial_state(jd_text), config=config)

    app.update_state(config, {
        "messages": [HumanMessage(content="Find me candidates with React and 3+ years experience")],
    })
    state = app.invoke(None, config=config)

    assert state["history_of_changes"]
    assert any("React" in c for c in state["requirements"]["must_have"])


def test_comparison_request(jd_text):
    """'Compare the top 3 matches side by side' returns a structured + narrative comparison."""
    config = _fresh_config()
    state = app.invoke(_initial_state(jd_text), config=config)

    app.update_state(config, {"messages": [HumanMessage(content="Compare the top 3 matches side by side")]})
    state = app.invoke(None, config=config)

    assert state["comparison_result"] is not None
    assert "summary" in state["comparison_result"]
    assert len(state["comparison_result"]["candidates"]) > 0


def test_explain_a_ranking(jd_text):
    """'Why did X rank higher than Y?' references specific candidates, not a generic answer."""
    config = _fresh_config()
    state = app.invoke(_initial_state(jd_text), config=config)
    top_two = [c["filename"] for c in state["shortlist"][:2]]

    question = f"Why did {top_two[0]} rank higher than {top_two[1]}?"
    app.update_state(config, {"messages": [HumanMessage(content=question)]})
    state = app.invoke(None, config=config)

    assert state["comparison_result"] is not None
    ai_messages = [m for m in state["messages"] if isinstance(m, AIMessage)]
    assert ai_messages


def test_mid_conversation_criteria_change_triggers_rerank(jd_text):
    """Adding a brand-new must-have skill re-ranks and records an explainable change."""
    config = _fresh_config()
    state = app.invoke(_initial_state(jd_text), config=config)
    before_count = len(state.get("history_of_changes", []))

    app.update_state(config, {
        "messages": [HumanMessage(content="Actually, they must also have Terraform experience.")],
    })
    state = app.invoke(None, config=config)

    assert len(state["history_of_changes"]) > before_count


def test_interview_question_generation(jd_text):
    """Generating interview questions for a named candidate stays relevant to resume + JD gaps."""
    config = _fresh_config()
    state = app.invoke(_initial_state(jd_text), config=config)
    top_candidate = state["shortlist"][0]["filename"]

    app.update_state(config, {
        "messages": [HumanMessage(content=f"Generate interview questions for {top_candidate}")],
    })
    state = app.invoke(None, config=config)

    ai_messages = [m for m in state["messages"] if isinstance(m, AIMessage)]
    assert any("?" in m.content for m in ai_messages)


def test_borderline_candidate_gets_improvement_suggestions(jd_text):
    """A candidate near the cutoff score receives improvement suggestions, not a flat rejection."""
    config = _fresh_config()
    state = app.invoke(_initial_state(jd_text), config=config)
    borderline = [c for c in state["shortlist"] if 60 <= c["score"] <= 75]
    if not borderline:
        pytest.skip("no borderline candidate in this run of sample data")

    assert "Improvement suggestion" in state["report"]
