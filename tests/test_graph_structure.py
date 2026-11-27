"""Structural tests for the compiled graph (no live LLM calls)."""
from matching_agent import build_graph


def test_all_nodes_present():
    compiled = build_graph().compile()
    node_names = set(compiled.get_graph().nodes.keys())
    expected = {
        "parse_jd",
        "extract_requirements",
        "search_resumes",
        "rank_candidates",
        "generate_report",
        "human_feedback",
        "compare_candidates",
        "generate_questions",
        "second_round_analysis",
        "final_recommendation",
    }
    assert expected.issubset(node_names)


def test_start_flows_into_the_happy_path():
    compiled = build_graph().compile()
    sources = {e.source for e in compiled.get_graph().edges}
    targets = {e.target for e in compiled.get_graph().edges}
    assert "__start__" in sources
    assert "parse_jd" in targets
    assert "human_feedback" in targets


def test_human_feedback_has_conditional_routes_to_every_action_node():
    compiled = build_graph().compile()
    edges = [e for e in compiled.get_graph().edges if e.source == "human_feedback"]
    reachable = {e.target for e in edges}
    expected_targets = {
        "rank_candidates",
        "compare_candidates",
        "generate_questions",
        "second_round_analysis",
        "final_recommendation",
        "human_feedback",
        "__end__",
    }
    assert expected_targets.issubset(reachable)


def test_app_compiles_with_interrupt_before_human_feedback():
    from matching_agent import app

    assert "human_feedback" in app.get_graph().nodes
