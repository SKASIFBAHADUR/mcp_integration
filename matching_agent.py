"""Compiled LangGraph agent: orchestrates the recruiting workflow end-to-end.

START -> parse_jd -> extract_requirements -> search_resumes -> rank_candidates
      -> generate_report -> human_feedback (paused here between user turns)

From human_feedback, the router (nodes.human_feedback.route_from_feedback) sends
control to one of: rank_candidates (refine), compare_candidates, generate_questions,
second_round_analysis, final_recommendation, or END.
"""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agent_state import AgentState
from nodes.compare_candidates import compare_candidates
from nodes.extract_requirements import extract_requirements
from nodes.final_recommendation import final_recommendation
from nodes.generate_questions import generate_questions
from nodes.generate_report import generate_report
from nodes.human_feedback import human_feedback, route_from_feedback
from nodes.parse_jd import parse_jd
from nodes.rank_candidates import rank_candidates
from nodes.search_resumes import search_resumes
from nodes.second_round import second_round_analysis


def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("parse_jd", parse_jd)
    graph.add_node("extract_requirements", extract_requirements)
    graph.add_node("search_resumes", search_resumes)
    graph.add_node("rank_candidates", rank_candidates)
    graph.add_node("generate_report", generate_report)
    graph.add_node("human_feedback", human_feedback)
    graph.add_node("compare_candidates", compare_candidates)
    graph.add_node("generate_questions", generate_questions)
    graph.add_node("second_round_analysis", second_round_analysis)
    graph.add_node("final_recommendation", final_recommendation)

    graph.add_edge(START, "parse_jd")
    graph.add_edge("parse_jd", "extract_requirements")
    graph.add_edge("extract_requirements", "search_resumes")
    graph.add_edge("search_resumes", "rank_candidates")
    graph.add_edge("rank_candidates", "generate_report")
    graph.add_edge("generate_report", "human_feedback")

    graph.add_conditional_edges(
        "human_feedback",
        route_from_feedback,
        {
            "REFINE": "rank_candidates",
            "COMPARE": "compare_candidates",
            "EXPLAIN": "compare_candidates",
            "INTERVIEW_QS": "generate_questions",
            "TO_SECOND": "second_round_analysis",
            "TO_FINAL": "final_recommendation",
            "CLARIFY": "human_feedback",
            "END": END,
        },
    )
    graph.add_edge("compare_candidates", "human_feedback")
    graph.add_edge("generate_questions", "human_feedback")
    graph.add_edge("second_round_analysis", "generate_report")
    graph.add_edge("final_recommendation", "generate_report")

    return graph


def compile_app(checkpointer=None):
    """Compile the graph, pausing before human_feedback so each user turn is a fresh invoke."""
    graph = build_graph()
    return graph.compile(
        checkpointer=checkpointer or MemorySaver(),
        interrupt_before=["human_feedback"],
    )


app = compile_app()
