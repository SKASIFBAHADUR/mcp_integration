"""Simple REPL chat interface for the recruiting agent."""
import argparse
import uuid

from langchain_core.messages import AIMessage, HumanMessage

import mcp_client
from config import RECURSION_LIMIT
from matching_agent import app

_ADVANCING_INTENTS = {"REFINE", "ADVANCE_ROUND", "FINAL"}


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


def _print_new_ai_messages(state: dict, already_seen: int) -> int:
    messages = state.get("messages", [])
    for m in messages[already_seen:]:
        if isinstance(m, AIMessage):
            print(f"\nAgent: {m.content}")
    return len(messages)


def run_cli():
    parser = argparse.ArgumentParser(description="Recruiting agent CLI")
    parser.add_argument(
        "--watch", type=float, nargs="?", const=10.0, default=None, metavar="SECONDS",
        help="Before screening, watch the resume directory (via the MCP server's "
             "watch_directory tool) for SECONDS (default 10) and report new resumes.",
    )
    args = parser.parse_args()

    if args.watch is not None:
        print(f"\nWatching resume directory for {args.watch:.0f}s for new resumes...")
        watch_result = mcp_client.watch_directory(timeout_seconds=args.watch)
        new_files = watch_result.get("new_files", [])
        if new_files:
            print(f"New resumes detected: {', '.join(new_files)}")
        else:
            print("No new resumes detected.")

    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}

    jd_path = input(
        "Path to job description file [sample_data/job_description.txt]: "
    ).strip() or "sample_data/job_description.txt"
    with open(jd_path, "r", encoding="utf-8") as f:
        jd_text = f.read()

    print("\nRunning initial screening...\n")
    state = app.invoke(_initial_state(jd_text), config=config)
    print(state.get("report") or "(no report generated)")
    seen = len(state.get("messages", []))

    while True:
        user_input = input("\nYou: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            print("Agent: Goodbye!")
            break

        app.update_state(config, {"messages": [HumanMessage(content=user_input)]})
        state = app.invoke(None, config=config)
        seen = _print_new_ai_messages(state, seen)

        if state.get("report") and state.get("next_action") in _ADVANCING_INTENTS:
            print("\n" + state["report"])

        if state.get("recommendation") and state.get("round") == "final":
            print("\nFinal recommendation:")
            for filename, rec in state["recommendation"].items():
                print(f"- {filename}: {rec}")

        if state.get("next_action") == "END":
            print("Agent: Ending the session. Goodbye!")
            break


if __name__ == "__main__":
    run_cli()
