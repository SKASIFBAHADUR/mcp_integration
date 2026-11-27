"""Streamlit chat UI for the recruiting agent (stretch goal)."""
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from config import RECURSION_LIMIT
from matching_agent import app

st.set_page_config(page_title="Recruiting Agent", layout="wide")
st.title("LangGraph Recruiting Agent")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.started = False

config = {"configurable": {"thread_id": st.session_state.thread_id}, "recursion_limit": RECURSION_LIMIT}

if not st.session_state.started:
    jd_text = st.text_area("Paste the job description", height=200)
    if st.button("Start screening") and jd_text.strip():
        initial_state = {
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
        with st.spinner("Running initial screening..."):
            state = app.invoke(initial_state, config=config)
        st.session_state.started = True
        st.session_state.state = state
        st.rerun()
else:
    state = st.session_state.state

    with st.expander("Latest report", expanded=True):
        st.markdown(state.get("report") or "(no report yet)")

    if state.get("recommendation"):
        with st.expander("Final recommendation"):
            st.json(state["recommendation"])

    for m in state["messages"]:
        role = "assistant" if isinstance(m, AIMessage) else "user"
        with st.chat_message(role):
            st.write(m.content)

    user_input = st.chat_input("Ask the agent to refine, compare, explain, or advance the round...")
    if user_input:
        app.update_state(config, {"messages": [HumanMessage(content=user_input)]})
        with st.spinner("Thinking..."):
            state = app.invoke(None, config=config)
        st.session_state.state = state
        st.rerun()
