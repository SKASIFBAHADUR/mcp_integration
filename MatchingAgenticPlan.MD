# LangGraph Recruiting Agent — Implementation Plan

## 1. Overview

This project builds `matching_agent.py`: a conversational, tool-using agent built on **LangGraph** that orchestrates the resume search/ranking system from Milestone 2 into a stateful workflow. The agent parses a job description, extracts requirements, searches/ranks resumes via RAG, produces explainable reports, and supports iterative back-and-forth refinement with a human user — including a multi-round screening funnel (100 → 10 → deep dive → recommendation).

**Builds on**: Milestone 1 (file system tools), Milestone 2 (`resume_rag.py` RAG search, `job_matcher.py` scoring/ranking).

---

## 2. Agent State Design

Define a typed `AgentState` (e.g., `TypedDict` or Pydantic model) threaded through every graph node:

```python
class AgentState(TypedDict):
    messages: List[BaseMessage]              # full conversation history (LangChain message objects)
    job_description: str                     # raw JD text
    requirements: dict                       # {"must_have": [...], "nice_to_have": [...], "years_experience": int, ...}
    candidate_pool: List[dict]               # all retrieved candidates w/ metadata + raw scores
    shortlist: List[dict]                    # current ranked shortlist w/ scores + reasoning
    round: str                               # "initial" | "second" | "final"
    comparison_result: Optional[dict]        # last head-to-head comparison, if requested
    pending_feedback: Optional[str]          # user's refinement request awaiting processing
    report: Optional[str]                    # last generated report/markdown
    recommendation: Optional[dict]           # final hire/no-hire output per candidate
```

**Persistence notes:**
- Use LangGraph's checkpointer (`MemorySaver` for dev, `SqliteSaver`/`PostgresSaver` for persistence across sessions) so state survives across turns of a multi-turn CLI/Streamlit session.
- `messages` accumulates via LangGraph's `add_messages` reducer so conversation history is preserved across graph re-entries (important for the Human Feedback Loop).
- `shortlist` and `requirements` are mutated in place as refinement happens — always keep a `history_of_changes` log (list of diffs) so the agent can explain *why* rankings changed.

---

## 3. Graph Structure (Workflow)

```
START
  │
  ▼
[parse_jd]
  │
  ▼
[extract_requirements]   ──uses tool: extract_requirements(jd)
  │
  ▼
[search_resumes]         ──uses tool: RAG search (Milestone 2), file system tools (Milestone 1)
  │
  ▼
[rank_candidates]        ──uses job_matcher scoring logic
  │
  ▼
[generate_report]        ──produces markdown/JSON explainability report
  │
  ▼
[human_feedback] ◄────────────────────────────┐
  │                                            │
  ├── refine requirements / rerank ────────────┘  (loop back to rank_candidates or extract_requirements)
  ├── compare candidates ──► [compare_candidates] ──► back to human_feedback
  ├── generate interview questions ──► [generate_questions] ──► back to human_feedback
  ├── advance to second-round screening ──► [second_round_analysis] ──► [generate_report] ──► human_feedback
  ├── advance to final recommendation ──► [final_recommendation] ──► human_feedback
  └── end conversation ──► END
```

### Node responsibilities

| Node | Responsibility |
|---|---|
| `parse_jd` | Normalize/clean raw JD text, store in state |
| `extract_requirements` | Call `extract_requirements(jd)` tool → populate `requirements` (must-have vs nice-to-have, years, skills) |
| `search_resumes` | Call Milestone 2 RAG search + FS tools → populate `candidate_pool` (top 10 of up to 100) |
| `rank_candidates` | Score/rank pool using hybrid scoring from Milestone 2 → populate `shortlist` |
| `generate_report` | Build explainability report (strengths/gaps per candidate) → populate `report` |
| `human_feedback` | **Conditional/router node** — parses the user's next natural-language message, classifies intent (refine / compare / interview-qs / advance round / done), and routes accordingly |
| `compare_candidates` | Call `compare_candidates(ids)` tool → head-to-head comparison → back to `human_feedback` |
| `generate_questions` | Call `generate_interview_questions(id)` tool → back to `human_feedback` |
| `second_round_analysis` | Deep dive on current top-10 shortlist (more thorough per-candidate analysis) |
| `final_recommendation` | Produce hire/no-hire + confidence + improvement suggestions for borderline candidates |

**Routing logic**: `human_feedback` is implemented as a conditional edge using an intent-classification step (small LLM call or rule-based on keywords) that returns one of: `REFINE`, `COMPARE`, `INTERVIEW_QS`, `ADVANCE_ROUND`, `FINAL`, `END`. LangGraph's `add_conditional_edges` maps these to the appropriate next node.

---

## 4. Tools

### Reused from prior milestones
- **File system tools** (Milestone 1): list/read resume files, load raw text.
- **RAG search tool** (Milestone 2): semantic + hybrid search over the ChromaDB resume index (`resume_rag.py`, `job_matcher.py` internals wrapped as a LangChain/LangGraph `@tool`).

### New tools for this milestone

**`extract_requirements(jd: str) -> dict`**
- Uses an LLM call (structured output / function-calling) or hybrid regex+LLM to split the JD into:
  - `must_have`: hard requirements (e.g., "5+ years Python", "Bachelor's degree")
  - `nice_to_have`: preferred but optional skills
  - `years_experience`: minimum numeric threshold
  - `role_level`: junior/mid/senior inferred from JD language

**`compare_candidates(candidate_ids: list) -> dict`**
- Pulls each candidate's chunk excerpts + metadata + score breakdown.
- Produces a structured side-by-side comparison: matched skills overlap/diff, years of experience, education, score breakdown per section, and a natural-language summary of who's stronger where and why.

**`generate_interview_questions(candidate_id: str) -> list[str]`**
- Given a candidate's resume content + the JD requirements, generates targeted screening questions:
  - Technical questions probing claimed skills.
  - Gap-probing questions for missing/unclear requirements.
  - Behavioral questions based on experience described.

All tools are registered with the LangGraph agent via `@tool` decorators (LangChain tool interface) and bound to the LLM node(s) that need them, or invoked directly by name inside dedicated graph nodes (recommended for the main workflow nodes, since the flow is mostly deterministic — reserve LLM tool-calling for the flexible `human_feedback` router and any open-ended Q&A).

---

## 5. Part B: Interactive Features

### 5.1 Conversational interface
- Natural language queries handled in `human_feedback` node via intent classification + slot extraction:
  - *"Find me candidates with React and 3+ years experience"* → `REFINE` intent → updates `requirements` → loops to `rank_candidates`.
  - *"Compare the top 3 matches side by side"* → `COMPARE` intent → extracts candidate IDs from current shortlist top-3 → routes to `compare_candidates`.
  - *"Why did John rank higher than Jane?"* → `EXPLAIN` intent → pulls both candidates' score breakdowns from `shortlist` reasoning field, generates a direct comparative explanation (can reuse `compare_candidates` under the hood).

### 5.2 Iterative refinement
- Each refinement request:
  1. Diffs the new criteria against current `requirements`.
  2. Updates `requirements` in place.
  3. Re-invokes `rank_candidates` on the existing `candidate_pool` (avoid re-running full retrieval unless the change implies new search terms, e.g. a brand-new skill not covered by original JD embedding — in that case, re-run `search_resumes` too).
  4. `generate_report` step (or a lighter "diff explanation" step) explains what changed: which candidates moved up/down and why, referencing the specific criteria that changed.

---

## 6. Part C: Advanced Capabilities

### 6.1 Multi-round screening
- **Round 1 (initial)**: `search_resumes` + `rank_candidates` over full pool (up to 100) → top 10 shortlist. Fast, embedding/keyword-score based.
- **Round 2 (second)**: `second_round_analysis` node — deeper analysis of just the top 10: full resume re-read (not just top chunks), more thorough skill/requirement matching, more detailed reasoning per candidate.
- **Round 3 (final)**: `final_recommendation` node — for each of the (typically narrowed further, e.g. top 3–5) candidates, produce a hire/no-hire verdict with confidence and rationale.
- `state["round"]` tracks current stage; `human_feedback` router only allows `ADVANCE_ROUND` transitions in sequence (initial → second → final), with re-ranking/refinement allowed within a round.

### 6.2 Explainability
- `generate_report` produces, per candidate: matched must-haves, matched nice-to-haves, gaps against requirements, relevant resume excerpts, and a narrative summary.
- For borderline candidates (score within a configurable band, e.g. 60–75), generate specific **improvement suggestions** (e.g., "Would be a stronger match with demonstrated cloud infrastructure experience") — surfaced in both the round-2 deep dive and the final recommendation.

---

## 7. State Machine Diagram

A visual diagram (Mermaid) will be included in the README and as a rendered artifact:

```mermaid
stateDiagram-v2
    [*] --> ParseJD
    ParseJD --> ExtractRequirements
    ExtractRequirements --> SearchResumes
    SearchResumes --> RankCandidates
    RankCandidates --> GenerateReport
    GenerateReport --> HumanFeedback

    HumanFeedback --> RankCandidates: refine criteria
    HumanFeedback --> CompareCandidates: compare request
    HumanFeedback --> GenerateQuestions: interview questions
    HumanFeedback --> SecondRoundAnalysis: advance round (2nd)
    HumanFeedback --> FinalRecommendation: advance round (final)
    HumanFeedback --> [*]: end conversation

    CompareCandidates --> HumanFeedback
    GenerateQuestions --> HumanFeedback
    SecondRoundAnalysis --> GenerateReport
    FinalRecommendation --> HumanFeedback
```

*(This will also be rendered as an actual graph image via LangGraph's built-in `get_graph().draw_mermaid_png()` for the submission, in addition to the hand-authored diagram above.)*

---

## 8. Chat Interface

- **CLI** (baseline, always works): simple REPL loop — `while True: user_input = input("You: ")`, invoke graph with updated state, print agent's latest message + any report/comparison output.
- **Streamlit** (stretch goal for better demo): chat-style UI using `st.chat_message` / `st.session_state` to hold `AgentState` across reruns, with expandable panels for full reports and comparison tables.
- Both interfaces call the same compiled LangGraph app (`app.invoke(state, config)` / `app.stream(...)`) — no business logic duplicated between CLI and Streamlit.

---

## 9. Project Structure

```
project/
├── matching_agent.py          # LangGraph graph definition, nodes, compiled app
├── agent_state.py             # AgentState schema
├── agent_tools.py             # extract_requirements, compare_candidates, generate_interview_questions
├── nodes/
│   ├── parse_jd.py
│   ├── extract_requirements.py
│   ├── search_resumes.py
│   ├── rank_candidates.py
│   ├── generate_report.py
│   ├── human_feedback.py      # intent router
│   ├── compare_candidates.py
│   ├── generate_questions.py
│   ├── second_round.py
│   └── final_recommendation.py
├── cli.py                     # CLI chat loop
├── streamlit_app.py           # Streamlit chat UI (stretch)
├── resume_rag.py              # (from Milestone 2, imported as tool)
├── job_matcher.py             # (from Milestone 2, imported as tool)
├── diagrams/
│   └── state_machine.md       # Mermaid diagram + exported PNG
├── tests/
│   ├── test_graph_structure.py
│   └── test_conversations.py  # 5+ scripted conversation flow tests
├── requirements.txt
└── README.md
```

---

## 10. Test Scenarios (5+ conversation flows for submission)

1. **Happy path end-to-end**: JD in → requirements extracted → top 10 shown → user advances through all 3 rounds → final hire/no-hire report.
2. **Natural language search refinement**: "Find me candidates with React and 3+ years experience" → verify requirements update and shortlist re-ranks correctly, with an explanation of what changed.
3. **Comparison request**: "Compare the top 3 matches side by side" → verify `compare_candidates` output structure and narrative summary.
4. **Explain a ranking**: "Why did John rank higher than Jane?" → verify agent references specific score components/sections, not a generic answer.
5. **Mid-conversation criteria change causing re-ranking**: user adds a new must-have skill not in the original JD → verify the agent re-searches (not just re-ranks the existing pool) if needed, and explains the ranking shift.
6. **Interview question generation**: "Generate interview questions for candidate X" → verify relevance to both candidate's resume and JD gaps.
7. **Borderline candidate handling**: verify a candidate near the cutoff score receives improvement suggestions in the final round rather than a flat rejection with no rationale.

Each scenario captured as: user turns (list of messages) → expected state transitions → expected key content in agent responses → automated assertions where feasible (e.g., checking `state["round"]`, checking shortlist reordering), with manual/LLM-judged assertions for qualitative report quality.

---

## 11. Milestones & Timeline (suggested)

| Day | Task |
|---|---|
| 1 | Define `AgentState` schema; scaffold graph with all nodes as stubs; wire START→END happy path |
| 2 | Implement `parse_jd`, `extract_requirements` (tool + node), `search_resumes` (wrap Milestone 2 RAG) |
| 3 | Implement `rank_candidates`, `generate_report`; get full initial round working end-to-end |
| 4 | Implement `human_feedback` router with intent classification; implement `compare_candidates`, `generate_interview_questions` tools/nodes |
| 5 | Implement iterative refinement loop (diff requirements, re-rank, explain changes) |
| 6 | Implement `second_round_analysis` and `final_recommendation` (multi-round screening + explainability/improvement suggestions) |
| 7 | Build CLI chat loop; generate Mermaid + rendered state diagram |
| 8 | (Stretch) Build Streamlit UI; write the 5+ test conversation scenarios |
| 9 | Testing, bug fixing, README, polish for submission |

---

## 12. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Intent classification in `human_feedback` misroutes ambiguous queries | Use structured output (function-calling with fixed enum of intents) rather than free-text parsing; add a fallback "clarify" branch that asks the user to disambiguate |
| Re-ranking on refinement silently drops good candidates outside original top-10 pool | Track whether refinement is a "filter within shortlist" vs. "new search criterion" — trigger `search_resumes` again when a genuinely new skill/requirement is introduced |
| State growing unbounded across long conversations (messages, reports) | Cap `messages` history sent to LLM context via windowing/summarization; keep full log server-side for the report, but only pass a summarized window into prompts |
| Explainability reports feel generic/templated | Ground every explanation in specific score components and resume excerpts pulled from `shortlist` reasoning fields, not free LLM generation without grounding |
| Graph cycles (human_feedback loop) causing infinite loops or runaway costs | Set LangGraph recursion limit; add explicit `END` intent handling; log/guard against repeated identical states |
| Comparing candidates outside current shortlist (invalid IDs) | Validate `candidate_ids` against current `candidate_pool`/`shortlist` before calling `compare_candidates`; return a graceful error message routed back to `human_feedback` |

---

## 13. Deliverables Checklist (per submission guidelines)

- [ ] `matching_agent.py` — compiled LangGraph agent implementing the full workflow
- [ ] State machine diagram — Mermaid source + rendered image (`diagrams/state_machine.md` / `.png`)
- [ ] Chat interface — working CLI (`cli.py`), Streamlit optional (`streamlit_app.py`)
- [ ] 5+ documented test conversation flows (`tests/test_conversations.py`) with expected outcomes
- [ ] Tools: `extract_requirements`, `compare_candidates`, `generate_interview_questions` implemented and tool-registered
- [ ] Multi-round screening (100→10→deep dive→recommendation) demonstrated in a sample run
- [ ] Explainability reports with strengths/gaps/improvement suggestions for borderline candidates
- [ ] README with setup, run instructions, and architecture summary