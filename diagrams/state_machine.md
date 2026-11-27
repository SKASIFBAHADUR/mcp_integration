# State Machine Diagram

```mermaid
stateDiagram-v2
    [*] --> ParseJD
    ParseJD --> ExtractRequirements
    ExtractRequirements --> SearchResumes
    SearchResumes --> RankCandidates
    RankCandidates --> GenerateReport
    GenerateReport --> HumanFeedback

    HumanFeedback --> RankCandidates: refine criteria
    HumanFeedback --> CompareCandidates: compare / explain request
    HumanFeedback --> GenerateQuestions: interview questions
    HumanFeedback --> SecondRoundAnalysis: advance round (2nd)
    HumanFeedback --> FinalRecommendation: advance round (final)
    HumanFeedback --> HumanFeedback: clarify (ambiguous request)
    HumanFeedback --> [*]: end conversation

    CompareCandidates --> HumanFeedback
    GenerateQuestions --> HumanFeedback
    SecondRoundAnalysis --> GenerateReport
    FinalRecommendation --> HumanFeedback
```

The compiled graph in [matching_agent.py](../matching_agent.py) is built with
`interrupt_before=["human_feedback"]`, so each real invocation of `app.invoke(...)`
runs the workflow up to (but not including) `human_feedback`, then pauses. The CLI /
Streamlit front-ends append the next user message via `app.update_state(...)` and
resume with `app.invoke(None, config)`, which re-enters exactly at `human_feedback`
instead of re-running the whole pipeline from `START` on every turn.

To (re)generate a rendered PNG of the live compiled graph (requires network access
to the Mermaid rendering service used internally by LangGraph):

```bash
source .venv/bin/activate
python -c "from matching_agent import app; open('diagrams/state_machine.png', 'wb').write(app.get_graph().draw_mermaid_png())"
```
