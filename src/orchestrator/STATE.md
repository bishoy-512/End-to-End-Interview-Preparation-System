# Orchestrator: flow and shared state

## Graph (`graph.py`)

```mermaid
flowchart TD
    START --> analyze
    analyze -- failed --> END
    analyze --> ask_question
    ask_question -- interview_done --> aggregate
    ask_question --> await_answer
    await_answer -- finish early --> aggregate
    await_answer --> evaluate
    evaluate --> ask_question
    aggregate --> report
    report --> learning
    learning --> END
```

`await_answer` pauses the graph (`interrupt`) until the API resumes it with the
candidate's answer, so a session survives page reloads and server restarts
(SQLite checkpointer, `ORCH_DB`).

`report` runs before `learning` on purpose: the RAG learning agent reads the
report, and its roadmap is appended to it afterwards (`include_learning_plan`).

## Shared state (`state.py`, `InterviewState`)

| Key | Written by | Meaning |
| --- | --- | --- |
| `session_id`, `cv_text`, `job_description_text` | API | inputs |
| `analysis` | analyze | full job-analysis result (candidate/job skills, gaps) |
| `plan` | analyze | interview plan: `job_title`, `total_questions`, `planned_skills[]` |
| `current_question` | ask_question | `{id, skill, difficulty, text, question_type, parent_question_id}` |
| `pending_answer` | await_answer | the candidate's answer being graded |
| `history` | evaluate | append-only list of `{question, answer, evaluation}` |
| `last_score` | evaluate | last **main-question** score, drives adaptive difficulty |
| `interview_done` | ask_question / await_answer | stop condition |
| `skill_scores` | aggregate | `skill -> {avg, count, scores, weak}` (weak = avg < 6) |
| `report` | report, learning | final report (`markdown`, strengths, weaknesses, learning plan) |
| `learning` | learning | `{text, recommended_topics}` |
| `status` | every node | created, analyzing, interviewing, reporting, learning, completed, failed |
| `errors` | every node | append-only list of `{agent, error, attempts}`; non-empty means a fallback was used |

## Agent contracts (`agents/protocols.py`)

| Call | Input | Output |
| --- | --- | --- |
| `analysis.analyze` | cv text, job text | `{interview_plan, gap_analysis, candidate_skills, job_skills, ...}` |
| `interview.next_question` | plan, history, last_score | question dict, or `None` when finished |
| `interview.follow_up_question` | question, answer, evaluation, history | follow-up question dict or `None` |
| `evaluation.evaluate` | question, answer | `{score 0..10, feedback, correct_points, missing_points, ...}` |
| `learning.recommend` | `{skill_scores, gaps, history, report, ...}` | `{text, recommended_topics}` |
| `report.generate` | `{plan, analysis, skill_scores, history}` | `{markdown, strengths, weaknesses, ...}` |

## Agents (`agents/protocols.py`, `build_agents()`)

The app always runs the five real agents: `RealAnalysis`, `LLMInterview`,
`RealEvaluation`, `RealLearning`, `RealReport`. `GET /health` lists them.
The adaptive question policy lives in `agents/interview_policy.py`.
Unit tests use the test doubles in `tests/fakes.py` (never imported by the app).
Run `python -m orchestrator.doctor` (from `src/`) to check keys, Ollama and the Chroma index.

## Failure behaviour

* Each agent call is retried (`MAX_RETRIES`); LLM failures are not retried here
  because the LLM client already retries and falls back to the next provider.
* analysis fails -> session `failed`. Interview fails -> built-in fallback question.
  Evaluation fails -> answer is skipped in scoring (not counted as 0).
  Report fails -> plain report without LLM narrative. Learning fails -> short fallback text.
* Knowledge base down while grading -> the answer is still graded but flagged
  provisional (`grounding_status = insufficient_context`).
