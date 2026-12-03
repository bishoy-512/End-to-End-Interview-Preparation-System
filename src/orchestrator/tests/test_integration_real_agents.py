"""End-to-end wiring test: every REAL agent class, only the network is faked.

Faked boundaries (nothing else is faked):
  * the LLM (Groq/OpenAI)        -> deterministic structured output per schema
  * the RAG retriever (Chroma +  -> a fixed knowledge-base snippet
    Ollama + CrossEncoder)
  * the RAG learning agent       -> records the report it receives

What this proves: state keys, payload shapes, follow-ups, adaptive difficulty,
scoring, aggregation, report and learning plan are all compatible across the
five agents, via the same FastAPI endpoint the web page uses.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import llm
from orchestrator import api, nodes
from orchestrator.agents import AgentSet, real
from orchestrator.agents.llm_interview import LLMInterview
from orchestrator.agents.report import RealReport
from orchestrator.graph import build_graph

nodes.RETRY_DELAY_S = 0

KB_SNIPPET = (
    "Overfitting happens when a model memorises noise in the training data "
    "and generalises poorly. Regularisation and cross-validation reduce it."
)


class FakeLLM:
    """Returns schema-valid output for every schema the system asks for."""

    def __init__(self):
        self.calls: list[str] = []
        self.counter = 0

    def structured(self, schema):
        name = schema.__name__
        self.calls.append(name)
        self.counter += 1
        if name == "GeneratedQuestion":
            return schema(text=f"Unique generated question number {self.counter}?")
        if name == "Judgment":
            return schema.model_validate(
                {
                    "dimension_scores": {
                        "technical_accuracy": 8, "completeness": 5,
                        "relevance": 9, "communication": 8, "problem_solving": None,
                    },
                    "feedback": "Mostly correct.",
                    "correct_points": ["generalisation"],
                    "missing_points": ["regularisation"],
                    "incorrect_points": [],
                    "suggested_answer": "Overfitting is memorising noise.",
                    "grounding_status": "grounded",
                    "evidence_quotes": ["memorises noise in the training data"],
                }
            )
        if name == "ReportNarrative":
            return schema(
                summary="Solid fundamentals with some gaps.",
                strength_details=["Clear explanations."],
                improvement_details=["Review regularisation."],
            )
        raise AssertionError(f"unexpected schema {name}")


@pytest.fixture()
def fake_llm():
    return FakeLLM()


@pytest.fixture()
def client(monkeypatch, fake_llm):
    # --- Analysis: real job_analysis pipeline, fake LLM at its boundary ----
    real._add_to_path(real.JOB_ANALYSIS_DIR)
    from extraction import cv_parser, jd_parser
    from schemas.candidate import CandidateProfile, CandidateSkill
    from schemas.job import JobDescription, JobSkill

    profile = CandidateProfile(
        name="Test Candidate",
        skills=[CandidateSkill(name="Python", category="programming_language",
                               evidence=["Built ML apps in Python", "Used Python daily"])],
    )
    jd = JobDescription(
        job_title="ML Engineer",
        required_skills=[JobSkill(name="Python"), JobSkill(name="Machine Learning")],
        preferred_skills=[JobSkill(name="Docker")],
    )

    def fake_parse(system_prompt, user_prompt, response_schema):
        return profile if response_schema is CandidateProfile else jd

    monkeypatch.setattr(cv_parser, "generate_structured_output", fake_parse)
    monkeypatch.setattr(jd_parser, "generate_structured_output", fake_parse)

    # --- Interview / Evaluation / Report: real classes, fake LLM -----------
    def gen(system_prompt, user_prompt, schema):
        return fake_llm.structured(schema)

    retrieve = lambda query: KB_SNIPPET  # noqa: E731
    monkeypatch.setattr(llm, "generate",
                        lambda prompt, schema, **kw: fake_llm.structured(schema))

    # --- Learning: real adapter, fake RAG agent that records its input -----
    seen = SimpleNamespace(report_text=None, query=None, field=None)

    def run_rag_agent(agent, report, candidate_query, target_field, thread_id):
        seen.report_text, seen.query, seen.field = report, candidate_query, target_field
        return "Roadmap: 1) Regularisation 2) Cross-validation"

    monkeypatch.setattr(real, "_get_rag_agent",
                        lambda: (SimpleNamespace(run_rag_agent=run_rag_agent), object()))

    agents = AgentSet(
        analysis=real.RealAnalysis(),
        interview=LLMInterview(generate=gen, retrieve_context=retrieve),
        evaluation=real.RealEvaluation(generate=gen, retrieve_context=retrieve),
        learning=real.RealLearning(),
        report=RealReport(),
    )
    monkeypatch.setattr(api, "_graph", build_graph(agents))
    test_client = TestClient(api.app)
    test_client.seen = seen
    return test_client


def _run_interview(client, answer="A reasonably detailed answer about the topic."):
    data = client.post(
        "/interview", data={"job_description": "ML Engineer JD", "cv_text": "My CV"}
    ).json()
    sid, steps = data["session_id"], 0
    while not data["done"]:
        assert data["question"], data
        data = client.post(
            "/interview",
            data={"session_id": sid, "question_id": data["question"]["id"], "answer": answer},
        ).json()
        steps += 1
        assert steps < 60, "interview never finished"
    return data, steps


def test_full_pipeline_with_all_real_agents(client, fake_llm):
    data, _ = _run_interview(client)

    assert data["status"] == "completed"
    assert data["errors"] == [], data["errors"]  # nothing fell back to a fallback

    result = data["result"]
    md = result["report"]["markdown"]
    assert "Interview Report" in md and "## Skill scores" in md
    assert "## Learning plan" in md and "Regularisation" in md
    assert result["report"]["summary"] == "Solid fundamentals with some gaps."

    scores = result["skill_scores"]
    assert scores and all(v["count"] >= 1 for v in scores.values())
    # every planned skill that got a question is scored on the 0..10 scale
    assert all(0 <= v["avg"] <= 10 for v in scores.values())


def test_learning_agent_receives_final_report_and_weak_topics(client):
    _run_interview(client)
    seen = client.seen
    assert "Final interview report" in seen.report_text
    assert "Skill scores (0-10)" in seen.report_text
    assert seen.field == "ML Engineer"


def test_follow_ups_use_real_evaluation_and_are_grounded(client, fake_llm):
    data, _ = _run_interview(client)
    session = client.get(f"/sessions/{data['session_id']}").json()["state"]
    history = session["history"]

    kinds = [h["question"]["question_type"] for h in history]
    assert "follow_up" in kinds  # fake judge always lists a missing point
    assert all(h["evaluation"]["grounding_status"] == "grounded" for h in history)
    assert not any(h["evaluation"]["evaluation_failed"] for h in history)
    # follow-ups never count toward the plan's main-question budget
    mains = [h for h in history if h["question"]["question_type"] == "main"]
    assert len(mains) == session["plan"]["total_questions"]
    # no duplicated question text anywhere in the interview
    texts = [h["question"]["text"] for h in history]
    assert len(texts) == len(set(texts))


def test_early_finish_produces_report_and_learning(client):
    data = client.post(
        "/interview", data={"job_description": "ML Engineer JD", "cv_text": "My CV"}
    ).json()
    sid = data["session_id"]
    data = client.post(
        "/interview",
        data={"session_id": sid, "question_id": data["question"]["id"], "answer": "Some answer"},
    ).json()
    data = client.post("/interview", data={"session_id": sid, "finish": "true"}).json()
    assert data["done"] and data["status"] == "completed"
    assert "## Learning plan" in data["result"]["report"]["markdown"]


def test_session_survives_in_get_endpoints(client):
    data, _ = _run_interview(client)
    sid = data["session_id"]
    assert client.get(f"/sessions/{sid}/report").status_code == 200
    state = client.get(f"/sessions/{sid}").json()["state"]
    json.dumps(state)  # whole state must be JSON-serialisable for the API/checkpointer
