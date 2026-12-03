"""The app is wired to the real agents, and they degrade gracefully."""

from fastapi.testclient import TestClient

from evaluation_agent.evaluator import Judgment
from orchestrator import api
from orchestrator.agents import build_agents, real
from orchestrator.agents.llm_interview import LLMInterview


def test_build_agents_returns_only_real_agents():
    agents = build_agents()
    assert isinstance(agents.analysis, real.RealAnalysis)
    assert isinstance(agents.interview, LLMInterview)
    assert isinstance(agents.evaluation, real.RealEvaluation)
    assert isinstance(agents.learning, real.RealLearning)
    assert isinstance(agents.report, real.RealReport)


def test_health_reports_agent_implementations(monkeypatch):
    monkeypatch.setattr(api, "_graph", None)
    monkeypatch.setattr(api, "_agents", None)
    body = TestClient(api.app).get("/health").json()
    assert body["agents"] == {
        "analysis": "RealAnalysis", "interview": "LLMInterview",
        "evaluation": "RealEvaluation", "learning": "RealLearning", "report": "RealReport",
    }
    monkeypatch.setattr(api, "_graph", None)
    monkeypatch.setattr(api, "_agents", None)


def test_grading_survives_knowledge_base_outage(monkeypatch):
    """Ollama/Chroma down -> the answer is still graded, just marked provisional."""

    def kb_down(query):
        raise ConnectionError("ollama not running")

    monkeypatch.setattr(real, "retrieve_interview_context", kb_down)

    def judge(system_prompt, user_prompt, schema):
        return Judgment.model_validate({
            "dimension_scores": {"technical_accuracy": 8, "completeness": 7, "relevance": 9,
                                 "communication": 8, "problem_solving": None},
            "feedback": "Good.", "correct_points": ["x"], "missing_points": [],
            "incorrect_points": [], "suggested_answer": "A better answer.",
            "grounding_status": "grounded", "evidence_quotes": ["quote not in context"],
        })

    question = {"id": "q1", "skill": "Python", "difficulty": "easy", "text": "What is a list?"}
    result = real.RealEvaluation(generate=judge).evaluate(question, "A mutable sequence.")

    assert result["evaluation_failed"] is False
    assert result["score"] is not None and result["score"] > 0
    assert result["grounding_status"] == "insufficient_context"
    assert "provisional" in result["feedback"]
