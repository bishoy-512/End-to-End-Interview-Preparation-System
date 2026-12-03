import os
import sys
from pathlib import Path

import groq
import httpx
import openai
from fastapi.testclient import TestClient
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ["ORCH_DB"] = ":memory:"

import llm
from orchestrator import api
from orchestrator.agents.report import RealReport
from orchestrator.graph import build_graph


class Output(BaseModel):
    answer: str


def completion(model, content):
    return {
        "id": "fake-response",
        "model": model,
        "object": "chat.completion",
        "created": 1,
        "choices": [{
            "index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": content},
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def test_sdk_retry_validation_fallback_and_usage(monkeypatch):
    delays = []
    monkeypatch.setattr(llm.time, "sleep", delays.append)
    monkeypatch.setattr(llm, "_usage", {})
    primary_requests = []
    fallback_requests = []

    def primary(request):
        primary_requests.append(request)
        if len(primary_requests) == 1:
            return httpx.Response(429, json={"error": {"message": "rate limit"}})
        return httpx.Response(200, json=completion("primary-test", '{"wrong_field": true}'))

    def fallback(request):
        fallback_requests.append(request)
        return httpx.Response(200, json=completion("fallback-test", '{"answer":"ok"}'))

    with (
        groq.Groq(api_key="test", max_retries=0,
                  http_client=httpx.Client(transport=httpx.MockTransport(primary))) as groq_client,
        openai.OpenAI(api_key="test", max_retries=0,
                      http_client=httpx.Client(transport=httpx.MockTransport(fallback))) as openai_client,
    ):
        client = llm.LLMClient((
            llm.Provider("groq", "primary-test", lambda: groq_client),
            llm.Provider("openai", "fallback-test", lambda: openai_client),
        ))
        assert client.generate("Question", Output).answer == "ok"

    assert len(primary_requests) == 3
    assert len(fallback_requests) == 1
    assert delays == [0.25]
    assert b"Retry with JSON" in primary_requests[-1].content
    usage = llm.usage_snapshot()
    assert usage["groq", "primary-test"].responses == 2
    assert usage["groq", "primary-test"].total_tokens == 30
    assert usage["openai", "fallback-test"].prompt_tokens == 10
    assert usage["openai", "fallback-test"].completion_tokens == 5


def test_report_uses_scored_evidence_and_preserves_unassessed_skills(monkeypatch):
    def generate(prompt, schema, **kwargs):
        assert "Described generators" in prompt
        assert "raw candidate answer" not in prompt
        assert "Docker" not in prompt
        return schema(
            summary="Your Python answer correctly described generators.",
            strength_details=["Described generators."],
            improvement_details=[],
        )

    monkeypatch.setattr(llm, "generate", generate)
    report = RealReport().generate({
        "job_title": "Engineer",
        "skill_scores": {
            "Python": {"avg": 8.0, "count": 1, "weak": False},
            "Docker": {"avg": 0.0, "count": 0, "weak": True},
        },
        "plan": {"planned_skills": [{"skill_name": "FastAPI"}]},
        "history": [
            {
                "question": {"skill": "Python", "text": "What are generators?"},
                "answer": "raw candidate answer",
                "evaluation": {"score": 8, "correct_points": ["Described generators"]},
            },
            {
                "question": {"skill": "Docker", "text": "What is a Docker image?"},
                "evaluation": {"score": None, "evaluation_failed": True},
            },
        ],
    })
    assert report["strengths"] == ["Python"]
    assert report["weaknesses"] == []
    assert report["unassessed"] == ["Docker", "FastAPI"]
    assert "8.0/10" in report["markdown"]


def test_page_and_real_report_via_interview_endpoint(monkeypatch):
    def generate(prompt, schema, **kwargs):
        return schema(summary="Generated summary", strength_details=[], improvement_details=[])

    from orchestrator.agents import AgentSet
    from orchestrator.agents.report import RealReport
    from orchestrator.tests import fakes

    monkeypatch.setattr(llm, "generate", generate)
    monkeypatch.setattr(api, "_graph", build_graph(AgentSet(
        analysis=fakes.FakeAnalysis(), interview=fakes.FakeInterview(),
        evaluation=fakes.FakeEvaluation(), learning=fakes.FakeLearning(), report=RealReport())))
    client = TestClient(api.app)
    page = client.get("/")
    assert page.status_code == 200
    assert "Start interview" in page.text and "Download report" in page.text

    started = client.post("/interview", data={"job_description": "Engineer", "cv_text": "CV"})
    assert started.status_code == 200
    session = started.json()["session_id"]
    answer = {
        "session_id": session,
        "question_id": started.json()["question"]["id"],
        "answer": "My answer",
    }
    client.post("/interview", data=answer).raise_for_status()
    assert client.post("/interview", data=answer).status_code == 409
    result = client.post("/interview", data={"session_id": session, "finish": True}).json()["result"]
    assert result["report"]["summary"] == "Generated summary"
    assert result["report"]["learning_plan"] == result["learning"]
    assert result["learning"]["text"] in result["report"]["markdown"]
