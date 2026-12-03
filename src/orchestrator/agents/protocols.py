from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol
from dotenv import load_dotenv
load_dotenv()

class AnalysisAgent(Protocol):
    def analyze(self, cv_text: str, job_description_text: str) -> dict[str, Any]:
        """-> dict with at least: interview_plan, gap_analysis,
        candidate_skills, job_skills (the JobAnalysisResult as dict)."""


class InterviewAgent(Protocol):
    def next_question(
        self,
        plan: dict[str, Any],
        history: list[dict[str, Any]],
        last_score: float | None,
    ) -> dict[str, Any] | None:
        """-> {id, skill, difficulty, text}, or None when the interview is over."""


    def follow_up_question(
        self,
        question: dict[str, Any],
        answer: str,
        evaluation: dict[str, Any],
        history: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Generate one targeted follow-up question based on the evaluation."""

class EvaluationAgent(Protocol):
    def evaluate(self, question: dict[str, Any], answer: str) -> dict[str, Any]:
        """-> {score (0..10), feedback, correct_points, missing_points}"""


class LearningAgent(Protocol):
    def recommend(self, payload: dict[str, Any]) -> dict[str, Any]:
        """payload: {job_title, skill_scores, gaps, history, report}
        -> {text, recommended_topics: [str]}"""


class ReportAgent(Protocol):
    def generate(self, payload: dict[str, Any]) -> dict[str, Any]:
        """payload: {job_title, plan, skill_scores, history, analysis}
        -> {strengths: [str], weaknesses: [str], markdown: str, ...}"""


@dataclass
class AgentSet:
    analysis: AnalysisAgent
    interview: InterviewAgent
    evaluation: EvaluationAgent
    learning: LearningAgent
    report: ReportAgent

def build_agents() -> AgentSet:
    """The real agents. Heavy dependencies (RAG, embeddings) load lazily on first use."""
    from . import real
    from .llm_interview import LLMInterview

    return AgentSet(
        analysis=real.RealAnalysis(),
        interview=LLMInterview(retrieve_context=real.retrieve_interview_context),
        evaluation=real.RealEvaluation(),
        learning=real.RealLearning(),
        report=real.RealReport(),
    )
