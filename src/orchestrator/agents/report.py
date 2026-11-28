"""Build the candidate's report from the interview and learning outputs."""

from __future__ import annotations

import json
from typing import Annotated, Any

import llm
from pydantic import BaseModel, Field, StringConstraints

from ..state import SCORE_MAX

ReportText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ReportNarrative(BaseModel):
    summary: ReportText
    strength_details: list[ReportText] = Field(max_length=6)
    improvement_details: list[ReportText] = Field(max_length=6)


def _evaluation_evidence(history: list[dict]) -> list[dict]:
    evidence = []
    for item in history:
        evaluation = item.get("evaluation") or {}
        if evaluation.get("score") is None or evaluation.get("evaluation_failed"):
            continue
        question = item["question"]
        evidence.append({
            "skill": question["skill"],
            "question": question.get("text"),
            "score": evaluation["score"],
            "correct_points": evaluation.get("correct_points", []),
            "missing_points": evaluation.get("missing_points", []),
        })
    return evidence


def build_report(payload: dict, narrative: ReportNarrative | None = None) -> dict:
    scores = payload["skill_scores"]
    assessed = {skill: score for skill, score in scores.items() if score.get("count")}
    strengths = [skill for skill, score in assessed.items() if not score["weak"]]
    weaknesses = [skill for skill, score in assessed.items() if score["weak"]]
    unassessed = list(scores.keys() - assessed.keys())
    for planned in (payload.get("plan") or {}).get("planned_skills", []):
        skill = planned["skill_name"]
        if skill not in assessed and skill not in unassessed:
            unassessed.append(skill)
    unassessed.sort()

    job_title = payload.get("job_title") or "Practice interview"
    strength_details = narrative.strength_details if narrative else []
    improvement_details = narrative.improvement_details if narrative else []
    summary = (
        f"{len(assessed)} of {len(assessed) + len(unassessed)} skills assessed."
        if assessed else "No scored answers were available for this interview."
    )
    if narrative:
        summary = narrative.summary

    lines = [f"# Interview Report — {job_title}", "", summary, "", "## Skill scores", ""]
    if assessed:
        lines += ["| Skill | Score | Scored answers |", "| --- | ---: | ---: |"]
        for skill, score in assessed.items():
            label = skill.replace("|", r"\|").replace("\n", " ")
            lines.append(f"| {label} | {score['avg']:.1f}/{SCORE_MAX:g} | {score['count']} |")
    else:
        lines.append("No scores available.")
    lines += ["", "## Strengths", "", ", ".join(strengths) or "No strengths identified."]
    if strength_details:
        lines += ["", *[f"- {detail}" for detail in strength_details]]
    lines += ["", "## Areas to improve", "", ", ".join(weaknesses) or "No weaknesses identified."]
    if improvement_details:
        lines += ["", *[f"- {detail}" for detail in improvement_details]]
    if unassessed:
        lines += ["", "## Unassessed skills", "", ", ".join(unassessed)]

    return {
        "job_title": job_title,
        "summary": summary,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "unassessed": unassessed,
        "strength_details": strength_details,
        "improvement_details": improvement_details,
        "markdown": "\n".join(lines) + "\n",
    }


def include_learning_plan(report: dict, learning: dict) -> dict:
    """Attach the plan after the Learning Agent has read the preliminary report."""
    if "learning_plan" in report:
        return report

    text = (learning.get("text") or "").strip()
    if not text:
        text = "\n".join(f"- {topic}" for topic in learning.get("recommended_topics", []))
    markdown = (report.get("markdown") or "").rstrip()
    return {
        **report,
        "learning_plan": learning,
        "markdown": (
            f"{markdown}\n\n## Learning plan\n\n"
            f"{text or 'A learning plan is unavailable.'}\n"
        ),
    }


class RealReport:
    def generate(self, payload: dict[str, Any]) -> dict[str, Any]:
        evidence = _evaluation_evidence(payload.get("history", []))
        if not evidence:
            return build_report(payload)

        prompt = json.dumps(
            {
                "role": payload.get("job_title"),
                "skill_scores": {
                    skill: score for skill, score in payload["skill_scores"].items()
                    if score.get("count")
                },
                "evaluations": evidence,
            },
            ensure_ascii=False,
        )
        narrative = llm.generate(
            prompt, ReportNarrative, system_prompt=llm.load_prompt("interview_report")
        )
        return build_report(payload, narrative)
