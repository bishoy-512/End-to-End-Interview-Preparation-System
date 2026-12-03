"""
Test doubles for the agent protocols. Used by the unit tests only (they let the
graph run without any network); the application never imports this module.
"""

from __future__ import annotations

import hashlib
from typing import Any

from ..agents.interview_policy import select_next

class FakeAnalysis:
    def analyze(self, cv_text: str, job_description_text: str) -> dict[str, Any]:
        skills = [
            ("Python", "high", 3, "medium", "matched"),
            ("Machine Learning", "high", 3, "medium", "matched"),
            ("Docker", "medium", 2, "easy", "not_found_in_cv"),
        ]
        planned = [
            {
                "skill_name": name,
                "priority": prio,
                "questions_count": n,
                "initial_difficulty": diff,
                "difficulty_range": ["easy", "medium", "hard"],
                "reason": "mock",
            }
            for name, prio, n, diff, _ in skills
        ]
        gap_entry = lambda s: {  # noqa: E731
            "skill_name": s[0],
            "status": s[4],
            "importance": "required",
            "expected_level": None,
            "priority": s[1],
            "candidate_evidence": [],
            "job_evidence": [],
        }
        return {
            "candidate_profile": {"name": "Fake Candidate"},
            "job_description": {"job_title": "Machine Learning Engineer"},
            "candidate_skills": [],
            "job_skills": [],
            "gap_analysis": {
                "total_required_skills": 3,
                "total_preferred_skills": 0,
                "matched_skills": [gap_entry(s) for s in skills if s[4] == "matched"],
                "missing_skills": [gap_entry(s) for s in skills if s[4] != "matched"],
            },
            "interview_plan": {
                "job_title": "Machine Learning Engineer",
                "total_questions": sum(s[2] for s in skills),
                "planned_skills": planned,
            },
        }

    

class FakeInterview:

    def next_question(self, plan, history, last_score):
        nxt = select_next(plan, history, last_score)
        if nxt is None:
            return None
        skill, level, n = nxt
        return {
            "id": f"{skill}-{n}".lower().replace(" ", "_"),
            "skill": skill,
            "difficulty": level,
            "text": f"[mock/{level}] Question #{n} about {skill}?",
            "question_type": "main",
            "parent_question_id": None,
        }

    def follow_up_question(self, question, answer, evaluation, history):
        score = evaluation.get("score", 0)
        missing_points = evaluation.get("missing_points", [])

        # No follow-up is needed if there are no missing points.
        if not missing_points:
            return None

        # Allow only one follow-up per main question.
        for item in history:
            previous_question = item["question"]

            if previous_question.get("parent_question_id") == question["id"]:
                return None

        missing_point = missing_points[0]
        skill = question["skill"]

        if score <= 3:
            difficulty = "easy"
            text = f"Can you explain the basic idea of {missing_point}?"
        elif score <= 6:
            difficulty = "medium"
            text = f"How would you apply {missing_point} in {skill}?"
        else:
            difficulty = "hard"
            text = f"What are the challenges or trade-offs related to {missing_point}?"

        return {
            "id": f"{question['id']}_follow_up",
            "skill": skill,
            "difficulty": difficulty,
            "text": f"[mock/{difficulty}] {text}",
            "question_type": "follow_up",
            "parent_question_id": question["id"],
        }
class FakeEvaluation:
    def evaluate(self, question, answer):
        answer = (answer or "").strip()
        if not answer:
            return {"score": 0.0, "feedback": "Empty answer.",
                    "correct_points": [], "missing_points": ["Any answer"]}
        # deterministic pseudo-score from answer length, 3..9
        score = min(9.0, 3.0 + len(answer) / 40)
        return {
            "score": round(score, 1),
            "feedback": f"Fake feedback for {question['skill']}.",
            "correct_points": ["mock correct point"],
            "missing_points": ["mock missing point"] if score < 8 else [],
        }


class FakeLearning:
    def recommend(self, payload):
        weak = [s for s, v in payload["skill_scores"].items() if v.get("weak")]
        topics = weak or ["Advanced topics in your target field"]
        return {
            "text": "Fake learning plan: " + ", ".join(topics),
            "recommended_topics": topics,
        }


class FakeReport:
    def generate(self, payload):
        from ..agents.report import build_report

        return build_report(payload)
