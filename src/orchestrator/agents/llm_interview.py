from __future__ import annotations
import re 
from typing import Any, Callable

from llm import generate as generate_structured, load_prompt

from .interview_policy import select_next


def _normalize_question(text: str) -> str:
    """Normalize question text to make duplicate comparison easier."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _is_duplicate(new_question: str, history: list[dict]) -> bool:
    """Check whether the generated question already exists in history."""
    normalized_new = _normalize_question(new_question)

    for item in history:
        previous = item["question"]["text"]

        if normalized_new == _normalize_question(previous):
            return True

    return False


def _default_generate(system_prompt: str, user_prompt: str, schema):
    return generate_structured(user_prompt, schema, system_prompt=system_prompt)


class LLMInterview:
    def __init__(
        self,
        generate: Callable[..., Any] | None = None,
        retrieve_context: Callable[[str], str] | None = None,
    ):
        self._generate = generate or _default_generate
        self._retrieve_context = retrieve_context

    def next_question(self, plan: dict, history: list[dict], last_score: float | None):
        from pydantic import BaseModel

        class GeneratedQuestion(BaseModel):
            text: str

        nxt = select_next(plan, history, last_score)
        if nxt is None:
            return None
        skill, level, n = nxt

        previous = [h["question"]["text"] for h in history if h["question"]["skill"] == skill]
        retrieved_context = ""

        if self._retrieve_context:
            retrieval_query = (
                f"Job title: {plan.get('job_title')}\n"
                f"Skill: {skill}\n"
                f"Difficulty: {level}\n"
                "Technical interview questions and concepts."
            )

            try:
                retrieved_context = self._retrieve_context(retrieval_query) or ""
            except Exception:
                retrieved_context = ""
        prompt = (
            f"Job title: {plan.get('job_title')}\n"
            f"Skill: {skill}\nDifficulty: {level}\n"
            f"Previous questions on this skill (do NOT repeat): {previous or 'none'}\n"
            f"Knowledge Base Context:\n{retrieved_context or 'No context available.'}\n"
        
            "Return JSON with a single field: text."
        )
        for _ in range(3):
            out = self._generate(load_prompt("interview_question"), prompt, GeneratedQuestion)
            question_text = out.text.strip()

            if not _is_duplicate(question_text, history):
                return {
                    "id": f"{skill}-{n}".lower().replace(" ", "_"),
                    "skill": skill,
                    "difficulty": level,
                    "text": question_text,
                    "question_type": "main",
                    "parent_question_id": None,
                }

            prompt += (
                f"\nYour previous attempt was a duplicate: {question_text}. "
                "Generate a completely different question."
            )
    
        raise RuntimeError(
            "Could not generate a unique interview question after 3 attempts."
        )
    def follow_up_question(
        self,
        question: dict[str, Any],
        answer: str,
        evaluation: dict[str, Any],
        history: list[dict],
    ):
        from pydantic import BaseModel

        missing_points = evaluation.get("missing_points", [])

        if not missing_points:
            return None

        class GeneratedQuestion(BaseModel):
            text: str

        prompt = (
            f"Original question: {question['text']}\n"
            f"Candidate answer: {answer}\n"
            f"Missing points: {missing_points}\n"
            f"Previous questions: {[item['question']['text'] for item in history]}\n"
            "Generate exactly ONE focused follow-up question that explores "
            "one of the missing points. Do not repeat the original question "
            "or any previous question. Return JSON with a single field: text."
        )

        for _ in range(3):
            out = self._generate(
                load_prompt("interview_follow_up"),
                prompt,
                GeneratedQuestion,
            )
            question_text = out.text.strip()

            if not _is_duplicate(question_text, history):
                return {
                    "id": f"{question['id']}_follow_up",
                    "skill": question["skill"],
                    "difficulty": question["difficulty"],
                    "text": question_text,
                    "question_type": "follow_up",
                    "parent_question_id": question["id"],
                }

            prompt += (
                f"\nYour previous attempt was a duplicate: {question_text}. "
                "Generate a completely different follow-up question."
            )

        return None
