"""Adaptive interview policy: which skill and difficulty to ask next.

Walks the interview plan skill by skill and moves the difficulty up or down
according to the candidate's previous scores.
"""

from __future__ import annotations

from typing import Any

_LEVELS = ["easy", "medium", "hard", "expert"]


def _skill_question_counts(history: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in history:
        question = item["question"]
        # Follow-up questions should not count toward the interview plan.
        if question.get("question_type", "main") != "main":
            continue
        skill = question["skill"]
        counts[skill] = counts.get(skill, 0) + 1
    return counts


def _adjust_difficulty(level, score, difficulty_range):
    """Adjust difficulty based on the candidate's previous score."""
    if not difficulty_range:
        return level

    idx = difficulty_range.index(level) if level in difficulty_range else 0

    if score >= 7:
        idx += 1
    elif score < 4:
        idx -= 1

    # Keep the difficulty within the allowed range.
    idx = max(0, min(len(difficulty_range) - 1, idx))
    return difficulty_range[idx]


def select_next(plan, history, last_score):
    """Which skill / difficulty is next?
    -> (skill_name, difficulty, number_of_this_question_within_skill) or None."""
    counts = _skill_question_counts(history)
    for ps in plan["planned_skills"]:
        asked = counts.get(ps["skill_name"], 0)
        if asked >= ps["questions_count"]:
            continue

        rng = ps.get("difficulty_range") or _LEVELS[:3]
        level = ps.get("initial_difficulty", "easy")

        skill_history = [
            item for item in history
            if item["question"]["skill"] == ps["skill_name"]
            and item["question"].get("question_type", "main") == "main"
        ]

        for item in skill_history:
            score = item.get("evaluation", {}).get("score")
            if score is not None:
                level = _adjust_difficulty(level, score, rng)

        if (
            skill_history
            and skill_history[-1].get("evaluation", {}).get("score") is None
            and history[-1] is skill_history[-1]
            and last_score is not None
        ):
            level = _adjust_difficulty(level, last_score, rng)

        return ps["skill_name"], level, asked + 1

    return None
