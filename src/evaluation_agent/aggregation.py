"""Aggregate valid main-question scores, matching the orchestrator policy."""
from math import isfinite
from orchestrator.state import SCORE_MAX, WEAK_SKILL_THRESHOLD


def aggregate_skill_scores(history: list[dict]) -> dict[str, dict]:
    per_skill: dict[str, list[float]] = {}
    for item in history:
        question = item['question']
        if question.get('question_type', 'main') != 'main':
            continue
        evaluation = item.get('evaluation') or {}
        score = evaluation.get('score')
        if evaluation.get('evaluation_failed') or score is None:
            continue
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            continue
        if not isfinite(score) or not 0 <= score <= SCORE_MAX:
            continue
        per_skill.setdefault(question['skill'], []).append(float(score))
    out = {}
    for skill, scores in per_skill.items():
        avg = sum(scores) / len(scores)
        out[skill] = {'avg': round(avg, 2), 'count': len(scores),
                      'scores': scores, 'weak': avg < WEAK_SKILL_THRESHOLD}
    return out
