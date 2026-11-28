from evaluation_agent.aggregation import aggregate_skill_scores


def item(skill, score, kind='main', failed=False):
    return {'question': {'skill': skill, 'question_type': kind},
            'evaluation': {'score': score, 'evaluation_failed': failed}}


def test_average_and_threshold():
    scores = aggregate_skill_scores([item('Python', 8), item('Python', 4), item('SQL', 3)])
    assert scores['Python'] == {'avg': 6, 'count': 2, 'scores': [8.,4.], 'weak': False}
    assert scores['SQL']['weak'] is True


def test_failures_not_zero():
    assert aggregate_skill_scores([item('Python', None), item('SQL', 0, failed=True)]) == {}
    assert aggregate_skill_scores([item('Python', 8), item('Python', None)])['Python']['avg'] == 8


def test_follow_up_excluded():
    assert aggregate_skill_scores([item('Python', 9), item('Python', 0, 'follow_up')])['Python']['avg'] == 9


def test_real_blank_score_counts():
    assert aggregate_skill_scores([item('Python', 0)])['Python']['weak'] is True


def test_invalid_scores_excluded():
    assert aggregate_skill_scores([item('Python', x) for x in [-1, 11, float('nan'), '7', True]]) == {}
