from verl.utils.reward_score import default_compute_score
from verl.utils.reward_score.mcq_answer import compute_score


def test_mcq_answer_default_keeps_format_reward():
    result = compute_score('Reasoning text.\n{"answer": "C"}', "C")

    assert result["acc"] == 1.0
    assert result["score"] == 0.8
    assert result["answer_format"] == "answer_colon"


def test_mcq_answer_answer_only_reward_ignores_format_penalty():
    result = compute_score('Reasoning text.\n{"answer": "C"}', "C", use_format_reward=False)

    assert result["acc"] == 1.0
    assert result["score"] == 1.0
    assert result["answer_format"] == "answer_colon"


def test_mcq_answer_answer_only_alias_uses_relaxed_extraction():
    result = compute_score("After checking the image, the answer is C.", "C", answer_only_reward=True)

    assert result["acc"] == 1.0
    assert result["score"] == 1.0
    assert result["answer_format"] == "relaxed_answer"


def test_default_compute_score_forwards_mcq_reward_kwargs():
    result = default_compute_score(
        data_source="VST500K_MCQ",
        solution_str='Reasoning text.\n{"answer": "C"}',
        ground_truth="C",
        answer_only_reward=True,
    )

    assert result["score"] == 1.0
