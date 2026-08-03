import re
import os
from datetime import datetime


def _extract_answer(text):
    pattern = r'<answer>\s*(.*?)\s*</answer>'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def _normalize_number(num_str):
    try:
        num_str = num_str.replace(',', '')
        return float(num_str)
    except Exception:
        return None


def _wer(reference, hypothesis):
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    m = len(ref_words)
    n = len(hyp_words)
    d = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        d[i][0] = i
    for j in range(n + 1):
        d[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                d[i][j] = 1 + min(d[i - 1][j], d[i][j - 1], d[i - 1][j - 1])
    return d[m][n] / max(1, m)


def _compute_rouge_score(reference, hypothesis, use_stemmer=True):
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=use_stemmer)
    scores = scorer.score(reference, hypothesis)
    return (scores['rouge1'].fmeasure + scores['rouge2'].fmeasure + scores['rougeL'].fmeasure) / 3


def compute_score(solution_str, ground_truth, **kwargs):
    """Compute Video-R1 style reward score.

    Supports 5 question types: multiple choice, numerical, OCR, free-form, regression.
    Uses <answer> tag extraction for both prediction and ground truth.

    Args:
        solution_str: Model's response string.
        ground_truth: Ground truth dict or string. If dict, expects 'target' and 'problem_type'.

    Returns:
        dict with 'score', 'acc', 'format_score', 'problem_type'.
    """
    if isinstance(ground_truth, dict):
        gt_text = ground_truth.get("target", "")
        problem_type = ground_truth.get("problem_type", "multiple choice")
    else:
        gt_text = str(ground_truth)
        problem_type = kwargs.get("problem_type", "multiple choice")

    output_ans = _extract_answer(solution_str)
    gt_ans = _extract_answer(gt_text) if "<answer>" in gt_text else gt_text.strip()

    format_score = compute_format_score(solution_str)

    try:
        if problem_type == "multiple choice":
            acc = 1.0 if output_ans.strip() == gt_ans.strip() else 0.0
        elif problem_type == "numerical":
            gt_has_decimal = ("." in gt_ans) or ("," in gt_ans)
            out_has_decimal = ("." in output_ans) or ("," in output_ans)
            if gt_has_decimal != out_has_decimal:
                acc = 0.0
            else:
                gt_number = _normalize_number(gt_ans)
                out_number = _normalize_number(output_ans)
                if gt_number is None or out_number is None:
                    acc = 0.0
                else:
                    acc = 1.0 if round(gt_number, 2) == round(out_number, 2) else 0.0
        elif problem_type == "OCR":
            error_rate = _wer(gt_ans, output_ans)
            acc = max(0.0, min(1.0, 1 - error_rate))
        elif problem_type == "free-form":
            acc = max(0.0, min(1.0, _compute_rouge_score(gt_ans, output_ans)))
        elif problem_type == "regression":
            gt_number = _normalize_number(gt_ans)
            out_number = _normalize_number(output_ans)
            if gt_number is None or out_number is None:
                acc = 0.0
            else:
                rel_diff = (abs(out_number - gt_number) + 1e-9) / (abs(gt_number) + 1e-9)
                acc = 1 - min(1.0, max(0.0, rel_diff))
        else:
            acc = 0.0
    except Exception:
        acc = 0.0

    return {
        "score": acc + format_score,
        "acc": acc,
        "format_score": format_score,
        "problem_type": problem_type,
    }


def compute_format_score(solution_str):
    """Check if response follows <think>...</think><answer>...</answer> format."""
    pattern = r"<think>.*?</think>\s*<answer>.*?</answer>"
    return 1.0 if re.fullmatch(pattern, solution_str, re.DOTALL) else 0.0
