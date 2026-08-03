import re
import string


LETTERS = "ABCDEFGHIJ"
FORMAT_SCORES = {
    "json_object": 1.0,
    "answer_field": 0.9,
    "answer_colon": 0.8,
    "single_letter": 0.5,
    "relaxed_answer": 0.0,
}

JSON_OBJECT_RE = re.compile(
    rf'^\{{"answer": "([{LETTERS}])"\}}$',
    re.IGNORECASE,
)
ANSWER_FIELD_RE = re.compile(
    rf'^"answer": "([{LETTERS}])"$',
    re.IGNORECASE,
)
MALFORMED_ANSWER_RE = re.compile(
    rf"(?mi)^\s*\{{?[\"']?answer[\"']?: [\"']?([{LETTERS}])[\"']?\}}?\s*$",
    re.IGNORECASE,
)
ANSWER_KEY_RE = re.compile(r"\banswer\b", re.IGNORECASE)
SINGLE_LETTER_RE = re.compile(
    rf"^\s*[*_`>（）\[\]【】\(\)]*\s*([{LETTERS}])\s*[*_`（）\[\]【】\(\)]*\s*$",
    re.IGNORECASE,
)
RELAXED_ANSWER_RE = re.compile(
    rf"""(?ix)
    (?:
        ["']?answer["']?\s*[:：]\s*["']?([{LETTERS}])["']?
        |
        \b(?:answer|choice|option)\s*(?:is|:|：)\s*["']?([{LETTERS}])\b
    )
    """
)


def _normalize_choice(value):
    if value is None:
        return None
    value = str(value).strip()
    if len(value) == 1 and value.isalpha():
        return value.upper()
    return None


def _as_bool(value):
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def extract_answer(solution_str, relaxed=False):
    """Extract the final MCQ choice and the matched answer format."""
    if not isinstance(solution_str, str):
        return None, None

    stripped = solution_str.strip()
    for format_name, pattern in (
        ("json_object", JSON_OBJECT_RE),
        ("answer_field", ANSWER_FIELD_RE),
    ):
        matches = pattern.findall(stripped)
        if matches:
            return matches[-1].upper(), format_name

    matches = MALFORMED_ANSWER_RE.findall(solution_str)
    if matches:
        return matches[-1].upper(), "answer_colon"

    if relaxed:
        matches = RELAXED_ANSWER_RE.findall(solution_str)
        choices = [choice for match in matches for choice in match if choice]
        if choices:
            return choices[-1].upper(), "relaxed_answer"

    if ANSWER_KEY_RE.search(solution_str):
        return None, None

    stripped_punctuation = string.punctuation + "，。！？；：、（）【】“”‘’"
    tokens = [token.strip(stripped_punctuation) for token in solution_str.split()]
    tokens = [token for token in tokens if token]
    if tokens and len(tokens[-1]) == 1 and tokens[-1].upper() in LETTERS:
        return tokens[-1].upper(), "single_letter"

    tail_lines = [line for line in solution_str.splitlines()[-6:] if line.strip()]
    for line in reversed(tail_lines):
        match = SINGLE_LETTER_RE.fullmatch(line)
        if match:
            return match.group(1).upper(), "single_letter"

    return None, None


def compute_score(
    solution_str,
    ground_truth,
    format_score=0.0,
    score=1.0,
    use_format_reward=True,
    answer_only_reward=False,
    **kwargs,
):
    if isinstance(ground_truth, dict):
        gt_target = ground_truth.get("target")
    else:
        gt_target = ground_truth

    use_format_reward = _as_bool(use_format_reward) and not _as_bool(answer_only_reward)
    answer, answer_format = extract_answer(solution_str, relaxed=not use_format_reward)
    gt_answer = _normalize_choice(gt_target)
    acc = float(answer is not None and gt_answer is not None and answer == gt_answer)
    if use_format_reward:
        graded_score = FORMAT_SCORES.get(answer_format, format_score) if acc else format_score
    else:
        graded_score = acc
    if score != 1.0:
        graded_score *= score

    return {
        "score": graded_score,
        "acc": acc,
        "pred": answer or "",
        "answer_format": answer_format or "none",
        "format_score": FORMAT_SCORES.get(answer_format, 0.0),
    }
