# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 Search-R1 Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Adapted from search_r1_like_qa_em.py to use \boxed{} format instead of <answer></answer>

import random
import re
import string


def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def em_check(prediction, golden_answers):
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    normalized_prediction = normalize_answer(prediction)
    score = 0
    for golden_answer in golden_answers:
        golden_answer = normalize_answer(golden_answer)
        if golden_answer == normalized_prediction:
            score = 1
            break
    return score


def subem_check(prediction, golden_answers):
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    normalized_prediction = normalize_answer(prediction)
    score = 0
    for golden_answer in golden_answers:
        golden_answer = normalize_answer(golden_answer)
        if golden_answer in normalized_prediction:
            score = 1
            break
    return score


def extract_solution(solution_str):
    """Extract the answer from \boxed{} format.

    This is adapted from math_reward.py's last_boxed_only_string logic.
    """
    idx = solution_str.rfind("\\boxed")
    if "\\boxed " in solution_str:
        return "\\boxed " + solution_str.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = solution_str.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(solution_str):
        if solution_str[i] == "{":
            num_left_braces_open += 1
        if solution_str[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        return None

    # Extract content between \boxed{ and }
    boxed_str = solution_str[idx : right_brace_idx + 1]

    # Remove \boxed{ prefix and } suffix
    if "\\boxed " in boxed_str:
        left = "\\boxed "
        return boxed_str[len(left):]
    else:
        left = "\\boxed{"
        if boxed_str[:len(left)] == left and boxed_str[-1] == "}":
            return boxed_str[len(left):-1]

    return None


def compute_score(solution_str, ground_truth, method="strict", format_score=0.0, score=1.0):
    """The scoring function for exact match (EM) using \boxed{} format.

    Args:
        solution_str: the solution text
        ground_truth: the ground truth dict with 'target' key, or a string
        method: the method to extract the solution, choices are 'strict' and 'flexible'
        format_score: the score for the format
        score: the score for the correct answer
    """
    # Handle both dict format (with 'target' key) and string format
    if isinstance(ground_truth, dict):
        gt_target = ground_truth.get("target")
    else:
        gt_target = ground_truth

    answer = extract_solution(solution_str=solution_str)
    do_print = random.randint(1, 64) == 1

    if do_print:
        print("--------------------------------")
        print(f"Golden answers: {gt_target}")
        if answer is not None:
            print(f"Extracted answer is not None: {answer}")
        else:
            print("Extracted answer: None!")
        print(f"Solution string: {solution_str}")

    if answer is None:
        # Fallback: if no \boxed{} found, use the full output as extracted answer
        if do_print:
            print("No \\boxed{} found, using full output as fallback")
        answer = solution_str.strip()

    # Check if answer matches ground truth
    if em_check(answer, gt_target):
        return score
    else:
        return format_score


def compute_score_subem(solution_str, ground_truth, method="strict", format_score=0.0, score=1.0):
    """The scoring function for substring exact match (EM) using \boxed{} format.

    Args:
        solution_str: the solution text
        ground_truth: the ground truth dict with 'target' key, or a string
        method: the method to extract the solution, choices are 'strict' and 'flexible'
        format_score: the score for the format
        score: the score for the correct answer
    """
    # Handle both dict format (with 'target' key) and string format
    if isinstance(ground_truth, dict):
        gt_target = ground_truth.get("target")
    else:
        gt_target = ground_truth

    answer = extract_solution(solution_str=solution_str)
    do_print = random.randint(1, 64) == 1

    if do_print:
        print("--------------------------------")
        print(f"Golden answers: {gt_target}")
        print(f"Extracted answer: {answer}")
        print(f"Solution string: {solution_str}")

    if answer is None:
        # Fallback: if no \boxed{} found, use the full output as extracted answer
        if do_print:
            print("No \\boxed{} found, using full output as fallback")
        answer = solution_str.strip()

    # Check if answer matches ground truth
    if subem_check(answer, gt_target):
        return score
    else:
        return format_score
