import copy
import os
import re


STEP_BY_STEP_PROMPT = (
    "Please reason step by step. Put your reasoning process inside <think>...</think>, "
    "then put your final answer inside <answer>...</answer>."
)
STEP_BY_STEP_PROMPT_ZH = "请逐步推理。将推理过程放在 <think>...</think> 中，然后将最终答案放在 <answer>...</answer> 中。"

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_TRUE_VALUES = {"1", "true", "yes", "y", "on"}


def text_action_cot_prompt_enabled() -> bool:
    return os.getenv("VLMEVAL_TEXT_ACTION_COT_PROMPT", "").strip().lower() in _TRUE_VALUES


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text" and isinstance(item.get("value"), str):
                chunks.append(item["value"])
            elif item.get("type") == "text" and isinstance(item.get("text"), str):
                chunks.append(item["text"])
        return "\n".join(chunks)
    if isinstance(content, dict):
        if content.get("type") == "text" and isinstance(content.get("value"), str):
            return content["value"]
        if content.get("type") == "text" and isinstance(content.get("text"), str):
            return content["text"]
    return ""


def _has_cot_template(text: str) -> bool:
    return "<think>" in text and "<answer>" in text


def _select_prompt(text: str) -> str:
    return STEP_BY_STEP_PROMPT_ZH if _CJK_RE.search(text or "") else STEP_BY_STEP_PROMPT


def _append_prompt_to_text(text: str, prompt: str) -> str:
    if _has_cot_template(text):
        return text
    return f"{text.rstrip()}\n{prompt}" if text else prompt


def _append_to_flat_message(message):
    text = _content_text(message)
    if _has_cot_template(text):
        return message

    prompt = _select_prompt(text)
    new_message = copy.deepcopy(message)

    if isinstance(new_message, str):
        return _append_prompt_to_text(new_message, prompt)

    if isinstance(new_message, dict):
        if new_message.get("type") == "text" and isinstance(new_message.get("value"), str):
            new_message["value"] = _append_prompt_to_text(new_message["value"], prompt)
        elif new_message.get("type") == "text" and isinstance(new_message.get("text"), str):
            new_message["text"] = _append_prompt_to_text(new_message["text"], prompt)
        return new_message

    if isinstance(new_message, list):
        for item in reversed(new_message):
            if not isinstance(item, dict) or item.get("type") != "text":
                continue
            if isinstance(item.get("value"), str):
                item["value"] = _append_prompt_to_text(item["value"], prompt)
                return new_message
            if isinstance(item.get("text"), str):
                item["text"] = _append_prompt_to_text(item["text"], prompt)
                return new_message
        new_message.append({"type": "text", "value": prompt})
    return new_message


def apply_text_action_cot_prompt(message):
    """Append the TextAction CoT instruction without touching default prompts."""
    if not text_action_cot_prompt_enabled():
        return message

    if isinstance(message, list) and message and all(isinstance(x, dict) and "role" in x for x in message):
        new_message = copy.deepcopy(message)
        for item in reversed(new_message):
            if item.get("role") == "user":
                item["content"] = _append_to_flat_message(item.get("content", ""))
                return new_message
        return new_message

    return _append_to_flat_message(message)
