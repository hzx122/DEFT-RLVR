import re
import string
from collections.abc import Iterable, Mapping

# Zero-width characters (BOM, ZWSP, ZWNJ, ZWJ)
ZW_RE = re.compile(r'[\u200b\u200c\u200d\ufeff]')

QWEN_MCQ_ANSWER_HINT = (
    'Please show your choice in the answer field with only the choice letter, '
    'e.g., {"answer": "C"}.'
)


def append_choice_answer_hint(prompt: str, hint: str = QWEN_MCQ_ANSWER_HINT) -> str:
    prompt = str(prompt or '').rstrip()
    if hint in prompt:
        return prompt
    if not prompt:
        return hint
    return f'{prompt}\n{hint}'


def normalize_choice_letters(choices=None, default_letters: str = 'ABCDEF') -> str:
    if not choices:
        return default_letters

    if isinstance(choices, Mapping):
        raw_choices = choices.keys()
    elif isinstance(choices, Iterable) and not isinstance(choices, (str, bytes)):
        raw_choices = choices
    else:
        raw_choices = [choices]

    choice_set = set()
    for choice in raw_choices:
        token = str(choice).strip().upper()
        if len(token) == 1 and token in string.ascii_uppercase:
            choice_set.add(token)

    letters = ''.join(ch for ch in string.ascii_uppercase if ch in choice_set)
    return letters or default_letters


def _after_think(text: str) -> str:
    m_end = list(re.finditer(r'</\s*think\s*>', text, flags=re.IGNORECASE))
    if m_end:
        return text[m_end[-1].end():].strip()
    m_start = list(re.finditer(r'<\s*think\s*>', text, flags=re.IGNORECASE))
    if m_start:
        return text[m_start[-1].end():].strip()
    return text


def _extract_answer_field(text: str, letters: str):
    json_object = re.compile(
        rf'\{{[^{{}}]{{0,200}}?["\']answer["\']\s*:\s*["\']?\s*([{letters}])\s*["\']?[^{{}}]{{0,200}}?\}}',
        flags=re.IGNORECASE | re.DOTALL,
    )
    answer_line = re.compile(
        rf'(?mi)^\s*["\']?answer["\']?\s*[:=]\s*["\']?\s*([{letters}])\s*["\']?\s*[,.;:!?\]\}}]*\s*$',
        flags=re.IGNORECASE,
    )

    matches = list(json_object.finditer(text)) + list(answer_line.finditer(text))
    if not matches:
        return None
    matches.sort(key=lambda m: m.start())
    return matches[-1].group(1).upper()


def extract_choice_letter(
    answer_text: str,
    choices=None,
    tail_lines: int = 6,
    tail_window: int = 800,
    default_letters: str = 'ABCDEF',
):
    """
    Extract a single-choice option letter from free-form model output.

    Priority:
      1) JSON-like answer field, e.g. {"answer": "C"} or a standalone `answer: C` line
      2) <answer>...</answer> blocks
      3) Tail heuristics adapted from the existing MCQ matchers

    Return:
        - 'A'..'J' (restricted by `choices` when available) if a reliable match is found
        - False otherwise
    """
    if not isinstance(answer_text, str):
        return False

    text = ZW_RE.sub('', answer_text.strip())
    text = re.sub(re.escape(QWEN_MCQ_ANSWER_HINT), '', text, flags=re.IGNORECASE).strip()
    letters = normalize_choice_letters(choices, default_letters=default_letters)
    if not text or not letters:
        return False

    tail_segment = _after_think(text)

    # 1) JSON-like answer field. Prefer the post-think tail; fall back to the full text.
    for segment in (tail_segment, text):
        extracted = _extract_answer_field(segment, letters)
        if extracted:
            return extracted

    # 2) Block-level <answer>...</answer>
    tagged_answer_block = re.compile(
        rf'<\s*answer\b[^>]*>\s*([{letters}])(?:\s*[\.．:：\)\]】、])?.*?<\s*/\s*answer\s*>',
        flags=re.IGNORECASE | re.DOTALL,
    )
    m_block = tagged_answer_block.search(text)
    if m_block:
        return m_block.group(1).upper()

    # 3) Tail anchors: answer immediately before </answer> / </think>
    tail_block = text[-tail_window:]
    pat_ans = re.compile(
        rf'(?<![A-Za-z])[\(\[\{{（【]?\s*([{letters}])\s*[\)\]\}}）】]?\s*</\s*answer\s*>',
        re.IGNORECASE,
    )
    pat_think = re.compile(
        rf'(?<![A-Za-z])[\(\[\{{（【]?\s*([{letters}])\s*[\)\]\}}）】]?\s*</\s*think\s*>',
        re.IGNORECASE,
    )
    for pat in (pat_ans, pat_think):
        m = pat.search(tail_block)
        if m:
            return m.group(1).upper()

    # Helpers for the line-based heuristics below.
    punc_tight = r"\.,:;!?\)\]】》」』，。；、：）】》」』"
    example_answer_line = re.compile(
        r'(?i)\b(?:e\.g\.?|example|例如)\b.*["\']?answer["\']?\s*[:=]'
    )
    option_line_prefix = re.compile(
        r'^(?:[*_>\-\s]*)(?:option|options|choice|choices|选项)\s+[A-J]\s*[:：]',
        re.IGNORECASE,
    )
    md_single = re.compile(
        rf'^\s*[*_`>（）\[\]【】\(\)]*\s*([{letters}])\s*[*_`（）\[\]【】\(\)]*\s*$',
        re.IGNORECASE,
    )
    line_start_labeled = re.compile(
        rf'^\s*([{letters}])\s*[\.．:：\)\]】、-]\s+',
        re.IGNORECASE,
    )
    token_inline = re.compile(
        rf'(?<![A-Za-z])[*_`（\[\{{\(]*\s*([{letters}])\s*[*_`）\]\}})]*(?=$|[\s{punc_tight}])',
        re.IGNORECASE,
    )

    def _pick_from_lines(lines):
        for line in reversed([ln.strip() for ln in lines if ln.strip()]):
            if example_answer_line.search(line):
                continue
            if option_line_prefix.search(line):
                continue
            m = md_single.fullmatch(line)
            if m:
                return m.group(1).upper()
            m = line_start_labeled.match(line)
            if m:
                return m.group(1).upper()
            tokens = [t.upper() for t in token_inline.findall(line)]
            if tokens:
                uniq = sorted(set(tokens))
                if len(uniq) == 1:
                    return uniq[0]
        return None

    pick = _pick_from_lines(tail_segment.splitlines()[-tail_lines:])
    if pick:
        return pick

    pick = _pick_from_lines(text[-tail_window:].splitlines()[-tail_lines:])
    if pick:
        return pick

    # Phrase-style conclusion in the tail window.
    phrase_after = re.compile(
        rf'(?i)(?:final\s*answer|the\s*answer\s*is|answer(?:\s*is)?|correct\s*answer|'
        rf'答案|最终答案|结论|所以|因此|我选(?:择)?|选择|选)'
        rf'\s*[:：>＝=]?\s*[\(\[\{{（【]?\s*([{letters}])\s*[\)\]\}}）】]?(?:\b|[.)、。])'
    )
    matches = list(phrase_after.finditer(text[-tail_window:]))
    if matches:
        return matches[-1].group(1).upper()

    # Global fallback: unique standalone option token after dropping enumeration lines.
    cleaned_lines = []
    for line in text.splitlines():
        if example_answer_line.search(line):
            continue
        if option_line_prefix.search(line):
            continue
        cleaned_lines.append(line)
    cleaned = '\n'.join(cleaned_lines)

    token_upper_global = re.compile(
        rf'(?<![A-Za-z])[\(\[\{{（【]?\s*([{letters}])\s*[\)\]\}}）】]?(?![A-Za-z])',
        re.IGNORECASE,
    )
    tokens = [t.upper() for t in token_upper_global.findall(cleaned)]
    uniq = sorted(set(tokens))
    if len(uniq) == 1:
        return uniq[0]

    return False
