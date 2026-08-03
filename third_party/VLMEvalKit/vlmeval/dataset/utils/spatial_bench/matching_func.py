import ast
import re

from num2words import num2words
from vlmeval.utils.mcq_answer_format import extract_choice_letter

# Zero-width characters (BOM, ZWSP, ZWNJ, ZWJ)
ZW_RE = re.compile(
    r'[\u200b\u200c\u200d\ufeff]'
)

# Generic numeric pattern: integer / float / scientific notation
NUMERIC_PATTERN = r'[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?'

_NUM_RE = re.compile(NUMERIC_PATTERN)

# <answer>...</answer> block with a leading option letter (A–J)
TAGGED_ANSWER_BLOCK = re.compile(
    r'<\s*answer\b[^>]*>'  # <answer ...>
    r'\s*'
    r'([A-Ja-j])'
    r'(?:\s*[\.．:：\)\]】、])?'  # Optional trailing punctuation, e.g. A. / A: / A) etc.
    r'.*?'
    r'<\s*/\s*answer\s*>',
    flags=re.IGNORECASE | re.DOTALL,
)

# Numeric answer inside <answer>...</answer>
TAGGED_NUMERIC_ANSWER = re.compile(
    rf'<\s*answer\b[^>]*>'
    rf'\s*'
    rf'({NUMERIC_PATTERN})'
    rf'(?:[^\d<][^<]*)?'
    rf'<\s*/\s*answer\s*>',
    flags=re.IGNORECASE | re.DOTALL,
)


# Matching func for mcq
def can_match_option(
    answer_text: str,
    choices=None,
    tail_lines: int = 6,
    tail_window: int = 800
):
    return extract_choice_letter(
        answer_text=answer_text,
        choices=choices,
        tail_lines=tail_lines,
        tail_window=tail_window,
    )


def _after_think(text: str) -> str:
    m_end = list(re.finditer(r'</\s*think\s*>', text, flags=re.IGNORECASE))
    if m_end:
        return text[m_end[-1].end():].strip()
    m_start = list(re.finditer(r'<\s*think\s*>', text, flags=re.IGNORECASE))
    if m_start:
        return text[m_start[-1].end():].strip()
    return text


def _last_number(s: str):
    nums = re.findall(_NUM_RE, s)
    if nums:
        return float(nums[-1])
    return None


def build_word2num(max_n: int = 99, lang: str = "en"):
    mapping = {}
    for i in range(0, max_n + 1):
        word = num2words(i, lang=lang)
        mapping[word] = i
    return mapping


WORD2NUM = build_word2num(20)
WORD_NUMBER_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in WORD2NUM.keys()) + r")\b",
    flags=re.IGNORECASE,
)


def normalize_number_words(text: str) -> str:
    """
    Replace all recognizable English number phrases in `text`
    with their Arabic numeral strings.
    """
    def _repl(m: re.Match) -> str:
        key = m.group(1).lower()
        val = WORD2NUM.get(key)
        # Fallback: if not found in WORD2NUM, keep original text
        return str(val) if val is not None else m.group(0)

    return WORD_NUMBER_PATTERN.sub(_repl, text)


# Matching func for NA
def can_match_na(pred):
    try:
        if isinstance(pred, list):
            candidates = [str(pred[0])] if pred else []
        elif isinstance(pred, str) and pred.strip().startswith('[') and pred.strip().endswith(']'):
            seq = ast.literal_eval(pred)  # safer than eval
            candidates = [str(seq[0])] if isinstance(seq, list) and seq else [pred]
        else:
            candidates = [str(pred)]

        for raw in candidates:
            text = ZW_RE.sub('', raw.strip())
            text = normalize_number_words(text)

            # 1) <answer> ... </answer> numeric
            m = TAGGED_NUMERIC_ANSWER.search(text)
            if m:
                try:
                    return float(m.group(1))
                except Exception:
                    pass

            # 2) after </think>: use *last* number in the tail
            tail = _after_think(text)
            v = _last_number(tail)
            if v is not None:
                return v

            # 3) global fallback:
            #    - if only one unique number -> that one
            #    - else last number in full text
            nums = re.findall(_NUM_RE, text)
            if nums:
                uniq = sorted(set(nums))
                if len(uniq) == 1:
                    return float(uniq[0])
                return float(nums[-1])

        return None
    except Exception:
        return None
