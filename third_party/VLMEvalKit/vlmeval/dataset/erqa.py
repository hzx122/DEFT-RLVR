import os.path as osp
import re
import string

import pandas as pd

from vlmeval.smp import load
from vlmeval.smp.file import LMUDataRoot
from vlmeval.smp.log import get_logger
from vlmeval.utils.mcq_answer_format import append_choice_answer_hint
from .image_vqa import ImageVQADataset

logger = get_logger(__name__)

ERQA_CATEGORY_ORDER = [
    'Action Reasoning',
    'Multi-view Reasoning',
    'Pointing',
    'Spatial Reasoning',
    'State Estimation',
    'Task Reasoning',
    'Trajectory Reasoning',
    'Other',
]

ERQA_ANSWER_INSTRUCTION_RE = re.compile(
    r'\s*Please answer directly with only the letter of the correct option and nothing else\.?\s*$',
    flags=re.IGNORECASE,
)
ERQA_CHOICE_SECTION_ANCHOR_RE = re.compile(
    r'(choices\s*:|you have the following options\.?|options\s*:)',
    flags=re.IGNORECASE,
)
ERQA_OPTION_MARK_RE = re.compile(
    r'(?<![A-Za-z])([A-J])\s*[\.\):：]\s*',
    flags=re.IGNORECASE,
)


def normalize_erqa_prompt(question: str) -> str:
    question = ERQA_ANSWER_INSTRUCTION_RE.sub('', str(question or '')).strip()
    return append_choice_answer_hint(question)


def extract_erqa_choice_map(question: str) -> dict[str, str]:
    question = ERQA_ANSWER_INSTRUCTION_RE.sub('', str(question or '')).strip()
    anchors = list(ERQA_CHOICE_SECTION_ANCHOR_RE.finditer(question))
    section = question[anchors[-1].start():] if anchors else question

    matches = list(ERQA_OPTION_MARK_RE.finditer(section))
    choice_map = {}
    for idx, match in enumerate(matches):
        label = match.group(1).upper()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(section)
        text = re.sub(r'\s+', ' ', section[start:end]).strip()
        if label not in choice_map:
            choice_map[label] = text

    return choice_map or {ch: ch for ch in 'ABCD'}


def augment_erqa_mcq_data(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    parsed_choices = [extract_erqa_choice_map(q) for q in data['question'].fillna('')]
    labels = {
        label
        for mapping in parsed_choices
        for label in mapping
        if len(label) == 1 and label in string.ascii_uppercase
    }
    ordered_labels = [ch for ch in string.ascii_uppercase if ch in labels] or list('ABCD')

    for label in ordered_labels:
        data[label] = [mapping.get(label, pd.NA) for mapping in parsed_choices]

    return data


class ERQADataset(ImageVQADataset):
    """ERQA: Embodied Reasoning QA Evaluation Dataset.

    Paper: Gemini Robotics: Bringing AI into the Physical World (2025)
    Original: https://github.com/embodiedreasoning/ERQA
    HuggingFace: https://huggingface.co/datasets/RunsenXu/ERQA

    ERQA is a benchmark covering spatial reasoning and world knowledge
    focused on real-world scenarios, particularly in robotics contexts.

    Data Format (VLMEvalKit TSV):
    - index: sample index
    - category: question type/category
    - image: base64 string (single) or JSON array (multiple)
    - question: text with <image> placeholders
    - answer: ground truth answer
    """

    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    force_use_dataset_prompt = True

    # Dataset source
    DATASET_URL = {
        'ERQA': "https://huggingface.co/datasets/RunsenXu/ERQA/resolve/main/ERQA.tsv",
    }

    DATASET_MD5 = {
        'ERQA': None,  # Will be updated if known
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @classmethod
    def supported_datasets(cls):
        return ['ERQA']

    def load_data(self, dataset):
        """Load ERQA data from TSV file."""
        data_root = LMUDataRoot()

        # Check if TSV exists locally
        tsv_file = osp.join(data_root, 'ERQA.tsv')

        if osp.exists(tsv_file):
            logger.info(f'Loading ERQA from {tsv_file}')
            data = load(tsv_file)
        else:
            # Download from URL
            url = self.DATASET_URL.get(dataset)
            if url:
                logger.info(f'Downloading ERQA from {url}')
                data = self.prepare_tsv(url, self.DATASET_MD5.get(dataset))
            else:
                raise FileNotFoundError(
                    f'ERQA dataset not found at {tsv_file} and no download URL configured.'
                )

        if not isinstance(data, pd.DataFrame):
            data = pd.DataFrame(data)

        # Ensure required columns exist
        required_cols = ['index', 'question', 'answer']
        for col in required_cols:
            if col not in data.columns:
                raise KeyError(f'ERQA data missing required column: {col}')

        # Add split column if not present
        if 'split' not in data:
            data['split'] = 'test'

        if 'dataset' not in data:
            data['dataset'] = 'ERQA'

        return data

    def build_prompt(self, line):
        """Build prompt for ERQA.

        ERQA questions contain <image> placeholders that need to be handled.
        """
        if isinstance(line, int):
            line = self.data.iloc[line]

        # Handle images
        if 'image' in line and line['image']:
            tgt_path = self.dump_image(line)
        else:
            tgt_path = []

        # Get question text
        question = normalize_erqa_prompt(line['question'])

        # Replace <image> placeholders with actual image references
        # The question already has <image> placeholders in the correct positions
        msgs = []

        # Check if question has <image> placeholders
        if '<image>' in question:
            # Split question by <image> placeholders
            parts = question.split('<image>')

            # Interleave images with text parts
            for i, part in enumerate(parts):
                if part.strip():
                    msgs.append(dict(type='text', value=part.strip()))

                # Add image after this part (if there's a corresponding image)
                if i < len(tgt_path):
                    msgs.append(dict(type='image', value=tgt_path[i]))
        else:
            # No <image> placeholders - add all images at the beginning
            if tgt_path:
                img_msgs = [dict(type='image', value=p) for p in tgt_path]
                msgs = img_msgs + [dict(type='text', value=question)]
            else:
                msgs = [dict(type='text', value=question)]

        return msgs

    def evaluate(self, eval_file, **judge_kwargs):
        """Evaluate ERQA predictions with strict MCQ option matching."""
        from .utils.spatial_bench.cal_scores import build_mcq_score_fn, eval_mcq_score

        logger.info(f'Evaluating ERQA from {eval_file}')
        score_fn = build_mcq_score_fn(**judge_kwargs)

        def _load_fn(path):
            data = load(path)
            if not isinstance(data, pd.DataFrame):
                data = pd.DataFrame(data)

            if 'prediction' not in data.columns:
                raise KeyError('Prediction file must contain a `prediction` column.')

            missing_cols = [
                col for col in ('question', 'answer', 'category')
                if col not in data.columns and col in self.data.columns
            ]
            if missing_cols:
                data = data.merge(
                    self.data[['index', *missing_cols]],
                    on='index',
                    how='left'
                )

            return augment_erqa_mcq_data(data)

        result = eval_mcq_score(
            load_fn=_load_fn,
            eval_file=eval_file,
            score_fn=score_fn,
            group_col='category',
            order=ERQA_CATEGORY_ORDER,
            dataset_name=getattr(self, 'dataset_name', 'ERQA')
        )

        overall = None
        if isinstance(result, pd.DataFrame) and 'metric' in result.columns:
            overall_row = result[result['metric'] == 'overall']
            if len(overall_row):
                overall = float(overall_row.iloc[0]['value'])
        if overall is not None:
            logger.info(f'ERQA evaluation completed. Overall Accuracy: {overall:.2f}%')
        return result
