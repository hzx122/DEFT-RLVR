import ast
import json
import os
import os.path as osp
import re

import pandas as pd
import portalocker
from huggingface_hub import snapshot_download
from tqdm import tqdm

from vlmeval.smp import LMUDataRoot, dump, get_cache_path, load, modelscope_flag_set, toliststr
from vlmeval.utils.mcq_answer_format import append_choice_answer_hint
from .image_mcq import ImageMCQDataset


class ViewSpatialBench(ImageMCQDataset):
    """
    ViewSpatial-Bench.

    Reference:
      ViewSpatial-Bench: Evaluating Multi-perspective Spatial Localization in Vision-Language Models
      https://arxiv.org/abs/2505.21500
    """

    TYPE = 'MCQ'

    DATASET_URL = {
        'ViewSpatialBench': 'https://huggingface.co/datasets/lmms-lab-si/EASI-Leaderboard-Data/resolve/main/ViewSpatialBench.tsv'  # noqa: E501
    }
    DATASET_MD5 = {
        'ViewSpatialBench': 'c1c0c1522c5b8f5d72b3abad6af105cd'
    }

    def _task_category(self):
        return [
            'Camera perspective - Relative Direction',
            'Camera perspective - Object View Orientation',
            'Person perspective - Object View Orientation',
            'Person perspective - Relative Direction',
            'Person perspective - Scene Simulation Relative Direction'
        ]

    def _normalize_local_root(self, path: str):
        if not path:
            return None

        path = osp.abspath(osp.expanduser(path))
        candidates = [path, osp.join(path, 'ViewSpatial-Bench')]

        for candidate in candidates:
            if not osp.isdir(candidate):
                continue
            if osp.isfile(osp.join(candidate, 'ViewSpatial-Bench.json')):
                return candidate

        return None

    def _normalize_local_image_path(self, image_path, local_root: str):
        def fix_one(x: str):
            if not isinstance(x, str):
                return x

            s = x.strip()
            s = os.path.expanduser(os.path.expandvars(s))
            if osp.isabs(s):
                return osp.normpath(s)

            prefixes = ('ViewSpatial-Bench/', './ViewSpatial-Bench/', './')
            for prefix in prefixes:
                if s.startswith(prefix):
                    s = s[len(prefix):]
                    break

            return osp.normpath(osp.join(local_root, s.lstrip(r'\/')))

        if isinstance(image_path, list):
            return [fix_one(x) for x in image_path]

        if isinstance(image_path, str) and image_path.strip().startswith('[') and image_path.strip().endswith(']'):
            try:
                parsed = ast.literal_eval(image_path)
                if isinstance(parsed, list):
                    return [fix_one(x) for x in parsed]
            except Exception:
                pass

        return fix_one(image_path)

    def _force_rebuild_tsv(self) -> bool:
        return os.environ.get('FORCE_REBUILD_TSV', '0') == '1'

    def _is_valid_local_tsv(self, data) -> bool:
        required = {'index', 'question_type', 'image_path', 'question', 'candidates', 'answer'}
        return isinstance(data, pd.DataFrame) and not data.empty and required.issubset(set(data.columns))

    def _build_local_tsv(self, local_root: str, data_path: str):
        json_path = osp.join(local_root, 'ViewSpatial-Bench.json')
        with open(json_path, 'r', encoding='utf-8') as f:
            raw = json.load(f)

        records = []
        for idx, item in enumerate(raw):
            answer = str(item.get('answer', '')).strip()
            match = re.match(r'^\s*([A-Z])(?:[\.\s].*)?$', answer)
            answer = match.group(1) if match else answer

            records.append({
                'index': idx,
                'question_type': item.get('question_type', ''),
                'image_path': self._normalize_local_image_path(item.get('image_path', []), local_root),
                'question': item.get('question', ''),
                'candidates': item.get('choices', ''),
                'answer': answer,
            })

        data = pd.DataFrame(records)
        dump(data, data_path)
        return data

    def _localize_local_data(self, data, local_root: str):
        if 'image_path' not in data.columns:
            return data

        data = data.copy()
        data['image_path'] = data['image_path'].map(
            lambda p: self._normalize_local_image_path(p, local_root)
        )
        return data

    def prepare_tsv(self, url, file_md5=None, repo_id='lidingm/ViewSpatial-Bench'):
        local_root = None
        for env_name in ('VIEWSPATIAL_ROOT', 'VIEWSPATIAL_DATA_ROOT'):
            local_root = self._normalize_local_root(os.environ.get(env_name))
            if local_root is not None:
                break

        if local_root is not None:
            data_root = LMUDataRoot()
            os.makedirs(data_root, exist_ok=True)
            data_path = osp.join(data_root, f'{self.dataset_name}.tsv')
            self.data_path = data_path
            lock_path = f'{data_path}.lock'
            with portalocker.Lock(lock_path, 'w', timeout=300):
                if osp.exists(data_path) and not self._force_rebuild_tsv():
                    data = load(data_path)
                    if self._is_valid_local_tsv(data):
                        return self._localize_local_data(data, local_root)

                data = self._build_local_tsv(local_root, data_path)

            return self._localize_local_data(data, local_root)

        data = super().prepare_tsv(url, file_md5)

        cache_path = get_cache_path(repo_id)
        SENTINEL_NAME = ".viewspatialbench_extracted"
        if (cache_path and os.path.isdir(cache_path)
                and os.path.isfile(os.path.join(cache_path, SENTINEL_NAME))):
            dataset_path = cache_path
        else:
            def _write_sentinel(sentinel_path, text="ok"):
                tmp = sentinel_path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    f.write(text)
                os.replace(tmp, sentinel_path)

            def unzip_hf_zip(pth):
                import zipfile

                base_dir = pth
                zip_files = [
                    os.path.join(base_dir, f) for f in os.listdir(base_dir)
                    if f.endswith('.zip')
                ]
                zip_files.sort()

                for zip_file in tqdm(zip_files, desc='Unpacking Origin Data...'):
                    with zipfile.ZipFile(zip_file, 'r') as zf:
                        for info in zf.infolist():
                            if info.is_dir():
                                continue

                            rel = os.path.normpath(info.filename).lstrip('/\\')
                            dst = os.path.join(pth, rel)

                            absp = os.path.abspath(pth)
                            absd = os.path.abspath(dst)
                            if not absd.startswith(absp + os.sep):
                                raise RuntimeError(f'Unsafe path in zip: {info.filename}')

                            os.makedirs(os.path.dirname(dst), exist_ok=True)
                            with zf.open(info, 'r') as src, open(dst, 'wb') as out:
                                out.write(src.read())

                sentinel_path = os.path.join(pth, SENTINEL_NAME)
                _write_sentinel(sentinel_path, text="done")
                print('ViewSpatial data extracted to current directory with original layout.')

            if modelscope_flag_set():
                from modelscope import dataset_snapshot_download
                dataset_path = dataset_snapshot_download(dataset_id=repo_id)
            else:
                dataset_path = snapshot_download(repo_id=repo_id, repo_type='dataset')

            unzip_hf_zip(dataset_path)

        # === Transfer rel path to abs path ===
        if 'image_path' in data.columns:
            def fix_one(x: str):
                if not isinstance(x, str):
                    return x
                s = x.strip()
                s = os.path.expanduser(os.path.expandvars(s))

                if not dataset_path:
                    return os.path.normpath(s)
                return os.path.normpath(os.path.join(dataset_path, s.lstrip(r'\/')))

            def to_abs(p):
                if isinstance(p, list):
                    return [fix_one(xx) for xx in p]
                if isinstance(p, str) and p.strip().startswith('[') and p.strip().endswith(']'):
                    try:
                        lst = ast.literal_eval(p)
                        if isinstance(lst, list):
                            return [fix_one(xx) for xx in lst]
                    except Exception:
                        pass
                return fix_one(p)

            data['image_path'] = data['image_path'].map(to_abs)

        return data

    def build_prompt(self, line):
        if self.meta_only:
            tgt_path = toliststr(line['image_path'])
        else:
            tgt_path = self.dump_image(line)

        question = line['question']
        choices = line['candidates']

        # prompt format from viewspatial bench paper
        question_text = f"Question: {question}\n"
        choices_text = f"Choices: {choices}\n"
        prompt = append_choice_answer_hint(question_text + choices_text)

        msgs = []
        if isinstance(tgt_path, list):
            msgs.extend([dict(type='image', value=p) for p in tgt_path])
        else:
            msgs = [dict(type='image', value=tgt_path)]
        msgs.append(dict(type='text', value=prompt))

        return msgs

    def evaluate(self, eval_file, **judge_kwargs):
        from .utils.spatial_bench.cal_scores import build_mcq_score_fn, eval_mcq_score

        # Select MCQ scoring function (rule-based or LLM-based) according to judge_kwargs['model'].
        score_fn = build_mcq_score_fn(**judge_kwargs)

        return eval_mcq_score(
            load_fn=load,
            eval_file=eval_file,
            score_fn=score_fn,
            group_col='question_type',
            order=self._task_category(),
            dataset_name=getattr(self, 'dataset_name', 'ViewSpatialBench')
        )
