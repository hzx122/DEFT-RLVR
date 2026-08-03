"""DistillSFTDataset: 让 verl SFT 读"序列化列"parquet 的薄子类。

背景: AutoVLA 蒸馏数据的 video 字段跨样本有两种形状 —— 有的样本 video["video"]=file_uri(str),
有的是 internal H265 descriptor(dict)。同一 parquet 列里 str vs dict 混合会让 pyarrow 在
to_parquet 时报 "cannot mix struct and non-struct"。tools/data_pipeline/vl_unified_to_verl.py
--serialize-cols 把 videos/images/extra_info/messages 列序列化成 JSON 字符串写盘(规避该冲突);
本子类在读侧把这几列 json.loads 回 Python 对象, 再走 MultiTurnSFTDataset 原有的抽帧逻辑。

零改动 verl 核心: 通过 verl SFT 的 data.custom_cls.path / name 注入本类即可, hzx/RL 的
MultiTurnSFTDataset 直接读 struct parquet 的路径完全不受影响。
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from verl.utils.dataset.multiturn_sft_dataset import (
    MultiTurnSFTDataset,
    convert_nested_value_to_list_recursive,
    extract_system_prompt_and_generation,
)

# 序列化写盘的列(与 vl_unified_to_verl._write_parquet serialize_cols 分支保持一致)
_SERIALIZED_COLS = ("videos", "images", "extra_info", "messages")


class DistillSFTDataset(MultiTurnSFTDataset):
    """读 serialize-cols parquet, 反序列化后复用父类抽取逻辑。"""

    def _read_files_and_process(self):
        dataframes = []
        for parquet_file in self.parquet_files:
            df = pd.read_parquet(parquet_file, dtype_backend="pyarrow")
            for col in _SERIALIZED_COLS:
                if col in df.columns:
                    df[col] = df[col].map(lambda v: json.loads(v) if isinstance(v, str) else v)
            dataframes.append(df)
        self.dataframe = pd.concat(dataframes)

        total = len(self.dataframe)
        print(f"[DistillSFTDataset] dataset len: {total}")

        if self.max_samples > 0 and self.max_samples < total:
            if self.shuffle:
                rngs_args = (self.seed,) if self.seed is not None else ()
                rng = np.random.default_rng(*rngs_args)
                indices = rng.choice(total, size=self.max_samples, replace=False)
            else:
                indices = np.arange(self.max_samples)
            self.dataframe = self.dataframe.iloc[indices.tolist()]
            print(f"[DistillSFTDataset] selected {self.max_samples} samples out of {total}")

        self.messages = self.dataframe[self.messages_key].apply(
            convert_nested_value_to_list_recursive
        ).tolist()

        if self.tools_key in self.dataframe.columns:
            self.tools = self.dataframe[self.tools_key].apply(
                convert_nested_value_to_list_recursive
            ).tolist()
        else:
            self.tools = None

        if self.enable_thinking_key in self.dataframe.columns:
            self.enable_thinking = self.dataframe[self.enable_thinking_key].tolist()
        else:
            self.enable_thinking = None

        self.system_prompt, self.generation_prompt = extract_system_prompt_and_generation(self.tokenizer)
