# Copyright 2026
#
# Licensed under the Apache License, Version 2.0.

from __future__ import annotations

import math
from typing import Iterator

import torch
from omegaconf import DictConfig, ListConfig
from torch.utils.data import Sampler

from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset


class OfflineDPOFlatDataset(MultiTurnSFTDataset):
    """Flat chosen/rejected dataset for offline DPO.

    Input parquet rows must be ordered as adjacent pairs:
    ``chosen_0, rejected_0, chosen_1, rejected_1, ...``. The normal
    ``messages/images/videos`` columns are tokenized by ``MultiTurnSFTDataset``.
    Additional columns:

    - ``ref_logp``: precomputed reference sequence log-prob.
    - ``is_chosen``: True for chosen rows, False for rejected rows.
    """

    def __init__(self, *args, **kwargs):
        self._offline_dpo_config = kwargs.get("config", None)
        super().__init__(*args, **kwargs)
        self.ref_logp_key = self.config_get("ref_logp_key", "ref_logp")
        self.is_chosen_key = self.config_get("is_chosen_key", "is_chosen")
        if len(self.dataframe) % 2 != 0:
            raise ValueError(f"Offline DPO flat dataset must have even row count, got {len(self.dataframe)}")
        if self.ref_logp_key not in self.dataframe.columns:
            raise ValueError(f"Missing required column `{self.ref_logp_key}` for offline DPO")
        if self.is_chosen_key not in self.dataframe.columns:
            raise ValueError(f"Missing required column `{self.is_chosen_key}` for offline DPO")

    def config_get(self, key: str, default):
        config = getattr(self, "_offline_dpo_config", None)
        if config is None:
            return default
        return config.get(key, default)

    def __getitem__(self, item):
        res = super().__getitem__(item)
        row = self.dataframe.iloc[item]
        res["ref_logp"] = torch.tensor(float(row[self.ref_logp_key]), dtype=torch.float32)
        res["is_chosen"] = torch.tensor(bool(row[self.is_chosen_key]), dtype=torch.bool)
        res["sequence_index"] = torch.tensor(int(item), dtype=torch.long)
        return res


class PairwiseDistributedSampler(Sampler[int]):
    """Distributed sampler that keeps chosen/rejected rows adjacent."""

    def __init__(
        self,
        dataset,
        num_replicas: int,
        rank: int,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = True,
    ):
        if len(dataset) % 2 != 0:
            raise ValueError("PairwiseDistributedSampler requires an even-length flat dataset")
        if rank < 0 or rank >= num_replicas:
            raise ValueError(f"Invalid rank {rank} for num_replicas={num_replicas}")
        self.dataset = dataset
        self.num_pairs = len(dataset) // 2
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

        if drop_last:
            self.num_pairs_per_rank = self.num_pairs // self.num_replicas
            self.total_pairs = self.num_pairs_per_rank * self.num_replicas
        else:
            self.num_pairs_per_rank = math.ceil(self.num_pairs / self.num_replicas)
            self.total_pairs = self.num_pairs_per_rank * self.num_replicas

    def __iter__(self) -> Iterator[int]:
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            pair_indices = torch.randperm(self.num_pairs, generator=generator).tolist()
        else:
            pair_indices = list(range(self.num_pairs))

        if self.drop_last:
            pair_indices = pair_indices[: self.total_pairs]
        elif len(pair_indices) < self.total_pairs:
            pair_indices += pair_indices[: self.total_pairs - len(pair_indices)]

        pair_indices = pair_indices[self.rank : self.total_pairs : self.num_replicas]
        flat_indices = []
        for pair_idx in pair_indices:
            flat_indices.extend([2 * pair_idx, 2 * pair_idx + 1])
        return iter(flat_indices)

    def __len__(self) -> int:
        return 2 * self.num_pairs_per_rank

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch


def create_offline_dpo_dataset(data_paths, data_config: DictConfig, tokenizer, processor, max_samples=-1):
    if not isinstance(data_paths, list | ListConfig):
        data_paths = [data_paths]
    return OfflineDPOFlatDataset(
        parquet_files=data_paths,
        tokenizer=tokenizer,
        config=data_config,
        processor=processor,
        max_samples=max_samples,
    )
