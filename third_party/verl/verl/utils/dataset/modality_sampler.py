# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence

import torch
from torch.utils.data import Sampler


class ModalityGroupedDistributedSampler(Sampler[int]):
    """Distributed sampler that keeps every global batch in one modality bucket.

    The sampler builds global-batch-sized blocks from samples with the same
    modality signature, shuffles those blocks, and finally shards indices by
    rank with the same stride convention as ``DistributedSampler``. This keeps
    all DP ranks in a training step on the same image/video presence path.
    """

    def __init__(
        self,
        dataset,
        num_replicas: int,
        rank: int,
        global_batch_size: int,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = True,
    ) -> None:
        if num_replicas <= 0:
            raise ValueError(f"num_replicas must be positive, got {num_replicas}")
        if rank < 0 or rank >= num_replicas:
            raise ValueError(f"rank must be in [0, {num_replicas}), got {rank}")
        if global_batch_size <= 0:
            raise ValueError(f"global_batch_size must be positive, got {global_batch_size}")
        if global_batch_size % num_replicas != 0:
            raise ValueError(
                f"global_batch_size must be divisible by num_replicas, got {global_batch_size=} and {num_replicas=}"
            )
        if not drop_last:
            raise NotImplementedError("ModalityGroupedDistributedSampler currently requires drop_last=True")

        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.global_batch_size = global_batch_size
        self.local_batch_size = global_batch_size // num_replicas
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

        signatures = self._get_modality_signatures()
        if len(signatures) != len(dataset):
            raise ValueError(f"modality signature length {len(signatures)} != dataset length {len(dataset)}")

        buckets: dict[int, list[int]] = defaultdict(list)
        for index, signature in enumerate(signatures):
            buckets[int(signature)].append(index)
        self._bucket_indices = dict(buckets)

        self.num_global_batches = sum(len(indices) // self.global_batch_size for indices in self._bucket_indices.values())
        if self.num_global_batches == 0:
            raise ValueError(
                "No modality bucket has enough samples to form one global batch. "
                f"global_batch_size={self.global_batch_size}, bucket_sizes="
                f"{ {sig: len(indices) for sig, indices in self._bucket_indices.items()} }"
            )
        self.num_samples = self.num_global_batches * self.local_batch_size

    def _get_modality_signatures(self) -> Sequence[int]:
        if hasattr(self.dataset, "get_modality_signatures"):
            return self.dataset.get_modality_signatures()
        if hasattr(self.dataset, "modality_signatures"):
            return self.dataset.modality_signatures
        raise AttributeError(
            "Dataset must provide `get_modality_signatures()` or `modality_signatures` "
            "when data.modality_grouping=True."
        )

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)

        blocks: list[list[int]] = []
        for bucket_indices in self._bucket_indices.values():
            indices = list(bucket_indices)
            if self.shuffle:
                perm = torch.randperm(len(indices), generator=generator).tolist()
                indices = [indices[i] for i in perm]
            usable = (len(indices) // self.global_batch_size) * self.global_batch_size
            for start in range(0, usable, self.global_batch_size):
                blocks.append(indices[start : start + self.global_batch_size])

        if self.shuffle:
            block_perm = torch.randperm(len(blocks), generator=generator).tolist()
            blocks = [blocks[i] for i in block_perm]

        global_indices = [index for block in blocks for index in block]
        rank_indices = global_indices[self.rank :: self.num_replicas]
        assert len(rank_indices) == self.num_samples, f"{len(rank_indices)} != {self.num_samples}"
        return iter(rank_indices)

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
