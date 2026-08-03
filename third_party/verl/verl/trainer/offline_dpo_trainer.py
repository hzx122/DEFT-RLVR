# Copyright 2026
#
# Licensed under the Apache License, Version 2.0.

from __future__ import annotations

import hydra
from functools import partial

from torchdata.stateful_dataloader import StatefulDataLoader

from verl.trainer.sft_trainer import SFTTrainer
from verl.utils.dataset.dataset_utils import SFTTensorCollator
from verl.utils.dataset.offline_dpo_dataset import PairwiseDistributedSampler, create_offline_dpo_dataset
from verl.utils.device import auto_set_device, get_device_name
from verl.utils.distributed import destroy_global_process_group
from verl.workers.engine_workers import TrainingWorker, TrainingWorkerConfig
from verl.workers.utils.losses import dpo_loss


class OfflineDPOTrainer(SFTTrainer):
    """SFT-like trainer for offline DPO over prebuilt preference pairs."""

    def _build_engine(self):
        self.loss_fn = partial(dpo_loss, config=self.config.dpo)

        config = TrainingWorkerConfig(
            model_type="language_model",
            model_config=self.model_config,
            engine_config=self.engine_config,
            optimizer_config=self.optimizer_config,
            checkpoint_config=self.checkpoint_config,
            profiler_config=self.profiler_config,
        )

        self.training_client = TrainingWorker(config=config)
        self.training_client.set_loss_fn(loss_fn=self.loss_fn)
        self.engine = self.training_client.engine

    def _build_dataset(self):
        config = self.config
        tokenizer = self.model_config.tokenizer
        processor = self.model_config.processor
        train_dataset = create_offline_dpo_dataset(
            config.data.train_files,
            config.data,
            tokenizer,
            processor,
            max_samples=config.data.get("train_max_samples", -1),
        )
        if config.data.val_files:
            val_dataset = create_offline_dpo_dataset(
                config.data.val_files,
                config.data,
                tokenizer,
                processor,
                max_samples=config.data.get("val_max_samples", -1),
            )
        else:
            val_dataset = None

        self.train_dataset, self.val_dataset = train_dataset, val_dataset

    def _build_dataloader(self):
        config = self.config
        device_name = get_device_name()
        dp_rank = self.engine.get_data_parallel_rank()
        dp_size = self.engine.get_data_parallel_size()

        self.global_batch_size = config.data.train_batch_size
        if self.global_batch_size % (2 * dp_size) != 0:
            raise ValueError(
                f"data.train_batch_size must be divisible by 2 * dp_size for adjacent DPO pairs, "
                f"got train_batch_size={self.global_batch_size}, dp_size={dp_size}"
            )
        self.train_batch_size_per_dp = self.global_batch_size // dp_size
        if self.train_batch_size_per_dp % 2 != 0:
            raise ValueError("Per-DP DPO batch size must be even")

        self.train_sampler = PairwiseDistributedSampler(
            self.train_dataset,
            shuffle=True,
            num_replicas=dp_size,
            rank=dp_rank,
            seed=self.config.trainer.seed,
            drop_last=True,
        )
        self.collate_fn = SFTTensorCollator(config.data.pad_mode)
        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.train_batch_size_per_dp,
            sampler=self.train_sampler,
            collate_fn=self.collate_fn,
            num_workers=self.config.data.num_workers,
            pin_memory=False,
            drop_last=True,
            pin_memory_device=device_name,
        )

        if self.val_dataset:
            self.val_sampler = PairwiseDistributedSampler(
                self.val_dataset,
                shuffle=False,
                num_replicas=dp_size,
                rank=dp_rank,
                seed=self.config.trainer.seed,
                drop_last=True,
            )
            self.val_dataloader = StatefulDataLoader(
                dataset=self.val_dataset,
                batch_size=self.train_batch_size_per_dp,
                sampler=self.val_sampler,
                collate_fn=self.collate_fn,
                num_workers=self.config.data.num_workers,
                pin_memory=False,
                drop_last=True,
                pin_memory_device=device_name,
            )
        else:
            self.val_dataloader = None


def run_offline_dpo(config):
    from verl.utils.distributed import initialize_global_process_group

    initialize_global_process_group()
    trainer = OfflineDPOTrainer(config=config)
    trainer.fit()
    destroy_global_process_group()


@hydra.main(config_path="config", config_name="offline_dpo_trainer", version_base=None)
def main(config):
    auto_set_device(config)
    run_offline_dpo(config)


if __name__ == "__main__":
    main()
