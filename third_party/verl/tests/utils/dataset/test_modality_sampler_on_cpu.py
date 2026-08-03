from torch.utils.data import Dataset

from verl.utils.dataset.modality_sampler import ModalityGroupedDistributedSampler


class SignatureDataset(Dataset):
    def __init__(self, signatures):
        self.signatures = signatures

    def __len__(self):
        return len(self.signatures)

    def __getitem__(self, index):
        return index

    def get_modality_signatures(self):
        return self.signatures


def test_modality_grouped_sampler_keeps_global_batches_homogeneous():
    global_batch_size = 8
    dp_size = 4
    local_batch_size = global_batch_size // dp_size
    signatures = [1] * 32 + [2] * 32 + [3] * 32
    dataset = SignatureDataset(signatures)

    rank_indices = []
    for rank in range(dp_size):
        sampler = ModalityGroupedDistributedSampler(
            dataset,
            num_replicas=dp_size,
            rank=rank,
            global_batch_size=global_batch_size,
            seed=17,
            drop_last=True,
        )
        sampler.set_epoch(0)
        rank_indices.append(list(iter(sampler)))
        assert len(sampler) == 24

    num_steps = len(rank_indices[0]) // local_batch_size
    assert num_steps == 12

    for step in range(num_steps):
        step_signatures = []
        for rank in range(dp_size):
            start = step * local_batch_size
            end = start + local_batch_size
            step_signatures.extend(signatures[index] for index in rank_indices[rank][start:end])
        assert len(set(step_signatures)) == 1


def test_modality_grouped_sampler_drops_incomplete_global_batches_per_bucket():
    global_batch_size = 8
    dp_size = 4
    signatures = [1] * 10 + [2] * 16
    dataset = SignatureDataset(signatures)

    sampler = ModalityGroupedDistributedSampler(
        dataset,
        num_replicas=dp_size,
        rank=0,
        global_batch_size=global_batch_size,
        seed=0,
        drop_last=True,
    )

    # Bucket 1 contributes one global batch, bucket 2 contributes two.
    assert sampler.num_global_batches == 3
    assert len(sampler) == 6
