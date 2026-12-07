"""Sparse minibatch materialization for PyTorch."""

from __future__ import annotations

import random
from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .containers import PreparedData


class CellIndexDataset(Dataset[int]):
    def __init__(self, indices: Sequence[int]):
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return self.indices.size

    def __getitem__(self, index: int) -> int:
        return int(self.indices[index])


class SparseBatchCollator:
    """Slice sparse matrices once per minibatch and materialize dense float tensors."""

    def __init__(self, data: PreparedData):
        self.data = data

    def __call__(self, indices: list[int]) -> dict[str, torch.Tensor]:
        rows = np.asarray(indices, dtype=np.int64)
        raw = self.data.raw
        return {
            "indices": torch.from_numpy(rows),
            "rna_input": torch.from_numpy(self.data.rna_input[rows].toarray()).float(),
            "atac_input": torch.from_numpy(self.data.atac_input[rows].toarray()).float(),
            "rna_target": torch.from_numpy(raw.rna[rows].toarray()).float(),
            "atac_target": torch.from_numpy((raw.atac[rows].toarray() > 0).astype(np.float32)),
            "rna_observed": torch.from_numpy(raw.rna_observed[rows]),
            "atac_observed": torch.from_numpy(raw.atac_observed[rows]),
            "batch": torch.from_numpy(self.data.batch_codes[rows]).long(),
        }


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_dataloader(
    data: PreparedData,
    indices: np.ndarray,
    training_config: dict,
    *,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        CellIndexDataset(indices),
        batch_size=int(training_config["batch_size"]),
        shuffle=shuffle,
        num_workers=int(training_config["num_workers"]),
        pin_memory=bool(training_config["pin_memory"]),
        drop_last=bool(training_config["drop_last"] and shuffle),
        collate_fn=SparseBatchCollator(data),
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=bool(training_config["num_workers"] > 0),
    )

