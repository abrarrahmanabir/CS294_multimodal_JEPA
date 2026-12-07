"""Atomic checkpoint persistence and compatibility validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import Config
from .data.containers import PreparedData
from .reproducibility import environment_metadata, sha256_file, write_json


class CheckpointManager:
    def __init__(self, config: Config) -> None:
        self.config = config
        directory = config.resolve_path(config["checkpoint"]["directory"])
        assert directory is not None
        self.directory = directory
        self.model_path = directory / config["checkpoint"]["filename"]

    def action(self) -> str:
        """Return 'load' or 'train', refusing ambiguous overwrite situations."""

        checkpoint_cfg = self.config["checkpoint"]
        if self.model_path.exists():
            if checkpoint_cfg["resume_if_exists"]:
                return "load"
            if checkpoint_cfg["overwrite"]:
                return "train"
            raise FileExistsError(
                f"Checkpoint already exists at {self.model_path}. Set resume_if_exists=true to load it or overwrite=true to replace it."
            )
        if self.directory.exists() and any(self.directory.iterdir()) and not checkpoint_cfg["overwrite"]:
            raise FileExistsError(
                f"Output directory {self.directory} is nonempty but has no expected checkpoint. Choose an empty directory or set overwrite=true."
            )
        return "train"

    def save(
        self,
        model: torch.nn.Module,
        data: PreparedData,
        history: list[dict[str, float]],
        best_epoch: int,
        device: torch.device,
    ) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 1,
            "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "compatibility_fingerprint": self.config.compatibility_fingerprint(),
            "data_signature": data.raw.signature(),
            "n_rna": data.raw.rna.shape[1],
            "n_atac": data.raw.atac.shape[1],
            "n_batches": len(data.batch_categories),
            "batch_categories": data.batch_categories,
            "best_epoch": int(best_epoch),
            "history": history,
        }
        self.config.save_resolved(self.directory / "resolved_config.json")
        np.savez(
            self.directory / "split_indices.npz",
            train=data.splits.train,
            validation=data.splits.validation,
            test=data.splits.test,
        )
        source_path = self.config.resolve_path(self.config["data"]["path"])
        dataset_checksum = sha256_file(source_path) if source_path is not None and source_path.is_file() else None
        write_json(
            self.directory / "metadata.json",
            {
                "config_sha256": self.config.fingerprint(),
                "compatibility_sha256": self.config.compatibility_fingerprint(),
                "dataset_file_sha256": dataset_checksum,
                "data_signature": data.raw.signature(),
                "batch_categories": data.batch_categories,
                "preprocessing": data.preprocessing_summary,
                "best_epoch": int(best_epoch),
                "environment": environment_metadata(device),
            },
        )
        temporary = self.model_path.with_suffix(self.model_path.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(self.model_path)

    def load_payload(self, data: PreparedData) -> dict[str, Any]:
        required = [self.directory / "resolved_config.json", self.directory / "split_indices.npz", self.directory / "metadata.json"]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Checkpoint is incomplete; missing required artifacts: {missing}")
        try:
            payload = torch.load(self.model_path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(self.model_path, map_location="cpu")
        if payload.get("compatibility_fingerprint") != self.config.compatibility_fingerprint():
            raise ValueError("Checkpoint is incompatible with the configured data preprocessing or model architecture.")
        if payload.get("data_signature") != data.raw.signature():
            raise ValueError("Checkpoint was trained on different cells, features, availability masks, or matrix values.")
        if payload.get("batch_categories") != data.batch_categories:
            raise ValueError("Checkpoint batch categories do not match the current data.")
        with np.load(self.directory / "split_indices.npz") as saved_splits:
            for name, current in data.splits.as_dict().items():
                if name not in saved_splits or not np.array_equal(saved_splits[name], current):
                    raise ValueError(f"Checkpoint {name} split does not match the current deterministic split.")
        return payload
