"""Notebook-friendly high-level experiment interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from .checkpoint import CheckpointManager
from .config import Config, load_config
from .data.containers import MultimodalData, PreparedData
from .data.dataset import make_dataloader
from .data.loaders import prepare_data
from .models.model import MultimodalJEPA
from .reproducibility import configure_reproducibility, resolve_device
from .training import train_model


@dataclass(frozen=True)
class EmbeddingResult:
    values: np.ndarray
    indices: np.ndarray
    cell_ids: np.ndarray


@dataclass(frozen=True)
class ReconstructionResult:
    rna_normalized: np.ndarray
    atac_probability: np.ndarray
    indices: np.ndarray
    rna_feature_indices: np.ndarray
    atac_feature_indices: np.ndarray


class MultimodalJEPAExperiment:
    """Prepare data once, then automatically load a compatible checkpoint or train one."""

    def __init__(self, config: Config, data: PreparedData) -> None:
        self.config = config
        self.data = data
        training = config["training"]
        configure_reproducibility(int(training["seed"]), bool(training["deterministic"]), int(training["num_threads"]))
        self.device = resolve_device(training["device"])
        self.checkpoints = CheckpointManager(config)
        self.model: MultimodalJEPA | None = None
        self.history: list[dict[str, float]] = []
        self.loaded_existing_checkpoint = False

    @classmethod
    def from_config(
        cls, path: str | Path, *, raw: MultimodalData | None = None
    ) -> "MultimodalJEPAExperiment":
        config = load_config(path)
        return cls(config, prepare_data(config, raw=raw))

    def _new_model(self) -> MultimodalJEPA:
        return MultimodalJEPA(
            self.data.raw.rna.shape[1],
            self.data.raw.atac.shape[1],
            len(self.data.batch_categories),
            self.config.values,
        )

    def train_or_load(self) -> MultimodalJEPA:
        """Load automatically when possible; otherwise train, save, and reload the best model."""

        action = self.checkpoints.action()
        if action == "train":
            model = self._new_model()
            history, best_epoch = train_model(model, self.data, self.config.values, self.device)
            self.checkpoints.save(model, self.data, history, best_epoch, self.device)
            del model
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self.loaded_existing_checkpoint = False
        else:
            self.loaded_existing_checkpoint = True
        payload = self.checkpoints.load_payload(self.data)
        model = self._new_model()
        model.load_state_dict(payload["model_state"], strict=True)
        model.to(self.device).eval()
        self.history = payload.get("history", [])
        self.model = model
        return model

    def get_embeddings(
        self,
        modality: Literal["joint", "rna", "atac"] = "joint",
        split: Literal["all", "train", "validation", "test"] = "all",
        *,
        observed_only: bool = True,
    ) -> EmbeddingResult:
        if self.model is None:
            self.train_or_load()
        assert self.model is not None
        if modality not in {"joint", "rna", "atac"}:
            raise ValueError("modality must be 'joint', 'rna', or 'atac'.")
        indices = np.arange(self.data.raw.n_cells) if split == "all" else self.data.splits.as_dict()[split]
        loader = make_dataloader(
            self.data, indices, self.config["training"], shuffle=False, seed=int(self.config["training"]["seed"]) + 2
        )
        latent_parts: list[np.ndarray] = []
        index_parts: list[np.ndarray] = []
        availability = {
            "joint": np.ones(self.data.raw.n_cells, dtype=bool),
            "rna": self.data.raw.rna_observed,
            "atac": self.data.raw.atac_observed,
        }[modality]
        key = {"joint": "z_joint", "rna": "z_rna", "atac": "z_atac"}[modality]
        with torch.no_grad():
            for cpu_batch in loader:
                batch_indices = cpu_batch["indices"].numpy()
                keep = availability[batch_indices] if observed_only else np.ones(batch_indices.size, dtype=bool)
                device_batch = {name: value.to(self.device) for name, value in cpu_batch.items()}
                outputs = self.model(device_batch)
                latent_parts.append(outputs[key].detach().cpu().numpy()[keep])
                index_parts.append(batch_indices[keep])
        result_indices = np.concatenate(index_parts)
        return EmbeddingResult(
            values=np.concatenate(latent_parts, axis=0),
            indices=result_indices,
            cell_ids=self.data.raw.cell_ids[result_indices],
        )

    def get_feature_subset_embeddings(
        self,
        modality: Literal["rna", "atac"],
        feature_mask: np.ndarray,
        split: Literal["all", "train", "validation", "test"] = "all",
        *,
        observed_only: bool = True,
    ) -> EmbeddingResult:
        """Encode a deterministic feature subset with the frozen trained modality encoder.

        Features outside ``feature_mask`` are zeroed only in each temporary minibatch. The
        stored encoder inputs and checkpoint are never modified.
        """

        if self.model is None:
            self.train_or_load()
        assert self.model is not None
        if modality not in {"rna", "atac"}:
            raise ValueError("modality must be 'rna' or 'atac'.")
        expected = self.data.raw.rna.shape[1] if modality == "rna" else self.data.raw.atac.shape[1]
        mask = np.asarray(feature_mask, dtype=bool)
        if mask.shape != (expected,) or not mask.any():
            raise ValueError(f"feature_mask must have shape ({expected},) and retain at least one feature.")
        indices = np.arange(self.data.raw.n_cells) if split == "all" else self.data.splits.as_dict()[split]
        loader = make_dataloader(
            self.data, indices, self.config["training"], shuffle=False, seed=int(self.config["training"]["seed"]) + 3
        )
        availability = self.data.raw.rna_observed if modality == "rna" else self.data.raw.atac_observed
        input_key = "rna_input" if modality == "rna" else "atac_input"
        encoder = self.model.rna_encoder if modality == "rna" else self.model.atac_encoder
        device_mask = torch.from_numpy(mask.astype(np.float32)).to(self.device)
        latent_parts: list[np.ndarray] = []
        index_parts: list[np.ndarray] = []
        with torch.no_grad():
            for cpu_batch in loader:
                batch_indices = cpu_batch["indices"].numpy()
                keep = availability[batch_indices] if observed_only else np.ones(batch_indices.size, dtype=bool)
                inputs = cpu_batch[input_key].to(self.device) * device_mask
                latent = self.model.shared_encoder(encoder(inputs)).detach().cpu().numpy()
                latent_parts.append(latent[keep])
                index_parts.append(batch_indices[keep])
        result_indices = np.concatenate(index_parts)
        return EmbeddingResult(
            values=np.concatenate(latent_parts, axis=0),
            indices=result_indices,
            cell_ids=self.data.raw.cell_ids[result_indices],
        )

    def get_reconstruction(
        self,
        indices: np.ndarray,
        *,
        rna_feature_indices: np.ndarray,
        atac_feature_indices: np.ndarray,
    ) -> ReconstructionResult:
        """Decode selected features without materializing full-dataset predictions."""

        if self.model is None:
            self.train_or_load()
        assert self.model is not None
        if self.config["loss"]["rna_likelihood"] != "negative_binomial":
            raise ValueError("rna_normalized reconstruction currently requires the negative_binomial likelihood.")
        if self.config["loss"]["atac_likelihood"] != "bernoulli":
            raise ValueError("atac_probability reconstruction currently requires the bernoulli likelihood.")
        rows = np.asarray(indices, dtype=np.int64)
        rna_features = np.asarray(rna_feature_indices, dtype=np.int64)
        atac_features = np.asarray(atac_feature_indices, dtype=np.int64)
        if rows.ndim != 1 or np.any(rows < 0) or np.any(rows >= self.data.raw.n_cells):
            raise ValueError("indices contains an invalid cell index.")
        if rna_features.ndim != 1 or np.any(rna_features < 0) or np.any(rna_features >= self.data.raw.rna.shape[1]):
            raise ValueError("rna_feature_indices contains an invalid feature index.")
        if atac_features.ndim != 1 or np.any(atac_features < 0) or np.any(atac_features >= self.data.raw.atac.shape[1]):
            raise ValueError("atac_feature_indices contains an invalid feature index.")
        loader = make_dataloader(
            self.data, rows, self.config["training"], shuffle=False, seed=int(self.config["training"]["seed"]) + 4
        )
        rna_index = torch.from_numpy(rna_features).to(self.device)
        atac_index = torch.from_numpy(atac_features).to(self.device)
        rna_parts: list[np.ndarray] = []
        atac_parts: list[np.ndarray] = []
        row_parts: list[np.ndarray] = []
        with torch.no_grad():
            for cpu_batch in loader:
                device_batch = {name: value.to(self.device) for name, value in cpu_batch.items()}
                outputs = self.model(device_batch)
                rna_normalized = torch.softmax(outputs["rna_output"], dim=1).index_select(1, rna_index)
                atac_probability = torch.sigmoid(outputs["atac_logits"].index_select(1, atac_index))
                rna_parts.append(rna_normalized.cpu().numpy())
                atac_parts.append(atac_probability.cpu().numpy())
                row_parts.append(cpu_batch["indices"].numpy())
        return ReconstructionResult(
            rna_normalized=np.concatenate(rna_parts, axis=0),
            atac_probability=np.concatenate(atac_parts, axis=0),
            indices=np.concatenate(row_parts),
            rna_feature_indices=rna_features.copy(),
            atac_feature_indices=atac_features.copy(),
        )
