"""Configuration loading, default resolution, and validation."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


DEFAULT_CONFIG: dict[str, Any] = {
    "data": {
        "format": "anndata_combined",
        "path": None,
        "backed": True,
        "rna_modality": "rna",
        "atac_modality": "atac",
        "rna_layer": None,
        "atac_layer": None,
        "combined": {
            "feature_modality_key": "modality",
            "rna_feature_value": "Gene Expression",
            "atac_feature_value": "Peaks",
        },
        "availability": {
            "rna_observed_key": None,
            "rna_observed_values": None,
            "atac_observed_key": None,
            "atac_observed_values": None,
            "infer_from_nonzero": True,
        },
        "batch_key": None,
        "cell_id_key": None,
    },
    "preprocessing": {
        "backed_scan_chunk_size": 1000,
        "rna": {
            "min_cells": 1,
            "min_fraction": 0.0,
            "max_features": None,
            "input_transform": "log1p_library_size",
            "target_sum": 10000.0,
        },
        "atac": {
            "min_cells": 1,
            "min_fraction": 0.0,
            "max_features": None,
            "input_transform": "tfidf",
            "tfidf_scale": 10000.0,
        },
    },
    "split": {
        "train_fraction": 0.70,
        "validation_fraction": 0.15,
        "test_fraction": 0.15,
        "group_key": None,
        "stratify_keys": [],
    },
    "model": {
        "modality_hidden_dims": [512, 256],
        "shared_hidden_dims": [128],
        "latent_dim": 16,
        "decoder_hidden_dims": [128, 256],
        "activation": "gelu",
        "normalization": "layer",
        "dropout": 0.10,
        "batch_conditioning": True,
        "batch_embedding_dim": 8,
        "batch_adversary": {
            "enabled": True,
            "hidden_dims": [64, 32],
            "gradient_reversal_scale": 1.0,
        },
    },
    "loss": {
        "alignment_weight": 1.0,
        "sigreg_weight": 0.02,
        "rna_reconstruction_weight": 1.0,
        "atac_reconstruction_weight": 1.0,
        "batch_adversary_weight": 1.0,
        "rna_likelihood": "negative_binomial",
        "atac_likelihood": "bernoulli",
        "sigreg": {
            "enabled": True,
            "num_slices": 256,
            "num_knots": 17,
            "t_max": 3.0,
            "minimum_samples": 2,
        },
    },
    "training": {
        "seed": 42,
        "device": "auto",
        "deterministic": True,
        "epochs": 500,
        "batch_size": 128,
        "num_workers": 0,
        "num_threads": 1,
        "pin_memory": True,
        "drop_last": False,
        "learning_rate": 0.0001,
        "weight_decay": 0.001,
        "optimizer": "adamw",
        "gradient_clip_norm": 0.0,
        "mixed_precision": False,
        "early_stopping": {
            "enabled": True,
            "patience": 50,
            "min_delta": 0.0,
        },
    },
    "checkpoint": {
        "directory": "checkpoints/multimodal_jepa",
        "filename": "model.pt",
        "resume_if_exists": True,
        "overwrite": False,
    },
}


def _merge_strict(default: Mapping[str, Any], supplied: Mapping[str, Any], path: str = "") -> dict[str, Any]:
    unknown = set(supplied) - set(default)
    if unknown:
        location = path or "configuration root"
        raise ValueError(f"Unknown keys at {location}: {sorted(unknown)}")
    result = copy.deepcopy(dict(default))
    for key, value in supplied.items():
        default_value = default[key]
        if isinstance(default_value, Mapping):
            if not isinstance(value, Mapping):
                raise TypeError(f"Expected an object for {path + key}, found {type(value).__name__}.")
            result[key] = _merge_strict(default_value, value, f"{path}{key}.")
        else:
            result[key] = copy.deepcopy(value)
    return result


def _require_choice(value: Any, choices: set[str], name: str) -> None:
    if value not in choices:
        raise ValueError(f"{name} must be one of {sorted(choices)}, found {value!r}.")


def _validate(config: Mapping[str, Any]) -> None:
    data = config["data"]
    _require_choice(data["format"], {"anndata_combined", "mudata", "programmatic"}, "data.format")
    if data["format"] != "programmatic" and not data["path"]:
        raise ValueError("data.path is required unless data.format is 'programmatic'.")

    prep = config["preprocessing"]
    if prep["backed_scan_chunk_size"] <= 0:
        raise ValueError("preprocessing.backed_scan_chunk_size must be positive.")
    _require_choice(
        prep["rna"]["input_transform"],
        {"none", "log1p", "log1p_library_size"},
        "preprocessing.rna.input_transform",
    )
    _require_choice(
        prep["atac"]["input_transform"], {"none", "binary", "tfidf"}, "preprocessing.atac.input_transform"
    )
    for modality in ("rna", "atac"):
        section = prep[modality]
        if section["min_cells"] < 0 or not 0 <= section["min_fraction"] <= 1:
            raise ValueError(f"Invalid feature filter for preprocessing.{modality}.")
        if section["max_features"] is not None and section["max_features"] <= 0:
            raise ValueError(f"preprocessing.{modality}.max_features must be positive or null.")

    split = config["split"]
    fractions = [split["train_fraction"], split["validation_fraction"], split["test_fraction"]]
    if any(x <= 0 for x in fractions) or abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("Split fractions must be positive and sum to 1.")
    if not isinstance(split["stratify_keys"], list):
        raise TypeError("split.stratify_keys must be a list.")

    model = config["model"]
    for key in ("modality_hidden_dims", "shared_hidden_dims", "decoder_hidden_dims"):
        if not isinstance(model[key], list) or any(int(x) <= 0 for x in model[key]):
            raise ValueError(f"model.{key} must be a list of positive integers.")
    if not model["modality_hidden_dims"] or not model["decoder_hidden_dims"]:
        raise ValueError("model.modality_hidden_dims and model.decoder_hidden_dims cannot be empty.")
    adversary = model["batch_adversary"]
    if not isinstance(adversary["hidden_dims"], list) or any(int(x) <= 0 for x in adversary["hidden_dims"]):
        raise ValueError("model.batch_adversary.hidden_dims must contain positive integers.")
    if adversary["gradient_reversal_scale"] < 0:
        raise ValueError("model.batch_adversary.gradient_reversal_scale must be nonnegative.")
    if model["latent_dim"] <= 0 or not 0 <= model["dropout"] < 1:
        raise ValueError("Invalid latent dimension or dropout.")
    _require_choice(model["activation"], {"relu", "gelu", "silu"}, "model.activation")
    _require_choice(model["normalization"], {"none", "layer", "batch"}, "model.normalization")

    loss = config["loss"]
    _require_choice(loss["rna_likelihood"], {"negative_binomial", "poisson", "mse"}, "loss.rna_likelihood")
    _require_choice(loss["atac_likelihood"], {"bernoulli", "mse"}, "loss.atac_likelihood")
    for key in (
        "alignment_weight",
        "sigreg_weight",
        "rna_reconstruction_weight",
        "atac_reconstruction_weight",
        "batch_adversary_weight",
    ):
        if loss[key] < 0:
            raise ValueError(f"loss.{key} must be nonnegative.")
    sigreg = loss["sigreg"]
    if sigreg["num_slices"] <= 0 or sigreg["num_knots"] < 2 or sigreg["t_max"] <= 0:
        raise ValueError("Invalid SIGReg quadrature settings.")

    training = config["training"]
    if training["epochs"] <= 0 or training["batch_size"] <= 0 or training["num_workers"] < 0:
        raise ValueError("Invalid training epochs, batch size, or worker count.")
    if training["num_threads"] <= 0:
        raise ValueError("training.num_threads must be positive.")
    if training["learning_rate"] <= 0 or training["weight_decay"] < 0:
        raise ValueError("Invalid learning rate or weight decay.")
    _require_choice(training["optimizer"], {"adam", "adamw"}, "training.optimizer")

    checkpoint = config["checkpoint"]
    if not checkpoint["filename"]:
        raise ValueError("checkpoint.filename cannot be empty.")
    if checkpoint["resume_if_exists"] and checkpoint["overwrite"]:
        raise ValueError("checkpoint.resume_if_exists and checkpoint.overwrite cannot both be true.")


@dataclass(frozen=True)
class Config:
    """Resolved configuration plus the directory of the source JSON file."""

    values: dict[str, Any]
    base_directory: Path

    def __getitem__(self, key: str) -> Any:
        return self.values[key]

    def resolve_path(self, value: str | None) -> Path | None:
        if value is None:
            return None
        path = Path(value).expanduser()
        return path.resolve() if path.is_absolute() else (self.base_directory / path).resolve()

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.values)

    def fingerprint(self) -> str:
        payload = json.dumps(self.values, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def compatibility_fingerprint(self) -> str:
        """Fingerprint only settings that determine data processing and model structure."""

        relevant = {key: self.values[key] for key in ("preprocessing", "model", "loss")}
        payload = json.dumps(relevant, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def save_resolved(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.values, indent=2, sort_keys=True), encoding="utf-8")


def load_config(path: str | Path) -> Config:
    """Load JSON, reject unknown keys, apply defaults, and validate all values."""

    source = Path(path).expanduser().resolve()
    supplied = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(supplied, Mapping):
        raise TypeError("The configuration root must be a JSON object.")
    resolved = _merge_strict(DEFAULT_CONFIG, supplied)
    _validate(resolved)
    return Config(values=resolved, base_directory=source.parent)

