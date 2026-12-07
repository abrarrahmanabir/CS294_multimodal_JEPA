"""Dataset-independent RNA/ATAC joint-embedding predictive architecture."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .components import MLP, reverse_gradient


class MultimodalJEPA(nn.Module):
    """Two modality encoders, a shared latent space, and modality-specific output heads.

    Paired cells are aligned directly in the shared latent space. There is deliberately no
    EMA teacher, stop-gradient branch, or feature-masking objective in this implementation.
    """

    def __init__(self, n_rna: int, n_atac: int, n_batches: int, config: dict[str, Any]) -> None:
        super().__init__()
        if n_rna <= 0 or n_atac <= 0 or n_batches <= 0:
            raise ValueError("n_rna, n_atac, and n_batches must be positive.")
        model_cfg = config["model"]
        hidden = [int(x) for x in model_cfg["modality_hidden_dims"]]
        shared_hidden = [int(x) for x in model_cfg["shared_hidden_dims"]]
        common = {
            "activation_name": model_cfg["activation"],
            "normalization_name": model_cfg["normalization"],
            "dropout": float(model_cfg["dropout"]),
        }
        self.rna_encoder = MLP(n_rna, hidden, **common)
        self.atac_encoder = MLP(n_atac, hidden, **common)
        shared_dims = [*shared_hidden, int(model_cfg["latent_dim"])]
        self.shared_encoder = MLP(hidden[-1], shared_dims, activate_final=False, **common)

        self.n_rna = int(n_rna)
        self.n_atac = int(n_atac)
        self.n_batches = int(n_batches)
        self.latent_dim = int(model_cfg["latent_dim"])
        self.batch_conditioning = bool(model_cfg["batch_conditioning"] and n_batches > 1)
        if self.batch_conditioning:
            self.batch_embedding = nn.Embedding(n_batches, int(model_cfg["batch_embedding_dim"]))
            decoder_input = self.latent_dim + int(model_cfg["batch_embedding_dim"])
        else:
            self.batch_embedding = None
            decoder_input = self.latent_dim
        decoder_dims = [int(x) for x in model_cfg["decoder_hidden_dims"]]
        self.decoder = MLP(decoder_input, decoder_dims, **common)
        self.rna_head = nn.Linear(decoder_dims[-1], n_rna)
        self.atac_head = nn.Linear(decoder_dims[-1], n_atac)
        self.rna_log_dispersion = nn.Parameter(torch.zeros(n_rna))

        adversary_cfg = model_cfg["batch_adversary"]
        self.use_batch_adversary = bool(adversary_cfg["enabled"] and n_batches > 1)
        self.gradient_reversal_scale = float(adversary_cfg["gradient_reversal_scale"])
        self.batch_adversary = (
            MLP(
                self.latent_dim,
                [*[int(x) for x in adversary_cfg["hidden_dims"]], n_batches],
                activate_final=False,
                **common,
            )
            if self.use_batch_adversary
            else None
        )

    def encode(self, rna_input: torch.Tensor, atac_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.shared_encoder(self.rna_encoder(rna_input)), self.shared_encoder(self.atac_encoder(atac_input))

    @staticmethod
    def combine_latents(
        z_rna: torch.Tensor,
        z_atac: torch.Tensor,
        rna_observed: torch.Tensor,
        atac_observed: torch.Tensor,
    ) -> torch.Tensor:
        rna_weight = rna_observed.to(z_rna.dtype).unsqueeze(1)
        atac_weight = atac_observed.to(z_atac.dtype).unsqueeze(1)
        denominator = rna_weight + atac_weight
        if torch.any(denominator == 0):
            raise ValueError("Every row must contain at least one observed modality.")
        return (z_rna * rna_weight + z_atac * atac_weight) / denominator

    def decode(self, latent: torch.Tensor, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.batch_embedding is not None:
            latent = torch.cat([latent, self.batch_embedding(batch)], dim=1)
        hidden = self.decoder(latent)
        return self.rna_head(hidden), self.atac_head(hidden)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor | None]:
        z_rna, z_atac = self.encode(batch["rna_input"], batch["atac_input"])
        joint = self.combine_latents(z_rna, z_atac, batch["rna_observed"], batch["atac_observed"])
        rna_output, atac_logits = self.decode(joint, batch["batch"])
        batch_logits = None
        if self.batch_adversary is not None:
            batch_logits = self.batch_adversary(reverse_gradient(joint, self.gradient_reversal_scale))
        return {
            "z_rna": z_rna,
            "z_atac": z_atac,
            "z_joint": joint,
            "rna_output": rna_output,
            "atac_logits": atac_logits,
            "batch_logits": batch_logits,
        }
