"""Reconstruction, alignment, SIGReg, and batch-confusion objectives."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as functional


def sigreg_loss(
    latent: torch.Tensor,
    *,
    num_slices: int,
    num_knots: int,
    t_max: float,
    minimum_samples: int,
) -> torch.Tensor:
    """Sliced Gaussian regularization using empirical characteristic functions."""

    n_samples, latent_dim = latent.shape
    if n_samples < minimum_samples:
        return latent.sum() * 0.0
    directions = torch.randn(latent_dim, num_slices, device=latent.device, dtype=latent.dtype)
    directions = functional.normalize(directions, dim=0)
    projections = latent @ directions
    knots = torch.linspace(0.0, float(t_max), num_knots, device=latent.device, dtype=latent.dtype)
    arguments = projections.unsqueeze(-1) * knots
    empirical_real = torch.cos(arguments).mean(dim=0)
    empirical_imag = torch.sin(arguments).mean(dim=0)
    gaussian_real = torch.exp(-0.5 * knots.square()).unsqueeze(0)
    squared_error = (empirical_real - gaussian_real).square() + empirical_imag.square()
    spacing = float(t_max) / float(num_knots - 1)
    weights = torch.exp(-0.5 * knots.square()) * spacing
    weights = weights.clone()
    weights[[0, -1]] *= 0.5
    return n_samples * (squared_error * weights.unsqueeze(0)).sum(dim=1).mean()


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    selected = values[mask]
    return selected.mean() if selected.numel() else values.sum() * 0.0


def negative_binomial_nll(counts: torch.Tensor, logits: torch.Tensor, log_dispersion: torch.Tensor) -> torch.Tensor:
    library = counts.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = torch.softmax(logits, dim=1) * library
    dispersion = functional.softplus(log_dispersion).unsqueeze(0).clamp_min(1e-4)
    log_probability = (
        torch.lgamma(counts + dispersion)
        - torch.lgamma(dispersion)
        - torch.lgamma(counts + 1.0)
        + dispersion * (torch.log(dispersion) - torch.log(dispersion + mean))
        + counts * (torch.log(mean.clamp_min(1e-8)) - torch.log(dispersion + mean))
    )
    return -log_probability.mean(dim=1)


def compute_loss(
    model: Any,
    batch: dict[str, torch.Tensor],
    outputs: dict[str, torch.Tensor | None],
    config: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    loss_cfg = config["loss"]
    rna_mask = batch["rna_observed"]
    atac_mask = batch["atac_observed"]
    paired = rna_mask & atac_mask
    z_rna = outputs["z_rna"]
    z_atac = outputs["z_atac"]
    assert z_rna is not None and z_atac is not None

    if loss_cfg["rna_likelihood"] == "negative_binomial":
        rna_per_cell = negative_binomial_nll(batch["rna_target"], outputs["rna_output"], model.rna_log_dispersion)
    elif loss_cfg["rna_likelihood"] == "poisson":
        rna_per_cell = functional.poisson_nll_loss(
            outputs["rna_output"], batch["rna_target"], log_input=True, full=False, reduction="none"
        ).mean(dim=1)
    else:
        rna_per_cell = functional.mse_loss(outputs["rna_output"], batch["rna_input"], reduction="none").mean(dim=1)
    rna_reconstruction = _masked_mean(rna_per_cell, rna_mask)

    if loss_cfg["atac_likelihood"] == "bernoulli":
        atac_per_cell = functional.binary_cross_entropy_with_logits(
            outputs["atac_logits"], batch["atac_target"], reduction="none"
        ).mean(dim=1)
    else:
        atac_per_cell = functional.mse_loss(outputs["atac_logits"], batch["atac_input"], reduction="none").mean(dim=1)
    atac_reconstruction = _masked_mean(atac_per_cell, atac_mask)
    alignment = _masked_mean((z_rna - z_atac).square().mean(dim=1), paired)

    sigreg_cfg = loss_cfg["sigreg"]
    if sigreg_cfg["enabled"]:
        rna_sigreg = sigreg_loss(z_rna[rna_mask], **{k: sigreg_cfg[k] for k in ("num_slices", "num_knots", "t_max", "minimum_samples")})
        atac_sigreg = sigreg_loss(z_atac[atac_mask], **{k: sigreg_cfg[k] for k in ("num_slices", "num_knots", "t_max", "minimum_samples")})
        sigreg = 0.5 * (rna_sigreg + atac_sigreg)
    else:
        sigreg = z_rna.sum() * 0.0

    batch_logits = outputs["batch_logits"]
    batch_adversary = (
        functional.cross_entropy(batch_logits, batch["batch"])
        if batch_logits is not None
        else z_rna.sum() * 0.0
    )
    components = {
        "rna_reconstruction": rna_reconstruction,
        "atac_reconstruction": atac_reconstruction,
        "alignment": alignment,
        "sigreg": sigreg,
        "batch_adversary": batch_adversary,
    }
    total = (
        loss_cfg["rna_reconstruction_weight"] * rna_reconstruction
        + loss_cfg["atac_reconstruction_weight"] * atac_reconstruction
        + loss_cfg["alignment_weight"] * alignment
        + loss_cfg["sigreg_weight"] * sigreg
        + loss_cfg["batch_adversary_weight"] * batch_adversary
    )
    components["total"] = total
    return total, components
