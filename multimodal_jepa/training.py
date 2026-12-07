"""Deterministic optimization loop with validation-based early stopping."""

from __future__ import annotations

from typing import Any

import torch

from .data.containers import PreparedData
from .data.dataset import make_dataloader
from .losses import compute_loss


def _move(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    config: dict[str, Any],
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: Any,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals: dict[str, float] = {}
    cells = 0
    for cpu_batch in loader:
        batch = _move(cpu_batch, device)
        batch_cells = int(batch["indices"].shape[0])
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=device.type,
                enabled=bool(config["training"]["mixed_precision"] and device.type == "cuda"),
            ):
                outputs = model(batch)
                loss, components = compute_loss(model, batch, outputs, config)
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                clip = float(config["training"]["gradient_clip_norm"])
                if clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)
                scaler.step(optimizer)
                scaler.update()
        for name, value in components.items():
            totals[name] = totals.get(name, 0.0) + float(value.detach().cpu()) * batch_cells
        cells += batch_cells
    if cells == 0:
        raise RuntimeError("A data split produced no minibatches. Adjust split fractions, batch size, or drop_last.")
    return {name: value / cells for name, value in totals.items()}


def train_model(
    model: torch.nn.Module,
    data: PreparedData,
    config: dict[str, Any],
    device: torch.device,
) -> tuple[list[dict[str, float]], int]:
    training_cfg = config["training"]
    seed = int(training_cfg["seed"])
    train_loader = make_dataloader(data, data.splits.train, training_cfg, shuffle=True, seed=seed)
    validation_loader = make_dataloader(data, data.splits.validation, training_cfg, shuffle=False, seed=seed + 1)
    optimizer_class = torch.optim.AdamW if training_cfg["optimizer"] == "adamw" else torch.optim.Adam
    optimizer = optimizer_class(
        model.parameters(), lr=float(training_cfg["learning_rate"]), weight_decay=float(training_cfg["weight_decay"])
    )
    scaler_enabled = bool(training_cfg["mixed_precision"] and device.type == "cuda")
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)
    model.to(device)
    history: list[dict[str, float]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_validation = float("inf")
    best_epoch = -1
    stale_epochs = 0
    early = training_cfg["early_stopping"]
    for epoch in range(int(training_cfg["epochs"])):
        train_metrics = _epoch(model, train_loader, config, device, optimizer, scaler)
        with torch.no_grad():
            validation_metrics = _epoch(model, validation_loader, config, device, None, scaler)
        row = {"epoch": float(epoch + 1)}
        row.update({f"train_{key}": value for key, value in train_metrics.items()})
        row.update({f"validation_{key}": value for key, value in validation_metrics.items()})
        history.append(row)
        score = validation_metrics["total"]
        if score < best_validation - float(early["min_delta"]):
            best_validation = score
            best_epoch = epoch + 1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
        if early["enabled"] and stale_epochs >= int(early["patience"]):
            break
    if best_state is None:
        raise RuntimeError("Training did not produce a finite validation checkpoint.")
    model.load_state_dict(best_state)
    return history, best_epoch
