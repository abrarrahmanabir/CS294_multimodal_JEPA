"""Reusable network building blocks."""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import nn


def activation(name: str) -> nn.Module:
    return {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}[name]()


class SafeBatchNorm1d(nn.BatchNorm1d):
    """Use stored statistics for a singleton training batch instead of failing."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.training and inputs.shape[0] == 1:
            return functional.batch_norm(
                inputs, self.running_mean, self.running_var, self.weight, self.bias, False, 0.0, self.eps
            )
        return super().forward(inputs)


def normalization(name: str, width: int) -> nn.Module:
    if name == "layer":
        return nn.LayerNorm(width)
    if name == "batch":
        return SafeBatchNorm1d(width)
    return nn.Identity()


class MLP(nn.Module):
    """Configurable MLP whose final layer can remain linear."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        *,
        activation_name: str,
        normalization_name: str,
        dropout: float,
        activate_final: bool = True,
    ) -> None:
        super().__init__()
        widths = [input_dim, *hidden_dims]
        layers: list[nn.Module] = []
        for index, (left, right) in enumerate(zip(widths[:-1], widths[1:])):
            is_final = index == len(widths) - 2
            layers.append(nn.Linear(left, right))
            if activate_final or not is_final:
                layers.extend(
                    [normalization(normalization_name, right), activation(activation_name), nn.Dropout(dropout)]
                )
        self.network = nn.Sequential(*layers)
        self.output_dim = widths[-1]

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


class _ReverseGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx: object, inputs: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = scale
        return inputs.view_as(inputs)

    @staticmethod
    def backward(ctx: object, gradient: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.scale * gradient, None


def reverse_gradient(inputs: torch.Tensor, scale: float) -> torch.Tensor:
    return _ReverseGradient.apply(inputs, float(scale))
