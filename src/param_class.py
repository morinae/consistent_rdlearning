"""
Parameterised reaction-term networks f_theta : R^N -> R^N.

Feed-forward networks with one of three activations:
  - "relu" : ReLU (used in all experiments of the paper unless stated otherwise),
  - "tanh" : tanh,
  - "requ" : ReQU, sigma(x) = (relu(x))^2 (cf. Belomestny et al. 2023).

All accept input of shape (..., N) and return output of the same shape.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn


class _ReQU(nn.Module):
    """Rectified quadratic unit: sigma(x) = (max(0, x))^2."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x) ** 2


_ACT = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "requ": _ReQU,
}


class ReactionMLP(nn.Module):
    def __init__(
        self,
        N: int,
        width: int = 64,
        depth: int = 3,
        activation: Literal["tanh", "relu", "requ"] = "relu",
    ):
        super().__init__()
        self.N = N
        self.activation_name = activation
        act = _ACT[activation]

        layers: list[nn.Module] = [nn.Linear(N, width), act()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), act()]
        layers += [nn.Linear(width, N)]
        self.net = nn.Sequential(*layers)

        # Small init so initial f_theta is close to zero -- avoids huge initial
        # PDE residuals and helps optimisation across all activations.
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=0.5)
                m.weight.data.mul_(0.3)
                nn.init.zeros_(m.bias)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.net(u)

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def param_l2(self) -> torch.Tensor:
        return sum((p**2).sum() for p in self.parameters() if p.requires_grad)
