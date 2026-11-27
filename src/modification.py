"""
The modification map of the paper:

    bar_f_n(u) = (P_+(f_n(u)) - f_n(u)) * chi(u_n) + f_n(u)

where P_+(x) = max(0, x) and chi : R -> [0, 1] is a (smooth) transition
function that equals 1 near u_n = 0 and 0 away from it.

Equivalently:
    bar_f_n(u) = P_+(f_n(u)) + (1 - chi(u_n)) * P_-(f_n(u))

so near u_n = 0 only the positive part of f_n is kept (enforcing
quasipositivity), while away from u_n = 0 the original f_n is returned
unchanged.

Implemented in pure PyTorch -- autograd through both chi and f_theta.
"""

from __future__ import annotations

import torch
from torch import nn


def modify(
    f_theta: nn.Module,
    chi: nn.Module,
    u: torch.Tensor,
) -> torch.Tensor:
    """Apply the modification map.

    u : tensor of shape (..., N).  Last axis is the species.
    Returns bar_f(u) with the same shape.
    """
    f = f_theta(u)  # (..., N)
    f_plus = torch.relu(f)  # P_+(f)
    chi_vals = chi(u)  # (..., N) -- chi applied componentwise to u
    return (f_plus - f) * chi_vals + f


class ModifiedReaction(nn.Module):
    """A small wrapper that exposes bar_f as a torch Module.

    Useful when we want a single ``nn.Module`` to plug into the loss; it also
    centralises the place where ``chi`` is rebuilt when ``eps`` is updated by
    the scheduler.
    """

    def __init__(self, f_theta: nn.Module, chi: nn.Module, enabled: bool = True):
        super().__init__()
        self.f_theta = f_theta
        self.chi = chi
        self.enabled = enabled  # if False, returns plain f_theta (unconstrained baseline)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return self.f_theta(u)
        return modify(self.f_theta, self.chi, u)

    def set_chi(self, chi: nn.Module) -> None:
        self.chi = chi
