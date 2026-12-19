"""Residual wrappers for the Stage-A low-rank bottleneck attribution experiment.

Native(z) stays a full 1024-dimensional linear readout.  Each experimental head
predicts only a residual on top of it, through a zero-initialized scalar gate.
The Native branch is trained once per seed and frozen for all residual heads.
"""
from __future__ import annotations

import torch
from torch import nn


class ResidualModel(nn.Module):
    def __init__(self, native: nn.Module, head: nn.Module, gate_init: float = 0.0,
                 freeze_native: bool = True):
        super().__init__()
        self.native = native
        if freeze_native:
            for p in self.native.parameters():
                p.requires_grad_(False)
        self.head = head
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.native(z) + self.gate * self.head(z)


def shared_projection_state(d: int, n_inputs: int, seed: int) -> dict:
    """Return a projection state shared by all residual heads for this seed."""
    torch.manual_seed(seed)
    proj = nn.Linear(d, n_inputs)
    nn.init.xavier_normal_(proj.weight)
    nn.init.zeros_(proj.bias)
    return proj.state_dict()
