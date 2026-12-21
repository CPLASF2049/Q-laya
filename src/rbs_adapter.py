"""Quantum-RBS pre-logit representation adapters.

The RBS layer is a product of single-excitation beam-splitter (Givens) gates.
On the d-dimensional single-excitation subspace each gate is an exact 2x2
rotation, so the whole circuit is strictly orthogonal (SO(d) up to the gate
order) with O(d log d) angles for a butterfly or d(d-1)/2 for a pyramid.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _butterfly_gates(d: int):
    if d & (d - 1):
        raise ValueError(f"butterfly RBS requires a power-of-two d, got {d}")
    gates = []
    stride = 1
    while stride < d:
        for start in range(0, d, 2 * stride):
            for k in range(stride):
                gates.append((start + k, start + k + stride))
        stride *= 2
    return gates


def _pyramid_gates(d: int):
    return [(i, j) for i in range(d - 1) for j in range(i + 1, d)]


class RBSCircuit(nn.Module):
    """Single-excitation Givens/beam-splitter circuit on d basis states."""

    def __init__(self, d: int, kind: str = "butterfly"):
        super().__init__()
        self.d = int(d)
        if kind == "butterfly":
            self.gates = _butterfly_gates(self.d)
        elif kind == "pyramid":
            self.gates = _pyramid_gates(self.d)
        else:
            raise ValueError(f"unknown RBS topology: {kind}")
        self.kind = kind
        self.theta = nn.Parameter(torch.zeros(len(self.gates), dtype=torch.float32))

    @torch.no_grad()
    def orthogonality_error(self) -> float:
        w = self.matrix().detach()
        return float((w.transpose(0, 1) @ w - torch.eye(self.d, device=w.device)).abs().max())

    @torch.no_grad()
    def angle_std(self) -> float:
        return float(self.theta.detach().std()) if self.theta.numel() > 1 else float(self.theta.detach().abs())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for g, (i, j) in enumerate(self.gates):
            c = torch.cos(self.theta[g]).to(x.dtype)
            s = torch.sin(self.theta[g]).to(x.dtype)
            xi = x[..., i]
            xj = x[..., j]
            ni = c * xi - s * xj
            nj = s * xi + c * xj
            x = torch.cat([x[..., :i], ni.unsqueeze(-1), x[..., i + 1:j],
                           nj.unsqueeze(-1), x[..., j + 1:]], dim=-1)
        return x

    def matrix(self) -> torch.Tensor:
        eye = torch.eye(self.d, device=self.theta.device, dtype=self.theta.dtype)
        return self.forward(eye)


class RBSAdapter(nn.Module):
    def __init__(self, d_model: int, d: int = 16, kind: str = "butterfly",
                 alpha_init: float = 0.1):
        super().__init__()
        self.down = nn.Linear(d_model, d, bias=False)
        self.rbs = RBSCircuit(d, kind)
        self.up = nn.Linear(d, d_model, bias=False)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, x):
        return x + self.alpha * self.up(self.rbs(self.down(x)))


class ClassicalAdapter(nn.Module):
    """Parameter-matched-down/up classical control with an unconstrained d x d middle."""

    def __init__(self, d_model: int, d: int = 16, alpha_init: float = 0.1):
        super().__init__()
        self.down = nn.Linear(d_model, d, bias=False)
        self.mid = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, d_model, bias=False)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, x):
        return x + self.alpha * self.up(self.mid(self.down(x)))


class CrossQuestionRBSAdapter(nn.Module):
    """RBS mixing the five question tokens of a case (option-wise)."""

    def __init__(self, d: int = 5, alpha_init: float = 0.1):
        super().__init__()
        self.d = int(d)
        self.rbs = RBSCircuit(self.d, "pyramid")
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, x):
        b, k, dm = x.shape
        if b % self.d:
            raise ValueError(f"cross-question RBS requires batch multiple of {self.d}, got {b}")
        cases = b // self.d
        x5 = x.view(cases, self.d, k, dm)
        w = self.rbs.matrix().to(x.dtype)
        y = torch.einsum("ij,cjkd->cikd", w, x5).reshape(b, k, dm)
        return x + self.alpha * y


class CrossQuestionClassicalAdapter(nn.Module):
    """Classical control for the cross-question RBS: unconstrained 5x5 mixing."""

    def __init__(self, d: int = 5, alpha_init: float = 0.1):
        super().__init__()
        self.d = int(d)
        self.mix = nn.Parameter(torch.eye(self.d))
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, x):
        b, k, dm = x.shape
        if b % self.d:
            raise ValueError(f"cross-question adapter requires batch multiple of {self.d}, got {b}")
        cases = b // self.d
        x5 = x.view(cases, self.d, k, dm)
        y = torch.einsum("ij,cjkd->cikd", self.mix.to(x.dtype), x5).reshape(b, k, dm)
        return x + self.alpha * y


class AdapterScorer(nn.Module):
    """Insert a pre-logit representation adapter before the native scorer."""

    def __init__(self, old_scorer: nn.Sequential, adapter: nn.Module):
        super().__init__()
        self.ln = old_scorer[0]
        self.trunk = old_scorer[1]
        self.gelu = old_scorer[2]
        self.native = old_scorer[3]
        self.adapter = adapter
        self.last_joint_probs = None

    def forward(self, markers):
        x = self.adapter(markers)
        h = self.gelu(self.trunk(self.ln(x)))
        return self.native(h).squeeze(-1)


def adapter_stats(model) -> dict:
    adapter = getattr(getattr(model, "scorer", None), "adapter", None)
    if adapter is None:
        return {}
    out = {"alpha": round(float(adapter.alpha.detach().cpu()), 6)}
    if hasattr(adapter, "rbs"):
        out["rbs_kind"] = adapter.rbs.kind
        out["rbs_d"] = adapter.rbs.d
        out["rbs_gates"] = len(adapter.rbs.gates)
        out["rbs_angle_std"] = round(float(adapter.rbs.angle_std()), 6)
        out["rbs_orthogonality_error"] = float(adapter.rbs.orthogonality_error())
    if hasattr(adapter, "mid"):
        out["mid"] = "unconstrained_linear"
    if hasattr(adapter, "mix"):
        out["mid"] = "unconstrained_5x5"
    return out


def count_params(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def freeze_encoder(model, mode: str = "all") -> None:
    for p in model.encoder.parameters():
        p.requires_grad = False
    if mode == "last2":
        for layer in model.encoder.layers[-2:]:
            for p in layer.parameters():
                p.requires_grad = True
        if hasattr(model.encoder, "final_norm"):
            for p in model.encoder.final_norm.parameters():
                p.requires_grad = True
    elif mode not in ("all", "none"):
        raise ValueError(f"unknown encoder freeze mode: {mode}")
