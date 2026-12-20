"""Permutation-equivariant PE-QSet residual head over option sets."""
from __future__ import annotations

import math

import pennylane as qml
import torch
import torch.nn.functional as F
from torch import nn


class PEQSetResidualHead(nn.Module):
    """2 context qubits + max_k padded option qubits.

    Option parameters are shared.  Padding options are decoupled by masking all
    option gates and interaction angles to zero, so the active-option outputs
    are strictly permutation-equivariant and independent of padded values.
    """

    def __init__(self, n_ctx: int = 2, max_k: int = 5, n_layers: int = 2):
        super().__init__()
        if max_k < 2:
            raise ValueError("max_k must be at least 2")
        self.n_ctx = n_ctx
        self.max_k = max_k
        self.n_layers = n_layers
        n_total = n_ctx + max_k

        # Context parameters.
        self.ctx_ry_w = nn.Parameter(torch.randn(n_layers, n_ctx) * 0.3 + 0.5)
        self.ctx_ry_b = nn.Parameter(torch.randn(n_layers, n_ctx) * 0.1)
        # Option shared parameters over the two residual features
        # [native_logit, orthogonal_delta].
        self.opt_ry_w = nn.Parameter(torch.randn(n_layers) * 0.3 + 0.5)
        self.opt_ry_b = nn.Parameter(torch.randn(n_layers) * 0.1)
        self.opt_rz_w = nn.Parameter(torch.randn(n_layers) * 0.3 + 0.5)
        self.opt_rz_b = nn.Parameter(torch.randn(n_layers) * 0.1)
        # Shared interaction strengths.
        self.j_ctx = nn.Parameter(torch.randn(n_layers, n_ctx) * 0.05)
        self.j_opt = nn.Parameter(torch.randn(n_layers) * 0.05)
        # Shared measurement-basis rotation for option qubits.
        self.meas_rx = nn.Parameter(torch.full((1,), math.pi / 4))
        self.meas_ry = nn.Parameter(torch.full((1,), math.pi / 4))
        # Permutation-equivariant readout weights.
        self.w_z = nn.Parameter(torch.tensor(0.2))
        self.w_ctx = nn.Parameter(torch.randn(n_ctx) * 0.1)
        self.w_pair = nn.Parameter(torch.tensor(0.1))

        dev = qml.device("default.qubit", wires=n_total)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def qnode(
            ctx_x: torch.Tensor,
            opt_u0: torch.Tensor,
            opt_u1: torch.Tensor,
            mask: torch.Tensor,
            ctx_ry_w: torch.Tensor,
            ctx_ry_b: torch.Tensor,
            opt_ry_w: torch.Tensor,
            opt_ry_b: torch.Tensor,
            opt_rz_w: torch.Tensor,
            opt_rz_b: torch.Tensor,
            j_ctx: torch.Tensor,
            j_opt: torch.Tensor,
            meas_rx: torch.Tensor,
            meas_ry: torch.Tensor,
        ) -> torch.Tensor:
            for layer in range(n_layers):
                for c in range(n_ctx):
                    qml.RY(ctx_ry_w[layer, c] * ctx_x[..., c] + ctx_ry_b[layer, c], wires=c)
                for i in range(max_k):
                    wire = n_ctx + i
                    active = mask[..., i]
                    qml.RY(active * (opt_ry_w[layer] * opt_u0[..., i] + opt_ry_b[layer]), wires=wire)
                    qml.RZ(active * (opt_rz_w[layer] * opt_u1[..., i] + opt_rz_b[layer]), wires=wire)
                # Context-option interaction; padding angles are exactly zero.
                for c in range(n_ctx):
                    for i in range(max_k):
                        qml.IsingZZ(mask[..., i] * j_ctx[layer, c], wires=[c, n_ctx + i])
                # All-to-all option competition; IsingZZ gates commute.
                for i in range(max_k):
                    for j in range(i + 1, max_k):
                        qml.IsingZZ(
                            mask[..., i] * mask[..., j] * j_opt[layer],
                            wires=[n_ctx + i, n_ctx + j],
                        )
            for i in range(max_k):
                wire = n_ctx + i
                qml.RX(meas_rx[0], wires=wire)
                qml.RY(meas_ry[0], wires=wire)
            z_opt = [qml.expval(qml.PauliZ(n_ctx + i)) for i in range(max_k)]
            zz_ctx = [
                qml.expval(qml.PauliZ(c) @ qml.PauliZ(n_ctx + i))
                for i in range(max_k)
                for c in range(n_ctx)
            ]
            zz_pair = [
                qml.expval(qml.PauliZ(n_ctx + i) @ qml.PauliZ(n_ctx + j))
                for i in range(max_k)
                for j in range(max_k)
                if i != j
            ]
            return z_opt + zz_ctx + zz_pair

        self.qnode = qnode

    def forward(
        self,
        ctx_x: torch.Tensor,
        opt_u0: torch.Tensor,
        opt_u1: torch.Tensor,
        mask: torch.Tensor | None = None,
        marker_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return [B, K_orig] option residual logits (padding entries zero)."""
        if mask is None:
            mask = marker_mask
        if mask is None:
            raise ValueError("mask or marker_mask is required")
        if opt_u0.size(-1) > self.max_k or opt_u1.size(-1) > self.max_k:
            raise ValueError("option width exceeds max_k")
        if opt_u0.size(-1) != opt_u1.size(-1) or mask.size(-1) != opt_u0.size(-1):
            raise ValueError("opt_u0, opt_u1 and mask must share the option dimension")

        k_orig = opt_u0.size(-1)
        m_bool = mask.bool()
        if k_orig < self.max_k:
            pad = self.max_k - k_orig
            opt_u0 = F.pad(opt_u0, (0, pad))
            opt_u1 = F.pad(opt_u1, (0, pad))
            m_bool = F.pad(m_bool, (0, pad))
        m = m_bool.to(ctx_x.dtype)

        ctx_a = torch.arctan(ctx_x)
        u0_a = torch.arctan(opt_u0)
        u1_a = torch.arctan(opt_u1)
        raw_list = self.qnode(
            ctx_a,
            u0_a,
            u1_a,
            m,
            self.ctx_ry_w,
            self.ctx_ry_b,
            self.opt_ry_w,
            self.opt_ry_b,
            self.opt_rz_w,
            self.opt_rz_b,
            self.j_ctx,
            self.j_opt,
            self.meas_rx,
            self.meas_ry,
        )
        raw = torch.stack(raw_list, dim=-1).to(ctx_x.dtype)

        batch = ctx_x.size(0)
        k = self.max_k
        z_opt = raw[:, :k]
        zz_ctx = raw[:, k : k + k * self.n_ctx].view(batch, k, self.n_ctx)
        zz_pair = raw[:, k + k * self.n_ctx :].view(batch, k, k - 1)

        k_active = m.sum(dim=-1, keepdim=True).clamp(min=2.0) - 1.0
        eye = torch.eye(k, device=m.device, dtype=torch.bool)
        valid_pair = m_bool.unsqueeze(1).expand(batch, k, k)[~eye.unsqueeze(0).expand(batch, -1, -1)]
        m_other = valid_pair.view(batch, k, k - 1)
        pair_mean = (zz_pair * m_other.to(m.dtype)).sum(dim=-1) / k_active

        delta = (
            self.w_z * z_opt
            + (zz_ctx * self.w_ctx).sum(dim=-1)
            + self.w_pair * pair_mean
        )
        return (delta * m)[:, :k_orig]

    def forward_marker_mask(
        self, ctx_x: torch.Tensor, opt_u0: torch.Tensor, opt_u1: torch.Tensor,
        marker_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Laya ``marker_mask``-named entry point; padding is decoupled."""
        return self.forward(ctx_x, opt_u0, opt_u1, marker_mask=marker_mask)

    def no_weight_decay_params(self) -> list[nn.Parameter]:
        names = {"meas_rx", "meas_ry"}
        return [p for n, p in self.named_parameters() if n in names]
