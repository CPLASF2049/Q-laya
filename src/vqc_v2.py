"""SIR-VQC v2 blocks: fixed measurement rotation and symmetric depth-1 IsingZZ."""
from __future__ import annotations

import math

import pennylane as qml
import torch
from torch import nn


class SIRVQCv2Block(nn.Module):
    """SIR-VQC v2 block with complete RX->RY measurement-basis rotation.

    The block is a depth-1-parallel IsingZZ circuit with per-qubit RY/RZ
    data re-uploading.  ``zscore`` expects the caller to standardize inputs on
    the training split; ``rmsnorm`` normalizes each feature row internally.
    """

    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 2,
        use_iqp: bool = True,
        input_norm: str = "zscore",
        use_meas_rot: bool = True,
    ):
        super().__init__()
        if n_qubits % 2 != 0:
            raise ValueError("n_qubits must be even")
        if input_norm not in ("zscore", "rmsnorm"):
            raise ValueError("input_norm must be 'zscore' or 'rmsnorm'")
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.use_iqp = use_iqp
        self.input_norm = input_norm
        self.use_meas_rot = use_meas_rot
        n_pairs = n_qubits // 2
        n_obs = n_qubits + n_qubits * (n_qubits - 1) // 2
        self.n_obs = n_obs

        # Single-qubit affine data re-uploading for each layer.
        self.ry_w = nn.Parameter(torch.randn(n_layers, n_qubits) * 0.5 + 0.5)
        self.ry_b = nn.Parameter(torch.randn(n_layers, n_qubits) * 0.2)
        self.rz_w = nn.Parameter(torch.randn(n_layers, n_qubits) * 0.5)
        self.rz_b = nn.Parameter(torch.randn(n_layers, n_qubits) * 0.1)

        # Parallel depth-1 entanglement layer; near-zero initialization.
        self.rzz_b = nn.Parameter(torch.randn(n_layers, n_pairs) * 0.05)
        if use_iqp:
            self.rzz_w = nn.Parameter(torch.randn(n_layers, n_pairs) * 0.05)
        else:
            self.register_buffer("rzz_w", torch.zeros(n_layers, n_pairs))

        # Complete, non-redundant single-qubit measurement rotation:
        # IsingZZ -> (layer RZ) -> RX(meas_rx) -> RY(meas_ry).
        if use_meas_rot:
            self.meas_rx = nn.Parameter(
                torch.full((n_qubits,), math.pi / 4) + torch.randn(n_qubits) * 0.1
            )
            self.meas_ry = nn.Parameter(
                torch.full((n_qubits,), math.pi / 4) + torch.randn(n_qubits) * 0.1
            )
        else:
            self.register_buffer("meas_rx", torch.zeros(n_qubits))
            self.register_buffer("meas_ry", torch.zeros(n_qubits))

        # Input and output scales.  These should have weight_decay=0 in the
        # optimizer along with the measurement rotations.
        self.in_scale = nn.Parameter(torch.ones(n_qubits))
        self.readout = nn.Linear(n_obs, 1, bias=False)
        nn.init.normal_(self.readout.weight, std=1.0 / math.sqrt(n_obs))
        self.logit_scale = nn.Parameter(torch.tensor(1.0))

        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def qnode(
            x: torch.Tensor,
            ry_w: torch.Tensor,
            ry_b: torch.Tensor,
            rz_w: torch.Tensor,
            rz_b: torch.Tensor,
            rzz_w: torch.Tensor,
            rzz_b: torch.Tensor,
            meas_rx: torch.Tensor,
            meas_ry: torch.Tensor,
        ) -> torch.Tensor:
            for layer in range(n_layers):
                for qubit in range(n_qubits):
                    qml.RY(ry_w[layer, qubit] * x[..., qubit] + ry_b[layer, qubit], wires=qubit)
                    qml.RZ(rz_w[layer, qubit] * x[..., qubit] + rz_b[layer, qubit], wires=qubit)
                if layer % 2 == 0:
                    pairs = [(q, q + 1) for q in range(0, n_qubits, 2)]
                else:
                    pairs = [(q, (q + 1) % n_qubits) for q in range(1, n_qubits, 2)]
                for e, (a, b) in enumerate(pairs):
                    angle = rzz_w[layer, e] * (x[..., a] * x[..., b]) + rzz_b[layer, e]
                    qml.IsingZZ(angle, wires=[a, b])
            for qubit in range(n_qubits):
                qml.RX(meas_rx[qubit], wires=qubit)
                qml.RY(meas_ry[qubit], wires=qubit)
            z = [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]
            zz = [
                qml.expval(qml.PauliZ(q) @ qml.PauliZ(r))
                for q in range(n_qubits)
                for r in range(q + 1, n_qubits)
            ]
            return z + zz

        self.qnode = qnode

    def no_weight_decay_params(self) -> list[nn.Parameter]:
        """Parameters that must not be pulled toward zero by weight decay."""
        names = {"meas_rx", "meas_ry", "in_scale", "logit_scale"}
        return [p for n, p in self.named_parameters() if n in names]

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        # v: [N, n_qubits].  In zscore mode the caller is responsible for
        # fitting mean/std on the training split and applying them here.
        if self.input_norm == "rmsnorm":
            v = v / (v.pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()
        x = torch.arctan(self.in_scale * v)
        raw = self.qnode(
            x,
            self.ry_w,
            self.ry_b,
            self.rz_w,
            self.rz_b,
            self.rzz_w,
            self.rzz_b,
            self.meas_rx,
            self.meas_ry,
        )
        obs = torch.stack(raw, dim=-1).to(v.dtype)
        return self.logit_scale * self.readout(obs).squeeze(-1)
