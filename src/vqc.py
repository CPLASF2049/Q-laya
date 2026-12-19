"""SIR-VQC: shared Ising-readout variational quantum circuit for candidate scoring.

The quantum circuit prepares one state per candidate option.  Its full
computational-basis measurement is contracted into all one-body <Z_i> and
two-body <Z_i Z_j> features; a shared linear Ising readout maps those features
to the candidate logit.  The measurement is implemented as one ``qml.probs``
call per forward pass and the 36 (or 10) Ising features are exact linear
contractions of that distribution.
"""
from __future__ import annotations

import math

import torch
from torch import nn


def _entangler_pairs(n_qubits: int, layer: int, n_layers: int, entangle: bool) -> list[tuple[int, int]]:
    if not entangle:
        return []
    if layer == n_layers - 1:
        return [(q, (q + 1) % n_qubits) for q in range(n_qubits)]
    if layer % 2 == 0:
        return [(q, q + 1) for q in range(0, n_qubits - 1, 2)]
    return [(q, (q + 1) % n_qubits) for q in range(1, n_qubits, 2)]


def _ising_matrix(n_qubits: int, include_pairs: bool) -> torch.Tensor:
    """Map a computational-basis probability vector to Z_i / Z_i Z_j features.

    PennyLane's probability index has wire 0 as the most-significant bit
    (verified on the installed version with X(0) -> index 2**(n-1)).
    """
    idx = torch.arange(1 << n_qubits, dtype=torch.long)
    shifts = torch.arange(n_qubits - 1, -1, -1, dtype=torch.long)
    bits = ((idx[:, None] >> shifts[None, :]) & 1).to(torch.float32)
    z = 1.0 - 2.0 * bits
    cols = [z]
    if include_pairs:
        cols.extend([z[:, q:q + 1] * z[:, r:r + 1] for q in range(n_qubits) for r in range(q + 1, n_qubits)])
    return torch.cat(cols, dim=1)


class SIRVQC(nn.Module):
    """Data-reuploading 4/8-qubit VQC with brick-wall + final-ring entanglement.

    Parameters
    ----------
    n_qubits:
        Number of qubits.  The intended primary is 8; 4 is the lightweight variant.
    n_layers:
        Number of data-reuploading layers.  The first ``n_layers - 1`` layers use
        alternating brick-wall CNOTs; the last layer uses a full ring.
    entangle:
        If false, all CNOTs are skipped (mechanism ablation).
    include_pairs:
        If false, only the one-body Z expectations are returned (readout abation).
    freeze_theta:
        If true, the quantum parameters are initialized normally but frozen.
    """

    def __init__(self, n_qubits: int = 8, n_layers: int = 4, entangle: bool = True,
                 include_pairs: bool = True, freeze_theta: bool = False):
        super().__init__()
        import pennylane as qml

        if n_qubits not in (4, 8):
            raise ValueError("n_qubits must be 4 or 8")
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        self.n_qubits = int(n_qubits)
        self.n_layers = int(n_layers)
        self.entangle_enabled = bool(entangle)
        self.include_pairs = bool(include_pairs)
        self.pairs_by_layer = [
            _entangler_pairs(self.n_qubits, layer, self.n_layers, self.entangle_enabled)
            for layer in range(self.n_layers)
        ]

        self.theta = nn.Parameter(torch.randn(self.n_layers, self.n_qubits, 4) * 0.4)
        if freeze_theta:
            self.theta.requires_grad_(False)

        self.register_buffer("ising_matrix", _ising_matrix(self.n_qubits, self.include_pairs), persistent=True)

        dev = qml.device("default.qubit", wires=range(self.n_qubits))
        pairs_by_layer = self.pairs_by_layer

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(x, theta):
            # x: [N, n_qubits]; theta: [n_layers, n_qubits, 4]
            for layer in range(self.n_layers):
                for q in range(self.n_qubits):
                    qml.RY(theta[layer, q, 0] * x[..., q] + theta[layer, q, 1], wires=q)
                    qml.RZ(theta[layer, q, 2] * x[..., q] + theta[layer, q, 3], wires=q)
                for a, b in pairs_by_layer[layer]:
                    qml.CNOT(wires=[a, b])
            return qml.probs(wires=range(self.n_qubits))

        self._circuit = circuit
        self.feature_dim = self.ising_matrix.shape[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # qml.probs returns [N, 2**n].  Contracting with the fixed Ising matrix
        # gives all 1-local and 2-local Z features exactly.
        probs = self._circuit(x, self.theta)
        if probs.ndim == 1:
            probs = probs.unsqueeze(0)
        # PennyLane's default.qubit returns float64 probabilities even for
        # float32 torch inputs.  Cast the classical contraction back to the
        # projection/readout dtype so the rest of the head stays float32.
        dtype = self.theta.dtype
        return probs.to(dtype=dtype) @ self.ising_matrix.to(device=probs.device, dtype=dtype)


class SQDHHead(nn.Module):
    """Post-trunk Stage-A head: shared projection -> SIR-VQC -> Ising readout."""

    def __init__(self, d: int, n_qubits: int = 8, n_layers: int = 4, entangle: bool = True,
                 include_pairs: bool = True, freeze_theta: bool = False,
                 angle_scale: float = math.pi / 2.0):
        super().__init__()
        self.proj = nn.Linear(d, n_qubits)
        nn.init.xavier_normal_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.angle_scale = float(angle_scale)
        self.vqc = SIRVQC(n_qubits, n_layers, entangle, include_pairs, freeze_theta)
        self.readout = nn.Linear(self.vqc.feature_dim, 1, bias=False)
        nn.init.normal_(self.readout.weight, mean=0.0, std=0.1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.angle_scale * torch.tanh(self.proj(z))
        features = self.vqc(x)
        return self.readout(features).squeeze(-1)


class MLPHead(nn.Module):
    """Shared projection plus a small classical MLP on the same angle-mapped input."""

    def __init__(self, d: int, n_inputs: int, hidden1: int, hidden2: int):
        super().__init__()
        self.proj = nn.Linear(d, n_inputs)
        nn.init.xavier_normal_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.angle_scale = math.pi / 2.0
        self.mlp = nn.Sequential(
            nn.Linear(n_inputs, hidden1), nn.GELU(),
            nn.Linear(hidden1, hidden2), nn.GELU(),
            nn.Linear(hidden2, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.angle_scale * torch.tanh(self.proj(z))
        return self.mlp(x).squeeze(-1)


class LinearHead(nn.Module):
    """Shared projection plus a direct linear readout (lower-capacity control)."""

    def __init__(self, d: int, n_inputs: int):
        super().__init__()
        self.proj = nn.Linear(d, n_inputs)
        nn.init.xavier_normal_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.angle_scale = math.pi / 2.0
        self.readout = nn.Linear(n_inputs, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.angle_scale * torch.tanh(self.proj(z))
        return self.readout(x).squeeze(-1)


class FullLinearHead(nn.Module):
    """Full-dimensional linear residual head: no d->8 projection."""

    def __init__(self, d: int):
        super().__init__()
        self.readout = nn.Linear(d, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.readout(z).squeeze(-1)


class FullMLPHead(nn.Module):
    """Full-dimensional MLP residual head: no d->8 projection."""

    def __init__(self, d: int, hidden1: int, hidden2: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d, hidden1), nn.GELU(),
            nn.Linear(hidden1, hidden2), nn.GELU(),
            nn.Linear(hidden2, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.mlp(z).squeeze(-1)


class NativeFinalLinear(nn.Module):
    """Original Laya final scorer layer trained directly on the cached trunk."""

    def __init__(self, d: int):
        super().__init__()
        self.readout = nn.Linear(d, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.readout(z).squeeze(-1)


def build_head(name: str, d: int = 1024) -> nn.Module:
    if name == "native":
        return NativeFinalLinear(d)
    if name == "linear_q8":
        return LinearHead(d, 8)
    if name.startswith("linear_r"):
        return LinearHead(d, int(name[len("linear_r"):]))
    if name.startswith("mlp_r") and name != "mlp_r":
        return MLPHead(d, int(name[len("mlp_r"):]), 11, 5)
    if name == "full_linear":
        return FullLinearHead(d)
    if name == "full_mlp":
        return FullMLPHead(d, 11, 5)
    if name == "mlp_q8":
        return MLPHead(d, 8, 11, 5)
    if name == "mlp_q8_1local":
        # 137 params: match VQC-Q8-1local (128 circuit + 8 readout = 136).
        return MLPHead(d, 8, 9, 5)
    if name == "mlp_q8_l2":
        # 100 params: match VQC-Q8-L2 (64 circuit + 36 readout = 100).
        return MLPHead(d, 8, 7, 4)
    if name == "mlp_q4":
        return MLPHead(d, 4, 8, 3)
    if name == "vqc_q8":
        return SQDHHead(d, n_qubits=8, n_layers=4, entangle=True, include_pairs=True, freeze_theta=False)
    if name == "vqc_q8_1local":
        return SQDHHead(d, n_qubits=8, n_layers=4, entangle=True, include_pairs=False, freeze_theta=False)
    if name == "vqc_q8_noent":
        return SQDHHead(d, n_qubits=8, n_layers=4, entangle=False, include_pairs=True, freeze_theta=False)
    if name == "vqc_q8_l2":
        return SQDHHead(d, n_qubits=8, n_layers=2, entangle=True, include_pairs=True, freeze_theta=False)
    if name == "vqc_q8_random":
        return SQDHHead(d, n_qubits=8, n_layers=4, entangle=True, include_pairs=True, freeze_theta=True)
    if name == "vqc_q4":
        return SQDHHead(d, n_qubits=4, n_layers=4, entangle=True, include_pairs=True, freeze_theta=False)
    raise ValueError(f"unknown head: {name}")


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
