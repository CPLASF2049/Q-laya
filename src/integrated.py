"""Full-model integration of SIR-VQC / MLP heads into Laya's DecisionModel.

The Stage-A heads were trained on cached trunk features.  For Stage B we put
the same projection / VQC / readout modules *back* behind Laya's frozen-then-
unfrozen scorer trunk, from the same base checkpoint, and load the Stage-A
weights for the new head.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LAYA_SOURCE = Path(os.environ.get("LAYA_SOURCE", "/home/ms26/q-laya-v0/source"))
sys.path.insert(0, str(LAYA_SOURCE))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from laya.train import load_checkpoint  # noqa: E402
from vqc import SIRVQC  # noqa: E402


class IntegratedSQDH(nn.Module):
    """Laya scorer trunk + shared projection + SIR-VQC + Ising readout."""

    def __init__(self, d: int, n_qubits: int = 8, n_layers: int = 4):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.trunk = nn.Linear(d, d)
        self.proj = nn.Linear(d, n_qubits)
        nn.init.xavier_normal_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.angle_scale = 3.141592653589793 / 2.0
        self.vqc = SIRVQC(n_qubits=n_qubits, n_layers=n_layers,
                         entangle=True, include_pairs=True, freeze_theta=False)
        self.readout = nn.Linear(self.vqc.feature_dim, 1, bias=False)
        nn.init.normal_(self.readout.weight, mean=0.0, std=0.1)

    def forward(self, markers: torch.Tensor) -> torch.Tensor:
        # Laya calls this under an fp16 autocast envelope when AMP is on.
        # Keep the classical trunk + quantum simulation in fp32 and return
        # [B, M, 1] so DecisionModel.forward's `.squeeze(-1)` keeps working.
        with torch.autocast(device_type=markers.device.type, enabled=False):
            m = markers.float()
            z = F.gelu(self.trunk(self.ln(m)))
            x = self.angle_scale * torch.tanh(self.proj(z))
            b, n_options, _ = x.shape
            feats = self.vqc(x.reshape(b * n_options, -1))
            return self.readout(feats).reshape(b, n_options, 1)


class IntegratedMLP(nn.Module):
    """Laya scorer trunk + shared projection + matched classical MLP."""

    def __init__(self, d: int, n_inputs: int = 8, hidden1: int = 11, hidden2: int = 5):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.trunk = nn.Linear(d, d)
        self.proj = nn.Linear(d, n_inputs)
        nn.init.xavier_normal_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.angle_scale = 3.141592653589793 / 2.0
        self.mlp = nn.Sequential(
            nn.Linear(n_inputs, hidden1), nn.GELU(),
            nn.Linear(hidden1, hidden2), nn.GELU(),
            nn.Linear(hidden2, 1),
        )

    def forward(self, markers: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=markers.device.type, enabled=False):
            m = markers.float()
            z = F.gelu(self.trunk(self.ln(m)))
            x = self.angle_scale * torch.tanh(self.proj(z))
            b, n_options, _ = x.shape
            out = self.mlp(x.reshape(b * n_options, -1))
            return out.reshape(b, n_options, 1)


class IntegratedHybridQ8(nn.Module):
    """Original Laya full-dimensional final-linear plus a Q8 residual.

    The Native readout and the Q8 head share the same Laya scorer trunk.  The
    gate is a trainable scalar; a small positive initial value keeps the Q8
    branch differentiable when starting from a converged Native model.
    """

    def __init__(self, d: int, gate_init: float = 0.05, n_qubits: int = 8, n_layers: int = 4):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.trunk = nn.Linear(d, d)
        self.native = nn.Linear(d, 1)
        self.proj = nn.Linear(d, n_qubits)
        nn.init.xavier_normal_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.angle_scale = 3.141592653589793 / 2.0
        self.vqc = SIRVQC(n_qubits=n_qubits, n_layers=n_layers,
                         entangle=True, include_pairs=True, freeze_theta=False)
        self.readout = nn.Linear(self.vqc.feature_dim, 1, bias=False)
        nn.init.normal_(self.readout.weight, mean=0.0, std=0.1)
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))

    def forward(self, markers: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=markers.device.type, enabled=False):
            m = markers.float()
            z = F.gelu(self.trunk(self.ln(m)))
            native = self.native(z)
            x = self.angle_scale * torch.tanh(self.proj(z))
            b, n_options, _ = x.shape
            feats = self.vqc(x.reshape(b * n_options, -1))
            q8 = self.readout(feats).reshape(b, n_options, 1)
            return native + self.gate * q8


class IntegratedHybridMLP(nn.Module):
    """Native final-linear plus a matched low-rank MLP residual.

    Same Laya scorer trunk, d->8 projection, angle scaling and gate structure
    as IntegratedHybridQ8; only the Q8 circuit is replaced by the matched
    MLP(8->11->5->1) used in the Stage-A MLP control.
    """

    def __init__(self, d: int, gate_init: float = 0.05, n_inputs: int = 8,
                 hidden1: int = 11, hidden2: int = 5):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.trunk = nn.Linear(d, d)
        self.native = nn.Linear(d, 1)
        self.proj = nn.Linear(d, n_inputs)
        nn.init.xavier_normal_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.angle_scale = 3.141592653589793 / 2.0
        self.mlp = nn.Sequential(
            nn.Linear(n_inputs, hidden1), nn.GELU(),
            nn.Linear(hidden1, hidden2), nn.GELU(),
            nn.Linear(hidden2, 1),
        )
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))

    def forward(self, markers: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=markers.device.type, enabled=False):
            m = markers.float()
            z = F.gelu(self.trunk(self.ln(m)))
            native = self.native(z)
            x = self.angle_scale * torch.tanh(self.proj(z))
            b, n_options, _ = x.shape
            head = self.mlp(x.reshape(b * n_options, -1)).reshape(b, n_options, 1)
            return native + self.gate * head


class IntegratedHybridLinear(nn.Module):
    """Native final-linear plus a matched low-rank linear residual."""

    def __init__(self, d: int, gate_init: float = 0.05, n_inputs: int = 8):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.trunk = nn.Linear(d, d)
        self.native = nn.Linear(d, 1)
        self.proj = nn.Linear(d, n_inputs)
        nn.init.xavier_normal_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.angle_scale = 3.141592653589793 / 2.0
        self.readout = nn.Linear(n_inputs, 1)
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))

    def forward(self, markers: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=markers.device.type, enabled=False):
            m = markers.float()
            z = F.gelu(self.trunk(self.ln(m)))
            native = self.native(z)
            x = self.angle_scale * torch.tanh(self.proj(z))
            b, n_options, _ = x.shape
            head = self.readout(x.reshape(b * n_options, -1)).reshape(b, n_options, 1)
            return native + self.gate * head


class IntegratedHybridFullLinear(nn.Module):
    """Native final-linear plus a full-dimensional (no projection) linear residual."""

    def __init__(self, d: int, gate_init: float = 0.05):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.trunk = nn.Linear(d, d)
        self.native = nn.Linear(d, 1)
        self.readout = nn.Linear(d, 1)
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))

    def forward(self, markers: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=markers.device.type, enabled=False):
            m = markers.float()
            z = F.gelu(self.trunk(self.ln(m)))
            native = self.native(z)
            head = self.readout(z)
            return native + self.gate * head


class IntegratedHybridFullMLP(nn.Module):
    """Native final-linear plus a full-dimensional (no projection) MLP residual."""

    def __init__(self, d: int, gate_init: float = 0.05, hidden1: int = 11, hidden2: int = 5):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.trunk = nn.Linear(d, d)
        self.native = nn.Linear(d, 1)
        self.mlp = nn.Sequential(
            nn.Linear(d, hidden1), nn.GELU(),
            nn.Linear(hidden1, hidden2), nn.GELU(),
            nn.Linear(hidden2, 1),
        )
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))

    def forward(self, markers: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=markers.device.type, enabled=False):
            m = markers.float()
            z = F.gelu(self.trunk(self.ln(m)))
            native = self.native(z)
            head = self.mlp(z)
            return native + self.gate * head


def _copy_trunk(integrated: nn.Module, old_scorer: nn.Sequential) -> None:
    integrated.ln.load_state_dict(old_scorer[0].state_dict())
    integrated.trunk.load_state_dict(old_scorer[1].state_dict())


def _load_stage_a_head(stage_a_dir: Path, head_name: str, seed: int) -> dict[str, Any]:
    path = stage_a_dir / head_name / f"seed_{seed}" / "head.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    return torch.load(path, map_location="cpu", weights_only=False)


def build_stage_b_model(base_model_dir: str, head_name: str, seed: int,
                        stage_a_dir: Path):
    """Return (model, tokenizer, cfg) for one Stage-B arm.

    head_name: 'vqc_q8', 'mlp_q8', or 'native'.  For the two new heads the
    base encoder/head/type_embedding are used and the Stage-A projection,
    VQC/MLP and readout are loaded.  For 'native', the Stage-A final linear is
    put back into the frozen-then-unfrozen native scorer.
    """
    model, tok, cfg = load_checkpoint(base_model_dir)
    d = int(model.encoder.config.hidden_size)
    stage_state = _load_stage_a_head(stage_a_dir, head_name, seed)

    if head_name == "vqc_q8":
        old_scorer = model.scorer
        integrated = IntegratedSQDH(d=d, n_qubits=8, n_layers=4)
        _copy_trunk(integrated, old_scorer)
        missing, unexpected = integrated.load_state_dict(stage_state, strict=False)
        # The only expected missing keys are the copied trunk modules.
        if unexpected:
            raise RuntimeError(f"unexpected Stage-A keys: {unexpected}")
        if any(not k.startswith(("ln.", "trunk.")) for k in missing):
            raise RuntimeError(f"unexpected missing keys: {missing}")
        model.scorer = integrated
    elif head_name == "mlp_q8":
        old_scorer = model.scorer
        integrated = IntegratedMLP(d=d, n_inputs=8, hidden1=11, hidden2=5)
        _copy_trunk(integrated, old_scorer)
        missing, unexpected = integrated.load_state_dict(stage_state, strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected Stage-A keys: {unexpected}")
        if any(not k.startswith(("ln.", "trunk.")) for k in missing):
            raise RuntimeError(f"unexpected missing keys: {missing}")
        model.scorer = integrated
    elif head_name == "native":
        if "readout.weight" not in stage_state or "readout.bias" not in stage_state:
            raise RuntimeError(f"Stage-A native head keys not found in {head_name}/{seed}")
        with torch.no_grad():
            model.scorer[3].weight.copy_(stage_state["readout.weight"])
            model.scorer[3].bias.copy_(stage_state["readout.bias"])
    else:
        raise ValueError(f"unsupported Stage-B head: {head_name}")

    # The confidence/action head is not part of the decision loss.
    if hasattr(model, "act_head") and model.act_head is not None:
        for p in model.act_head.parameters():
            p.requires_grad_(False)
    return model, tok, cfg


def build_q_laya_model(stage_b_native_dir: Path, seed: int, stage_a_dir: Path,
                       gate_init: float = 0.05, head_name: str = "hybrid_q8"):
    """Load a fine-tuned original Laya (Stage-B Native) and add the Q8 residual.

    The returned model starts as the original Laya checkpoint with gate =
    gate_init; the Q8 head is initialized from the matching Stage-A Q8 head.
    """
    native_ckpt = stage_b_native_dir / "native" / f"seed_{seed}" / "checkpoint"
    if not native_ckpt.exists():
        raise FileNotFoundError(native_ckpt)
    model, tok, cfg = load_checkpoint(str(native_ckpt))
    d = int(model.encoder.config.hidden_size)
    old_scorer = model.scorer
    if head_name == "hybrid_q8":
        hybrid = IntegratedHybridQ8(d=d, gate_init=gate_init, n_qubits=8, n_layers=4)
        stage_head = "vqc_q8"
    elif head_name == "hybrid_mlp":
        hybrid = IntegratedHybridMLP(d=d, gate_init=gate_init)
        stage_head = "mlp_q8"
    elif head_name == "hybrid_linear":
        hybrid = IntegratedHybridLinear(d=d, gate_init=gate_init)
        stage_head = "linear_q8"
    elif head_name == "hybrid_full_linear":
        hybrid = IntegratedHybridFullLinear(d=d, gate_init=gate_init)
        stage_head = "full_linear"
    elif head_name == "hybrid_full_mlp":
        hybrid = IntegratedHybridFullMLP(d=d, gate_init=gate_init)
        stage_head = "full_mlp"
    else:
        raise ValueError(f"unsupported hybrid head: {head_name}")
    _copy_trunk(hybrid, old_scorer)
    with torch.no_grad():
        hybrid.native.weight.copy_(old_scorer[3].weight)
        hybrid.native.bias.copy_(old_scorer[3].bias)
    stage_q8 = _load_stage_a_head(stage_a_dir, stage_head, seed)
    missing, unexpected = hybrid.load_state_dict(stage_q8, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected Stage-A Q8 keys: {unexpected}")
    allowed_missing = tuple(("ln.", "trunk.", "native.", "gate"))
    if any(not k.startswith(allowed_missing) for k in missing):
        raise RuntimeError(f"unexpected missing Q8 keys: {missing}")
    model.scorer = hybrid
    if hasattr(model, "act_head") and model.act_head is not None:
        for p in model.act_head.parameters():
            p.requires_grad_(False)
    return model, tok, cfg


def parameter_counts(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
