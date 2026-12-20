"""Gate 0a checks for SIR-VQC v1 dead parameters and v2 gradients."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pennylane as qml
import torch
import numpy as np

from src.vqc_v2 import SIRVQCv2Block


def test_v1_last_layer_rz_dead():
    """Verify dead last-layer RZ parameters in the original v1 circuit."""
    torch.manual_seed(17)
    n_qubits, n_layers = 8, 4
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def v1_circuit(x, theta):
        for layer in range(n_layers):
            for q in range(n_qubits):
                qml.RY(theta[layer, q, 0] * x[..., q] + theta[layer, q, 1], wires=q)
                qml.RZ(theta[layer, q, 2] * x[..., q] + theta[layer, q, 3], wires=q)
            if layer < 3:
                pairs = (
                    [(0, 1), (2, 3), (4, 5), (6, 7)]
                    if layer % 2 == 0
                    else [(1, 2), (3, 4), (5, 6), (7, 0)]
                )
            else:
                pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 0)]
            for a, b in pairs:
                qml.CNOT(wires=[a, b])
        z = [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]
        zz = [
            qml.expval(qml.PauliZ(q) @ qml.PauliZ(r))
            for q in range(n_qubits)
            for r in range(q + 1, n_qubits)
        ]
        return z + zz

    x = torch.randn(16, n_qubits) * 0.5
    theta = torch.randn(n_layers, n_qubits, 4, requires_grad=True)
    w = torch.randn(36)
    out = torch.stack(v1_circuit(x, theta), dim=-1).to(x.dtype)
    loss = (out @ w).pow(2).mean()
    loss.backward()

    rz_last_grad = theta.grad[3, :, 2:4].abs().max().item()
    ry_last_grad = theta.grad[3, :, 0:2].norm().item()
    print(
        f"[v1] theta[3,:,2:4] max|grad| = {rz_last_grad:.3e}, "
        f"theta[3,:,0:2] norm = {ry_last_grad:.3e}"
    )
    assert rz_last_grad < 1e-6, "expected the v1 last-layer RZ parameters to be dead"
    assert ry_last_grad > 1e-4


def test_v2_all_params_alive():
    """Verify every v2 parameter group gets a finite, nonzero gradient."""
    torch.manual_seed(17)
    model = SIRVQCv2Block(
        n_qubits=8, n_layers=2, use_iqp=True, input_norm="zscore", use_meas_rot=True
    )
    x = torch.randn(16, 8)
    loss = model(x).pow(2).mean()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"{name} gradient is None"
        assert torch.isfinite(param.grad).all(), f"{name} has NaN/Inf gradient"
        grad_norm = param.grad.norm().item()
        print(f"[v2] {name:12s} grad_norm = {grad_norm:.4e}")
        assert grad_norm > 1e-6, f"{name} gradient vanished ({grad_norm})"


def test_v2_iqp_off_and_rmsnorm_smoke():
    """Smoke test the IQP-off / RMSNorm variants."""
    torch.manual_seed(17)
    model = SIRVQCv2Block(
        n_qubits=4, n_layers=2, use_iqp=False, input_norm="rmsnorm", use_meas_rot=True
    )
    x = torch.randn(8, 4)
    loss = model(x).pow(2).mean()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()


def test_v1_ring_cnot_pauli_weights():
    """Back-propagate Z strings through the v1 final CNOT ring."""
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 0)]
    n = 8

    def prop(mask):
        m = mask.copy()
        for ctrl, tgt in reversed(pairs):
            if m[tgt] == 1:
                m[ctrl] ^= 1
        return int(m.sum()), [i for i, bit in enumerate(m) if bit]

    weights = {}
    for q in range(n):
        m = np.zeros(n, dtype=int)
        m[q] = 1
        weights[f"Z{q}"] = prop(m)
    for q in range(n):
        for r in range(q + 1, n):
            m = np.zeros(n, dtype=int)
            m[q] = 1
            m[r] = 1
            weights[f"Z{q}Z{r}"] = prop(m)

    # The asymmetric ring gives Z7 weight 8, Z0 weight 7, Zk (1..6) weight k+1.
    assert weights["Z7"][0] == 8
    assert weights["Z0"][0] == 7
    for k in range(1, 7):
        assert weights[f"Z{k}"][0] == k + 1
    # Z_q Z_{q+1} for 1<=q<=6 and Z0Z7 collapse to weight 1;
    # Z0Z1 is the asymmetric exception (weight 7).
    for k in range(1, 7):
        assert weights[f"Z{k}Z{k+1}"][0] == 1
    assert weights["Z0Z1"][0] == 7
    assert weights["Z0Z7"][0] == 1
    assert weights["Z7"][1] == list(range(8))


if __name__ == "__main__":
    test_v1_last_layer_rz_dead()
    test_v2_all_params_alive()
    test_v2_iqp_off_and_rmsnorm_smoke()
    test_v1_ring_cnot_pauli_weights()
    print("ALL GATE-0A CHECKS PASSED.")
