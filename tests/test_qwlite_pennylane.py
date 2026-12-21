"""PennyLane K-qubit XY-model CTQW and PyTorch QW-Lite equivalence test.

Covers K in {2, 3, 4, 5} and both topologies (score chain, choice/noul complete):
  1. SingleExcitation state preparation matches sqrt(p0) amplitudes (<1e-7).
  2. XY Hamiltonian evolution conserves the single-excitation subspace (<1e-12).
  3. K-qubit circuit probabilities match the PyTorch matrix_exp output (<1e-6).
"""
import numpy as np
import pennylane as qml
import torch


def build_normalized_topo(k, qtype):
    idx = np.arange(k)
    if qtype == "score":
        M = (np.abs(idx[:, None] - idx[None, :]) == 1).astype(np.float64)
    else:
        M = 1.0 - np.eye(k, dtype=np.float64)
    deg = np.maximum(M.sum(axis=-1, keepdims=True), 1.0)
    return M / np.sqrt(deg * deg.T)


def pytorch_qwlite_probs(p0, M_norm, t, alpha):
    H = torch.tensor(alpha * M_norm, dtype=torch.complex128)
    U = torch.linalg.matrix_exp(-1j * t * H)
    amp0 = torch.tensor(np.sqrt(p0), dtype=torch.complex128)
    psi = U @ amp0
    return (psi.real.pow(2) + psi.imag.pow(2)).numpy()


def pennylane_qwlite_probs(p0, M_norm, t, alpha):
    k = len(p0)
    amp0 = np.sqrt(p0)
    subspace_idx = [1 << (k - 1 - i) for i in range(k)]

    def prep_single_excitation():
        qml.PauliX(wires=k - 1)
        rem = 1.0
        for i in range(k - 1, 0, -1):
            ratio = np.clip(amp0[i] / max(rem, 1e-15), 0.0, 1.0)
            phi = 2.0 * np.arccos(ratio)
            qml.SingleExcitation(phi, wires=[i - 1, i])
            rem = np.sqrt(max(rem * rem - amp0[i] * amp0[i], 0.0))

    coeffs, ops = [], []
    for i in range(k):
        for j in range(i + 1, k):
            w = 0.5 * alpha * M_norm[i, j]
            if abs(w) > 1e-15:
                coeffs.extend([w, w])
                ops.extend([
                    qml.PauliX(i) @ qml.PauliX(j),
                    qml.PauliY(i) @ qml.PauliY(j),
                ])
    H_xy = qml.Hamiltonian(coeffs, ops)

    dev = qml.device("default.qubit", wires=k)

    @qml.qnode(dev)
    def init_state_circuit():
        prep_single_excitation()
        return qml.state()

    @qml.qnode(dev)
    def full_ctqw_circuit():
        prep_single_excitation()
        qml.exp(H_xy, -1j * t)
        return qml.probs(wires=range(k))

    st0 = init_state_circuit()
    sub_amp0 = np.array([st0[idx] for idx in subspace_idx])
    init_err = float(np.max(np.abs(sub_amp0 - amp0)))
    assert init_err < 1e-7, f"Initial state mismatch: {init_err}"

    full_probs = np.asarray(full_ctqw_circuit(), dtype=np.float64)
    sub_probs = np.array([full_probs[idx] for idx in subspace_idx])
    leakage = float(1.0 - np.sum(sub_probs))
    assert abs(leakage) < 1e-12, f"Subspace leakage detected: {leakage}"
    return sub_probs, init_err, leakage


def run_all_tests():
    rng = np.random.default_rng(2026)
    max_err = 0.0
    for k in [2, 3, 4, 5]:
        for qtype in ["choice", "score"]:
            M_norm = build_normalized_topo(k, qtype)
            for _ in range(5):
                logits = rng.normal(0.0, 1.5, size=k)
                p0 = np.exp(logits - logits.max())
                p0 /= p0.sum()
                t = float(rng.uniform(0.05, 0.45))
                alpha = float(rng.uniform(0.5, 1.5))

                p_torch = pytorch_qwlite_probs(p0, M_norm, t, alpha)
                p_pl, init_err, leak = pennylane_qwlite_probs(p0, M_norm, t, alpha)
                err = float(np.max(np.abs(p_torch - p_pl)))
                max_err = max(max_err, err)
                assert err < 1e-6, f"Mismatch k={k}, qtype={qtype}: err={err}"
    print(f"PASS: PennyLane K-qubit XY-CTQW matches PyTorch QW-Lite (max_err={max_err:.3e})")


if __name__ == "__main__":
    run_all_tests()
