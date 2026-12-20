"""Gate 0a checks for the PE-QSet permutation-equivariant residual head."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.pe_qset import PEQSetResidualHead


def _random_inputs(batch: int, max_k: int, seed: int = 17):
    torch.manual_seed(seed)
    ctx = torch.randn(batch, 2) * 0.5
    u0 = torch.randn(batch, max_k) * 0.5
    u1 = torch.randn(batch, max_k) * 0.5
    return ctx, u0, u1


def test_permutation_equivariance():
    head = PEQSetResidualHead(n_ctx=2, max_k=5, n_layers=2)
    ctx, u0, u1 = _random_inputs(3, 5)
    mask = torch.tensor(
        [
            [True, True, True, True, True],
            [True, True, False, False, False],
            [True, True, True, False, False],
        ]
    )
    out = head(ctx, u0, u1, mask)
    perm = torch.tensor([4, 2, 0, 3, 1])
    out_perm = head(ctx, u0[:, perm], u1[:, perm], mask[:, perm])
    assert torch.allclose(out_perm, out[:, perm], atol=1e-5, rtol=1e-5)


def test_padding_is_decoupled():
    head = PEQSetResidualHead(n_ctx=2, max_k=5, n_layers=2)
    ctx, u0, u1 = _random_inputs(2, 5)
    mask = torch.tensor([[True, True, False, False, False]] * 2)
    out_a = head(ctx, u0, u1, mask)
    u0_b = u0.clone()
    u1_b = u1.clone()
    u0_b[:, 2:] = torch.randn_like(u0_b[:, 2:]) * 100.0
    u1_b[:, 2:] = torch.randn_like(u1_b[:, 2:]) * 100.0
    out_b = head(ctx, u0_b, u1_b, mask)
    assert torch.allclose(out_a, out_b, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_b[:, 2:], torch.zeros_like(out_b[:, 2:]))


def test_peqset_all_params_receive_gradients():
    head = PEQSetResidualHead(n_ctx=2, max_k=5, n_layers=2)
    ctx, u0, u1 = _random_inputs(4, 5)
    mask = torch.ones(4, 5, dtype=torch.bool)
    loss = head(ctx, u0, u1, mask).pow(2).mean()
    loss.backward()
    for name, param in head.named_parameters():
        assert param.grad is not None, f"{name} gradient is None"
        assert torch.isfinite(param.grad).all(), f"{name} has NaN/Inf gradient"
        assert param.grad.norm().item() > 1e-8, f"{name} gradient vanished"


def test_marker_mask_interface():
    head = PEQSetResidualHead(n_ctx=2, max_k=5, n_layers=2)
    ctx, u0, u1 = _random_inputs(3, 3)
    marker_mask = torch.tensor(
        [[True, True, True], [True, True, False], [True, False, False]]
    )
    out = head.forward_marker_mask(ctx, u0, u1, marker_mask)
    out_kw = head(ctx, u0, u1, marker_mask=marker_mask)
    assert torch.allclose(out, out_kw, atol=1e-6, rtol=1e-6)
    assert torch.allclose(out[marker_mask], head(ctx, u0, u1, marker_mask)[marker_mask])
    # padded option values must not influence active outputs
    u0_b = u0.clone(); u1_b = u1.clone()
    u0_b[~marker_mask] = 123.0; u1_b[~marker_mask] = -456.0
    out_b = head.forward_marker_mask(ctx, u0_b, u1_b, marker_mask)
    assert torch.allclose(out, out_b, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    test_permutation_equivariance()
    test_padding_is_decoupled()
    test_peqset_all_params_receive_gradients()
    test_marker_mask_interface()
    print("ALL PE-QSET GATE-0A CHECKS PASSED.")
