"""Gate 0c smoke checks for the PQK core convex fitting utilities."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.pqk import (
    fit_nystrom_group_kernel_residual,
    group_masked_softmax_ce,
    median_gamma,
)


def test_masked_ce_ignores_masked_logits():
    logits = torch.randn(5, 4)
    target = torch.softmax(torch.randn(5, 4), dim=-1)
    mask = torch.tensor(
        [[1, 1, 0, 0], [1, 1, 1, 0], [1, 0, 0, 0], [1, 1, 1, 1], [1, 1, 0, 0]],
        dtype=torch.bool,
    )
    loss_a = group_masked_softmax_ce(logits, target, mask)
    logits_b = logits.clone()
    logits_b[~mask] = 1e6
    loss_b = group_masked_softmax_ce(logits_b, target, mask)
    assert torch.isfinite(loss_a)
    assert torch.allclose(loss_a, loss_b, atol=1e-6)


def test_median_gamma_positive():
    feats = torch.randn(200, 5)
    gamma = median_gamma(feats, seed=17)
    assert gamma > 0 and gamma == gamma and abs(gamma) < 1e6


def test_nystrom_group_kernel_fit_smoke():
    torch.manual_seed(17)
    n, k, d = 12, 4, 3
    phi = torch.randn(n, k, d)
    mask = torch.ones(n, k, dtype=torch.bool)
    mask[0, 2:] = False
    nat = torch.randn(n, k) * 0.1
    target = torch.softmax(torch.randn(n, k), dim=-1)
    w, featurize = fit_nystrom_group_kernel_residual(
        phi, nat, target, mask, n_landmarks=16, max_iter=5, seed=17
    )
    assert w.ndim == 1 and w.numel() > 0 and torch.isfinite(w).all()
    z = featurize(phi)
    assert z.shape == (n, k, w.numel())
    assert torch.isfinite(z).all()


if __name__ == "__main__":
    test_masked_ce_ignores_masked_logits()
    test_median_gamma_positive()
    test_nystrom_group_kernel_fit_smoke()
    print("PQK CORE CHECKS PASSED.")
