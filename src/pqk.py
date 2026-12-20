"""Projected-quantum-kernel residual fitting with a group-masked softmax loss."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def group_masked_softmax_ce(
    logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Soft cross-entropy over the active options of each decision.

    logits/target/mask: [N_decisions, max_K].
    """
    masked_logits = logits.masked_fill(~mask.bool(), -1e9)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    terms = torch.where(mask.bool(), target * log_probs, torch.zeros_like(log_probs))
    return -terms.sum(dim=-1).mean()


def median_gamma(feats: torch.Tensor, seed: int | None = None) -> float:
    """Initialize an RBF gamma from the median pairwise squared distance."""
    if feats.ndim != 2:
        raise ValueError("feats must be [N, D]")
    n = min(1000, feats.size(0))
    if seed is None:
        idx = torch.randperm(feats.size(0), device=feats.device)[:n]
    else:
        g = torch.Generator(device=feats.device).manual_seed(seed)
        idx = torch.randperm(feats.size(0), device=feats.device, generator=g)[:n]
    sub = feats[idx]
    d2 = torch.cdist(sub, sub, p=2).pow(2)
    triu = d2[torch.triu(torch.ones_like(d2, dtype=torch.bool), diagonal=1)]
    med = triu.median().clamp(min=1e-6).item()
    return 1.0 / med


def fit_nystrom_group_kernel_residual(
    phi_tr: torch.Tensor,
    nat_tr: torch.Tensor,
    tgt_tr: torch.Tensor,
    mask_tr: torch.Tensor,
    gamma_mult: float = 1.0,
    reg_lambda: float = 1e-3,
    n_landmarks: int = 1000,
    seed: int = 17,
    max_iter: int = 50,
    rel_eig: float = 1e-6,
):
    """Fit a convex Nyström kernel residual on a group-masked softmax loss.

    Minimizes
        CE(nat_tr + Z @ w, tgt_tr) + 0.5 * reg_lambda * ||w||^2
    where Z is the Nyström feature map of an RBF kernel on ``phi_tr``.
    Returns (w, featurize) so the same training landmarks can transform dev/test.
    """
    if phi_tr.ndim != 3:
        raise ValueError("phi_tr must be [N, K, D]")
    if mask_tr.dtype != torch.bool:
        mask_tr = mask_tr.bool()
    valid_feats = phi_tr[mask_tr]
    if valid_feats.size(0) == 0:
        raise ValueError("no valid options in training mask")
    base_gamma = median_gamma(valid_feats, seed=seed) * gamma_mult

    g = torch.Generator(device=phi_tr.device).manual_seed(seed)
    m = min(n_landmarks, valid_feats.size(0))
    landmarks = valid_feats[torch.randperm(valid_feats.size(0), generator=g, device=phi_tr.device)[:m]]
    k_mm = torch.exp(-base_gamma * torch.cdist(landmarks, landmarks, p=2).pow(2))
    evals, evecs = torch.linalg.eigh(k_mm + 1e-6 * torch.eye(m, device=phi_tr.device))
    # Relative truncation: do not invert near-null directions of a badly
    # conditioned Nystrom Gram matrix.  Keep all eigenvalues when rel_eig=0.
    if rel_eig > 0:
        keep = evals >= rel_eig * evals.max()
    else:
        keep = torch.ones_like(evals, dtype=torch.bool)
    inv_sqrt = evecs[:, keep] @ torch.diag(evals[keep].clamp_min(1e-12).rsqrt()) @ evecs[:, keep].T

    def featurize(phi_batch: torch.Tensor) -> torch.Tensor:
        n, k, d = phi_batch.shape
        k_nm = torch.exp(-base_gamma * torch.cdist(phi_batch.reshape(-1, d), landmarks, p=2).pow(2))
        return (k_nm @ inv_sqrt).view(n, k, m)

    z_tr = featurize(phi_tr)
    w = torch.zeros(m, device=phi_tr.device, dtype=phi_tr.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = group_masked_softmax_ce(nat_tr + z_tr @ w, tgt_tr, mask_tr)
        loss = loss + 0.5 * reg_lambda * w.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), featurize
