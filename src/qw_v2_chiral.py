import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChiralSemanticQWHead(nn.Module):
    """
    QW-v2: semantic-weighted graph + O(t) chiral phase interference + bounded CTQW head.
    Equivalent to a K-qubit XY CTQW with local RZ phase gates, strictly within the
    single-excitation subspace.
    """

    def __init__(self, d_model=1024, init_t=0.04, t_max=0.15, use_phase=True, use_sem_graph=True,
                 t_min=0.0, detach_phase=False):
        super().__init__()
        t_max_t = torch.as_tensor(t_max, dtype=torch.float32).reshape(-1)
        t_min_t = torch.as_tensor(t_min, dtype=torch.float32).reshape(-1)
        if t_max_t.numel() == 1:
            t_max_t = t_max_t.repeat(3)
        if t_min_t.numel() == 1:
            t_min_t = t_min_t.repeat(3)
        if t_max_t.numel() != 3 or t_min_t.numel() != 3:
            raise ValueError("t_max/t_min must be scalar or length-3")
        self.register_buffer("t_max_vec", t_max_t)
        self.register_buffer("t_min_vec", t_min_t)
        self.t_max = t_max_t
        self.use_phase = use_phase
        self.use_sem_graph = use_sem_graph
        self.detach_phase = bool(detach_phase)

        span = (self.t_max_vec - self.t_min_vec).clamp_min(1e-6)
        init_ratio = ((init_t - self.t_min_vec) / span).clamp(1e-4, 1.0 - 1e-4)
        raw_t_val = torch.log(init_ratio / (1.0 - init_ratio))
        self.t_raw = nn.Parameter(raw_t_val)

        self.z_norm = nn.LayerNorm(d_model)
        if use_phase:
            self.phase_head = nn.Linear(d_model, 1)
            nn.init.normal_(self.phase_head.weight, std=0.01)
            nn.init.zeros_(self.phase_head.bias)
            self.score_chiral_slope = nn.Parameter(torch.tensor(0.0))

        if use_sem_graph:
            self.beta_sem_raw = nn.Parameter(torch.tensor(0.0))
        self.last_phi = None
        self.last_phi_mask = None

    def optimizer_param_groups(self, phase_lr=2e-4, scalar_lr=1e-3, phase_wd=0.1, beta_lr=None):
        phase_decay, phase_no_decay, t_params, beta_params = [], [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if "phase_head.weight" in name:
                phase_decay.append(p)
            elif "phase_head.bias" in name or "z_norm" in name:
                phase_no_decay.append(p)
            elif "beta_sem_raw" in name or "score_chiral_slope" in name:
                beta_params.append(p)
            else:
                t_params.append(p)
        groups = []
        if phase_decay:
            groups.append({"params": phase_decay, "lr": phase_lr, "weight_decay": phase_wd})
        if phase_no_decay:
            groups.append({"params": phase_no_decay, "lr": phase_lr, "weight_decay": 0.0})
        if t_params:
            groups.append({"params": t_params, "lr": scalar_lr, "weight_decay": 0.0})
        if beta_params:
            groups.append({"params": beta_params,
                           "lr": scalar_lr if beta_lr is None else beta_lr,
                           "weight_decay": 0.0})
        return groups

    def effective_t(self, warmup_scale=1.0):
        t = self.t_min_vec + (self.t_max_vec - self.t_min_vec) * torch.sigmoid(self.t_raw)
        return t * float(warmup_scale)

    def _build_hamiltonian(self, z_n, mask, qtype_ids):
        B, M, K, _ = z_n.shape
        device, dtype = z_n.device, z_n.dtype

        idx = torch.arange(K, device=device)
        chain = ((idx.unsqueeze(0) - idx.unsqueeze(1)).abs() == 1).to(dtype)
        complete = (~torch.eye(K, dtype=torch.bool, device=device)).to(dtype)
        topo = torch.where((qtype_ids == 1).view(B, M, 1, 1), chain.view(1, 1, K, K),
                           complete.view(1, 1, K, K))
        valid_pair = (mask.unsqueeze(3) & mask.unsqueeze(2)).to(dtype)
        W = topo * valid_pair

        if self.use_sem_graph:
            z_unit = F.normalize(z_n, p=2, dim=-1, eps=1e-6)
            cos_sim = torch.matmul(z_unit, z_unit.transpose(-1, -2)).clamp_min(0.0)
            beta = 0.9 * torch.tanh(self.beta_sem_raw)
            is_non_score = (qtype_ids != 1).to(dtype).view(B, M, 1, 1)
            W = W * (1.0 + is_non_score * beta * cos_sim)

        deg = W.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return W / torch.sqrt(deg * deg.transpose(-1, -2))

    def forward(self, z, native_logits, mask, qtype_ids, warmup_scale=1.0):
        self.last_phi = None
        self.last_phi_mask = None
        B, M, K, _ = z.shape
        masked_logits = native_logits.masked_fill(~mask, -1e4)
        native_log_probs = torch.log_softmax(masked_logits, dim=-1).float()

        if warmup_scale <= 0.0:
            return native_log_probs, native_log_probs

        amp0 = torch.where(mask, torch.exp(0.5 * native_log_probs), torch.zeros_like(native_log_probs))
        z_n = self.z_norm(z) * mask.to(z.dtype).unsqueeze(-1)

        if self.use_phase:
            phase_in = z_n.detach() if self.detach_phase else z_n
            phi = 0.5 * math.pi * torch.tanh(self.phase_head(phase_in).squeeze(-1))
            k_pos = torch.arange(K, device=z.device, dtype=z.dtype).view(1, 1, K)
            is_score = (qtype_ids == 1).to(z.dtype).unsqueeze(-1)
            phi = (phi + is_score * torch.tanh(self.score_chiral_slope) * 0.5 * k_pos) * mask.to(z.dtype)
            self.last_phi = phi.detach()
            self.last_phi_mask = mask
            psi0 = torch.complex(amp0 * torch.cos(phi), amp0 * torch.sin(phi))
        else:
            psi0 = torch.complex(amp0, torch.zeros_like(amp0))

        H = self._build_hamiltonian(z_n, mask, qtype_ids)
        t_eff = self.effective_t(warmup_scale)[qtype_ids].view(B, M, 1, 1)
        U = torch.linalg.matrix_exp(-1j * t_eff * H.to(torch.complex64))

        psi = torch.matmul(U, psi0.unsqueeze(-1)).squeeze(-1)
        probs = (psi.real.pow(2) + psi.imag.pow(2)).clamp_min(1e-8)
        probs = torch.where(mask, probs, torch.zeros_like(probs))
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        # Re-clamp after masking: log(0) at masked positions has a NaN 0/0 backward.
        probs = probs.clamp_min(1e-8)
        qw_log_probs = torch.where(mask, torch.log(probs), torch.full_like(probs, -1e9))
        return qw_log_probs, native_log_probs
