import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class QWv21XYDetuningHead(nn.Module):
    """
    QW-v2.1: XY+Z CTQW with on-site detuning V_k(z), chiral phase, and a linear
    clamped evolution time. Strictly single-excitation/zero-leakage.
    """

    def __init__(self, d_model=1024, init_t=0.08, t_max=0.30,
                 use_phase=True, use_detuning=True, use_sem_graph=True,
                 detuning_scale=2.0, detuning_lr=1e-3, detuning_wd=0.1):
        super().__init__()
        self.t_max = float(t_max)
        self.use_phase = use_phase
        self.use_detuning = use_detuning
        self.use_sem_graph = use_sem_graph
        self.detuning_scale = float(detuning_scale)
        self.detuning_lr = float(detuning_lr)
        self.detuning_wd = float(detuning_wd)

        self.t_param = nn.Parameter(torch.full((3,), float(init_t)))
        self.z_norm = nn.LayerNorm(d_model)

        if use_phase:
            self.phase_head = nn.Linear(d_model, 1)
            nn.init.normal_(self.phase_head.weight, std=0.01)
            nn.init.zeros_(self.phase_head.bias)
            self.score_chiral_slope = nn.Parameter(torch.tensor(0.0))

        if use_detuning:
            self.detuning_head = nn.Linear(d_model, 1)
            nn.init.normal_(self.detuning_head.weight, std=0.01)
            nn.init.zeros_(self.detuning_head.bias)

        if use_sem_graph:
            self.beta_sem_raw = nn.Parameter(torch.tensor(0.0))

        self._last_stats = {}

    def optimizer_param_groups(self, head_lr=1e-3, scalar_lr=5e-3, head_wd=0.1):
        phase_decay, detuning_decay, phase_no_decay, detuning_no_decay, scalars = [], [], [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.endswith(".weight") and "phase_head" in name:
                phase_decay.append(p)
            elif name.endswith(".weight") and "detuning_head" in name:
                detuning_decay.append(p)
            elif "phase_head" in name or "z_norm" in name:
                phase_no_decay.append(p)
            elif "detuning_head" in name:
                detuning_no_decay.append(p)
            else:
                scalars.append(p)
        groups = []
        if phase_decay:
            groups.append({"params": phase_decay, "lr": head_lr, "weight_decay": head_wd})
        if detuning_decay:
            groups.append({"params": detuning_decay, "lr": self.detuning_lr, "weight_decay": self.detuning_wd})
        if phase_no_decay:
            groups.append({"params": phase_no_decay, "lr": head_lr, "weight_decay": 0.0})
        if detuning_no_decay:
            groups.append({"params": detuning_no_decay, "lr": self.detuning_lr, "weight_decay": 0.0})
        if scalars:
            groups.append({"params": scalars, "lr": scalar_lr, "weight_decay": 0.0})
        return groups

    def effective_t(self, warmup_scale=1.0):
        return self.t_param.clamp(0.0, self.t_max) * float(warmup_scale)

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
        H = W / torch.sqrt(deg * deg.transpose(-1, -2))

        v_std = 0.0
        if self.use_detuning:
            v = self.detuning_scale * torch.tanh(self.detuning_head(z_n).squeeze(-1)) * mask.to(dtype)
            H = H + torch.diag_embed(v)
            if mask.any():
                v_std = float(v[mask].detach().std().item())
        return H, v_std

    def forward(self, z, native_logits, mask, qtype_ids, warmup_scale=1.0):
        B, M, K, _ = z.shape
        masked_logits = native_logits.masked_fill(~mask, -1e4)
        native_log_probs = torch.log_softmax(masked_logits, dim=-1).float()

        if warmup_scale <= 0.0:
            return native_log_probs, native_log_probs

        amp0 = torch.where(mask, torch.exp(0.5 * native_log_probs), torch.zeros_like(native_log_probs))
        z_n = self.z_norm(z) * mask.to(z.dtype).unsqueeze(-1)

        phi_std = 0.0
        if self.use_phase:
            phi = 0.5 * math.pi * torch.tanh(self.phase_head(z_n).squeeze(-1))
            k_pos = torch.arange(K, device=z.device, dtype=z.dtype).view(1, 1, K)
            is_score = (qtype_ids == 1).to(z.dtype).unsqueeze(-1)
            phi = (phi + is_score * torch.tanh(self.score_chiral_slope) * 0.5 * k_pos) * mask.to(z.dtype)
            if mask.any():
                phi_std = float(phi[mask].detach().std().item())
            psi0 = torch.complex(amp0 * torch.cos(phi), amp0 * torch.sin(phi))
        else:
            psi0 = torch.complex(amp0, torch.zeros_like(amp0))

        H, v_std = self._build_hamiltonian(z_n, mask, qtype_ids)
        t_vec = self.effective_t(warmup_scale)
        t_eff = t_vec[qtype_ids].view(B, M, 1, 1)
        U = torch.linalg.matrix_exp(-1j * t_eff * H.to(torch.complex64))

        psi = torch.matmul(U, psi0.unsqueeze(-1)).squeeze(-1)
        probs = (psi.real.pow(2) + psi.imag.pow(2)).clamp_min(1e-8)
        probs = torch.where(mask, probs, torch.zeros_like(probs))
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        # Masked zero entries would otherwise produce 0/0 NaN in log backward.
        probs = probs.clamp_min(1e-8)
        qw_log_probs = torch.where(mask, torch.log(probs), torch.full_like(probs, -1e9))

        self._last_stats = {
            "t_eff": [round(float(x), 5) for x in t_vec.detach().cpu().tolist()],
            "std_phi": round(phi_std, 5),
            "std_v": round(v_std, 5),
            "beta_sem": round(float(0.9 * torch.tanh(self.beta_sem_raw).item()), 5) if self.use_sem_graph else 0.0,
            "score_chiral_slope": round(float(self.score_chiral_slope.item()), 5) if self.use_phase else 0.0,
        }
        return qw_log_probs, native_log_probs


class ClassicalMatchHead(nn.Module):
    """
    Parameter-matched classical control:
    shared LayerNorm + two Linear(1024,1) for gated residual + classical CTMC
    diffusion with per-qtype eps scalars. Counts are matched to QW-v2.1.
    """

    def __init__(self, d_model=1024, init_eps=0.08, eps_max=0.30, single_linear=False):
        super().__init__()
        self.eps_max = float(eps_max)
        self.single_linear = bool(single_linear)
        self.eps_param = nn.Parameter(torch.full((3,), float(init_eps)))
        self.z_norm = nn.LayerNorm(d_model)
        self.res_head = nn.Linear(d_model, 1)
        nn.init.normal_(self.res_head.weight, std=0.01)
        nn.init.zeros_(self.res_head.bias)
        if not self.single_linear:
            self.gate_head = nn.Linear(d_model, 1)
            nn.init.normal_(self.gate_head.weight, std=0.01)
            nn.init.zeros_(self.gate_head.bias)
        self.res_scale = nn.Parameter(torch.tensor(0.1))
        # Extra scalar to make the total parameter count exactly equal to QW-v2.1.
        self.gate_bias = nn.Parameter(torch.tensor(0.0))
        self._last_stats = {}

    def optimizer_param_groups(self, head_lr=1e-3, scalar_lr=5e-3, head_wd=0.1):
        head_decay, head_no_decay, scalars = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.endswith(".weight") and ("res_head" in name or "gate_head" in name):
                head_decay.append(p)
            elif "res_head" in name or "gate_head" in name or "z_norm" in name:
                head_no_decay.append(p)
            else:
                scalars.append(p)
        return [
            {"params": head_decay, "lr": head_lr, "weight_decay": head_wd},
            {"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0},
            {"params": scalars, "lr": scalar_lr, "weight_decay": 0.0},
        ]

    def forward(self, z, native_logits, mask, qtype_ids, warmup_scale=1.0):
        B, M, K, _ = z.shape
        device, dtype = z.device, z.dtype
        masked_logits = native_logits.masked_fill(~mask, -1e4)
        native_log_probs = torch.log_softmax(masked_logits, dim=-1).float()

        if warmup_scale <= 0.0:
            return native_log_probs, native_log_probs

        z_n = self.z_norm(z) * mask.to(dtype).unsqueeze(-1)
        if self.single_linear:
            gate = torch.sigmoid(self.gate_bias)
        else:
            gate = torch.sigmoid(self.gate_head(z_n).squeeze(-1) + self.gate_bias)
        delta = self.res_scale * gate * torch.tanh(self.res_head(z_n).squeeze(-1))
        adj_logits = (native_logits + float(warmup_scale) * delta).masked_fill(~mask, -1e4)
        p0 = torch.where(mask, torch.softmax(adj_logits, dim=-1), torch.zeros_like(adj_logits))

        idx = torch.arange(K, device=device)
        chain = ((idx.unsqueeze(0) - idx.unsqueeze(1)).abs() == 1).to(dtype)
        complete = (~torch.eye(K, dtype=torch.bool, device=device)).to(dtype)
        topo = torch.where((qtype_ids == 1).view(B, M, 1, 1), chain.view(1, 1, K, K),
                           complete.view(1, 1, K, K))
        valid_pair = (mask.unsqueeze(3) & mask.unsqueeze(2)).to(dtype)
        A = topo * valid_pair
        deg = A.sum(dim=-1, keepdim=True)
        col_deg = A.sum(dim=-2, keepdim=True).clamp_min(1.0)
        eye = torch.eye(K, device=device, dtype=dtype).view(1, 1, K, K)
        G = (A / col_deg) - eye * (deg > 0).to(dtype)

        eps_vec = self.eps_param.clamp(0.0, self.eps_max) * float(warmup_scale)
        eps_eff = eps_vec[qtype_ids].view(B, M, 1, 1)
        # exp(eps_eff * G) on the classical control.  torch.linalg.matrix_exp
        # backward deadlocks in cuBLAS with the full-model AMP+checkpoint graph
        # on the 2080Ti path.  eps_eff <= 0.3 and G is a 5x5 generator, so a
        # 16-term Taylor series is indistinguishable from matrix_exp while
        # using only ordinary batched matmuls (and their backward).
        X = eps_eff * G
        I = torch.eye(K, device=device, dtype=X.dtype).expand_as(X)
        T = I.clone()
        term = I.clone()
        for n in range(1, 17):
            term = torch.matmul(term, X) / float(n)
            T = T + term
        # p_diff must be fp32 before clamp/log: with AMP it can be fp16, where
        # clamp_min(1e-8) underflows to 0 and log(0) -> -inf; the masked branch
        # of torch.where then yields 0*inf = NaN in backward.
        T = T.float()
        p0 = p0.float()
        p_diff = torch.matmul(T, p0.unsqueeze(-1)).squeeze(-1).clamp_min(1e-8)
        p_diff = torch.where(mask, p_diff, torch.zeros_like(p_diff))
        p_diff = p_diff / p_diff.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        p_diff = p_diff.clamp_min(1e-8)
        cl_log_probs = torch.where(mask, torch.log(p_diff), torch.full_like(p_diff, -1e9))

        self._last_stats = {
            "eps_eff": [round(float(x), 5) for x in eps_vec.detach().cpu().tolist()],
            "res_scale": round(float(self.res_scale.item()), 5),
            "gate_bias": round(float(self.gate_bias.item()), 5),
            "single_linear": self.single_linear,
        }
        return cl_log_probs, native_log_probs
