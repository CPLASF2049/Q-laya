"""Gate 0c pilot: PQK and classical kernel controls on base zero-shot features."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pennylane as qml
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.gate0b_ceiling import (  # noqa: E402
    assign_folds, fit_linear_lbfgs, fit_temp, load_all, load_split, pad_all, standardize,
)
from src.metrics import metrics_for_records  # noqa: E402
from src.pqk import fit_nystrom_group_kernel_residual  # noqa: E402

RS = (8, 16, 32, 64)


class IQPBlockFeatures(nn.Module):
    """Fixed 4q IQP-like encoder; returns X/Y/Z 1-RDM features (3r total)."""
    def __init__(self, r: int, block: int = 4, entangle: bool = True):
        super().__init__()
        if r % block:
            raise ValueError("r must be divisible by block")
        self.r, self.block, self.entangle = r, block, entangle
        self.n_blocks = r // block
        dev = qml.device("default.qubit", wires=block)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(x):
            for q in range(block):
                qml.RY(math.pi * x[..., q], wires=q)
            if entangle:
                for a in range(block):
                    for b in range(a + 1, block):
                        qml.IsingZZ(math.pi * x[..., a] * x[..., b], wires=[a, b])
            out = []
            for pauli in (qml.PauliX, qml.PauliY, qml.PauliZ):
                for q in range(block):
                    out.append(qml.expval(pauli(q)))
            return out

        self.circuit = circuit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.size(0)
        xb = x.reshape(n, self.n_blocks, self.block)
        parts = []
        for b in range(self.n_blocks):
            raw = self.circuit(xb[:, b, :])
            parts.append(torch.stack(raw, dim=-1).to(x.dtype))
        return torch.cat(parts, dim=-1)


def rff_features(x, W, b):
    """x [N,K,r] -> [N,K,D] random Fourier features."""
    r = x.size(-1)
    out = torch.matmul(x, W) + b
    return math.sqrt(2.0 / W.size(1)) * torch.cos(out)


def median_gamma(x):
    x = x.reshape(-1, x.size(-1))
    if x.size(0) > 1000:
        x = x[torch.randperm(x.size(0), device=x.device)[:1000]]
    d2 = torch.cdist(x, x, p=2).pow(2)
    triu = d2[torch.triu(torch.ones_like(d2, dtype=torch.bool), diagonal=1)]
    return 1.0 / triu.median().clamp_min(1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/root/autodl-tmp/QML-laya/results/gate0c")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rs", default="8,16,32,64")
    ap.add_argument("--landmarks", type=int, default=256)
    ap.add_argument("--rff-dim", type=int, default=256)
    args = ap.parse_args()
    rs = tuple(int(x) for x in args.rs.split(","))
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    data = load_all()
    folds = assign_folds(data["case_id"], data["workflow"], 5, 20261220)
    feat_all, tgt_all, nat_all, mask_all, max_k = pad_all(data)
    qtype_all, case_id_all, wf_all = data["qtype"], data["case_id"], data["workflow"]
    nw = load_split("train")["native_final_weight"].view(-1).float()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_names = ["pqk", "pqk_noent", "linear_phi", "rbf_raw", "rff_raw"]
    oof = {(r, m): {} for r in rs for m in model_names}
    temps = {(r, m): [] for r in rs for m in model_names}

    for fold in range(5):
        tr_idx = np.flatnonzero(folds != fold)
        va_idx = np.flatnonzero(folds == fold)
        ftr = feat_all[tr_idx].to(device)
        fva = feat_all[va_idx].to(device)
        ttr = tgt_all[tr_idx].to(device)
        tva = tgt_all[va_idx].to(device)
        ntr = nat_all[tr_idx].to(device)
        nva = nat_all[va_idx].to(device)
        mtr = mask_all[tr_idx].to(device)
        mva = mask_all[va_idx].to(device)
        ftr, fva, mu, sd = standardize(ftr, mtr, fva)
        T_base = fit_temp(ntr, ttr, mtr)
        btr, bva = ntr / T_base, nva / T_base
        # Orthogonal SVD basis on fold-train, after centering and removing native direction.
        flat = ftr[mtr]
        flat = flat - flat.mean(0, keepdim=True)
        wn = (nw.to(device) * sd.squeeze(0))
        wn = wn / wn.norm().clamp_min(1e-6)
        flat = flat - (flat @ wn).unsqueeze(1) * wn
        torch.manual_seed(17)
        _, _, V = torch.pca_lowrank(flat, q=max(rs), center=False, niter=4)
        print(f"FOLD {fold} T_base={T_base:.4f} basis={tuple(V.shape)}", flush=True)

        def record(r, name, raw_va, T):
            cal = raw_va / T
            for j, i in enumerate(va_idx):
                ki = int(mva[j].sum().item())
                oof[(r, name)][int(i)] = {
                    "case_id": case_id_all[int(i)], "workflow": wf_all[int(i)],
                    "qtype": int(qtype_all[int(i)]), "k": ki,
                    "target": tva[j, :ki].detach().cpu().tolist(),
                    "logits_raw": raw_va[j, :ki].detach().cpu().tolist(),
                    "logits": cal[j, :ki].detach().cpu().tolist(),
                }
            temps[(r, name)].append(T)

        for r in rs:
            Vr = V[:, :r]
            ztr = torch.matmul(ftr, Vr)
            zva = torch.matmul(fva, Vr)
            feat_maps = {
                "pqk": IQPBlockFeatures(r, entangle=True).to(device),
                "pqk_noent": IQPBlockFeatures(r, entangle=False).to(device),
            }
            phi = {}
            for m, fm in feat_maps.items():
                with torch.no_grad():
                    phi[m + "_tr"] = fm(ztr.reshape(-1, r)).view(ztr.size(0), max_k, -1)
                    phi[m + "_va"] = fm(zva.reshape(-1, r)).view(zva.size(0), max_k, -1)
            # PQK / PQK-noent / RBF(raw_r)
            for m, phi_tr_key, phi_va_key in (
                ("pqk", "pqk_tr", "pqk_va"),
                ("pqk_noent", "pqk_noent_tr", "pqk_noent_va"),
            ):
                w, featurize = fit_nystrom_group_kernel_residual(
                    phi[phi_tr_key], btr, ttr, mtr, gamma_mult=1.0, reg_lambda=1e-3,
                    n_landmarks=args.landmarks, seed=17, max_iter=50,
                )
                with torch.no_grad():
                    raw_tr = btr + featurize(phi[phi_tr_key]) @ w
                    raw_va = bva + featurize(phi[phi_va_key]) @ w
                record(r, m, raw_va, fit_temp(raw_tr, ttr, mtr))

            # Linear(Phi_PQK)
            w, b = fit_linear_lbfgs(phi["pqk_tr"], btr, ttr, mtr, lam=1e-4, max_iter=50)
            with torch.no_grad():
                raw_tr = btr + torch.matmul(phi["pqk_tr"], w) + b
                raw_va = bva + torch.matmul(phi["pqk_va"], w) + b
            record(r, "linear_phi", raw_va, fit_temp(raw_tr, ttr, mtr))

            # RBF(raw_r)
            w, featurize = fit_nystrom_group_kernel_residual(
                ztr, btr, ttr, mtr, gamma_mult=1.0, reg_lambda=1e-3,
                n_landmarks=args.landmarks, seed=17, max_iter=50,
            )
            with torch.no_grad():
                raw_tr = btr + featurize(ztr) @ w
                raw_va = bva + featurize(zva) @ w
            record(r, "rbf_raw", raw_va, fit_temp(raw_tr, ttr, mtr))

            # RFF(raw_r)
            gam = median_gamma(ztr[mtr])
            g = torch.Generator(device=device).manual_seed(17)
            W = torch.randn(r, args.rff_dim, device=device, generator=g) * math.sqrt(2.0 * gam)
            bb = torch.rand(args.rff_dim, device=device, generator=g) * (2.0 * math.pi)
            rff_tr, rff_va = rff_features(ztr, W, bb), rff_features(zva, W, bb)
            w, b = fit_linear_lbfgs(rff_tr, btr, ttr, mtr, lam=1e-4, max_iter=50)
            with torch.no_grad():
                raw_tr = btr + torch.matmul(rff_tr, w) + b
                raw_va = bva + torch.matmul(rff_va, w) + b
            record(r, "rff_raw", raw_va, fit_temp(raw_tr, ttr, mtr))
            print(f"  r={r} done", flush=True)

    metrics = {}
    for r in rs:
        for name in model_names:
            rows = [oof[(r, name)][i] for i in sorted(oof[(r, name)])]
            records = [(x["qtype"], x["logits"], x["target"], x["k"]) for x in rows]
            m = metrics_for_records(records, [1.0, 1.0, 1.0])
            metrics[f"r{r}_{name}"] = {
                "n": len(rows), "temperatures_mean": float(np.mean(temps[(r, name)])),
                "macro_primary": m["macro_primary"], "overall": m["overall"], "by_type": m["by_type"],
            }
            print(f"r{r} {name} macro={m['macro_primary']:.4f} acc={m['overall']['accuracy']:.4f} "
                  f"T={metrics[f'r{r}_{name}']['temperatures_mean']:.3f}", flush=True)
    (out_dir / "gate0c_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with __import__("gzip").open(out_dir / "gate0c_oof.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rs:
            for name in model_names:
                for i in sorted(oof[(r, name)]):
                    f.write(json.dumps({"r": r, "model": name, "decision_index": i, **oof[(r, name)][i]}, ensure_ascii=False) + "\n")
    print("WROTE", out_dir, flush=True)


if __name__ == "__main__":
    main()
