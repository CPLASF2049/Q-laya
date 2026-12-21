"""Gate 0: zero-retraining cross-case signal probe for Q-Case.

Uses only training gold labels for NMI/conditional accuracy and existing
Native-continued dev+calib outputs for error clustering and stacking.  The
consumed 400-case test split is never touched.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import normalized_mutual_info_score
from sklearn.model_selection import KFold, StratifiedKFold

from metrics import metrics_for_records

SEEDS = [17, 29, 43, 59, 71, 89, 101, 127, 149, 173,
         191, 211, 233, 257, 281, 307, 331, 359, 389, 419,
         449, 479, 509, 541, 577, 613, 653, 691, 733, 773]
WORKFLOWS = ["agent_trace_observability", "customer_service",
             "invoice_processing", "security_incidents"]
KMAX = 5
Q_KEYS = ["action", "needs_review", "outcome", "risk", "urgency",
          "category", "churn_risk", "needs_human",
          "discrepancy_severity", "disposition", "duplicate", "matches_order",
          "credential_compromise", "severity", "true_positive"]
QTYPES = {"choice": 0, "score": 1, "noul": 2}
LAMBDA_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
TEMP_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.8, 2.2, 2.8, 3.5]


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def train_labels(cases: list[dict]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    labels = []
    qtypes = []
    workflows = []
    for c in cases:
        labels.append([str(c["gold"][q]["label"]) for q in c["questions"].keys()])
        qtypes.append([QTYPES[c["questions"][q]["type"]] for q in c["questions"].keys()])
        workflows.append(c["workflow"])
    return np.array(labels, dtype=object), np.array(qtypes), workflows


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    n = len(pvals)
    order = np.argsort(pvals)
    out = np.empty(n, dtype=float)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        i = order[rank]
        v = min(prev, pvals[i] * n / (rank + 1))
        out[i] = v
        prev = v
    return out


def nmi_permutation(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, B: int) -> tuple[float, float]:
    obs = float(normalized_mutual_info_score(a, b))
    null = np.empty(B)
    for i in range(B):
        null[i] = normalized_mutual_info_score(a, rng.permutation(b))
    p = (1.0 + float((null >= obs).sum())) / (B + 1.0)
    return obs, p


def nmi_probe(labels: np.ndarray, workflows: list[str], B: int) -> list[dict]:
    rng = np.random.default_rng(20261221)
    rows = []
    for scope in ["overall"] + WORKFLOWS:
        idx = np.ones(len(labels), dtype=bool) if scope == "overall" else np.array([w == scope for w in workflows])
        for m in range(5):
            for n in range(m + 1, 5):
                obs, p = nmi_permutation(labels[idx, m].astype(str), labels[idx, n].astype(str), rng, B)
                rows.append({"scope": scope, "m": m, "n": n, "nmi": obs, "p": p})
    adj = bh_adjust(np.array([r["p"] for r in rows]))
    for r, a in zip(rows, adj):
        r["p_bh"] = float(a)
    return rows


def _onehot_other(labels: np.ndarray, m: int) -> np.ndarray:
    blocks = []
    for j in range(5):
        if j == m:
            continue
        vals = sorted(set(labels[:, j].astype(str)))
        idx = {v: i for i, v in enumerate(vals)}
        block = np.zeros((len(labels), len(vals)), dtype=np.float64)
        for i, v in enumerate(labels[:, j].astype(str)):
            block[i, idx[v]] = 1.0
        blocks.append(block)
    return np.concatenate(blocks, axis=1)


def conditional_accuracy(labels: np.ndarray, workflows: list[str], out: Path) -> list[dict]:
    rows = []
    for w in WORKFLOWS:
        idx = np.array([x == w for x in workflows])
        y = labels[idx].astype(str)
        for m in range(5):
            X = _onehot_other(y, m)
            target = y[:, m]
            kf = KFold(n_splits=5, shuffle=True, random_state=20261221 + m)
            correct_model = 0
            correct_major = 0
            n_total = 0
            for tr, va in kf.split(X):
                clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
                try:
                    clf.fit(X[tr], target[tr])
                    pred = clf.predict(X[va])
                except Exception:
                    # Degenerate fold: majority fallback.
                    vals, counts = np.unique(target[tr], return_counts=True)
                    pred = np.full(len(va), vals[np.argmax(counts)])
                vals, counts = np.unique(target[tr], return_counts=True)
                maj = vals[np.argmax(counts)]
                correct_model += int((pred == target[va]).sum())
                correct_major += int((maj == target[va]).sum())
                n_total += len(va)
            rows.append({"scope": w, "m": m, "accuracy": correct_model / n_total,
                         "majority": correct_major / n_total,
                         "gain": (correct_model - correct_major) / n_total,
                         "n": n_total})
    return rows


def load_records(path: Path) -> tuple[list, list]:
    d = torch.load(path, map_location="cpu", weights_only=False)
    return list(d["dev_records"]), list(d["calib_records"])


def records_to_arrays(records: list, n_cases: int) -> tuple[list[list], list[list]]:
    """Return per-case list of (qtype, logits, target, k) and flattened records."""
    grouped = [records[i * 5:(i + 1) * 5] for i in range(n_cases)]
    return grouped, records


def native_metrics(grouped: list[list]) -> dict:
    records = [r for case in grouped for r in case]
    m = metrics_for_records(records, temperatures=[1.0, 1.0, 1.0])
    gold = np.array([[int(np.argmax(r[2])) for r in case] for case in grouped])
    pred = np.array([[int(np.argmax(r[1])) for r in case] for case in grouped])
    exact = float(np.all(gold == pred, axis=1).mean())
    per_q = [float((gold[:, j] == pred[:, j]).mean()) for j in range(5)]
    return {"macro": float(m["macro_primary"]), "overall": float(m["overall"]["accuracy"]),
            "nll": float(m["overall"]["nll"]), "case_exact": exact,
            "per_q_acc": per_q, "indep_case_exact": float(np.prod(per_q))}


def error_probe(grouped: list[list]) -> dict:
    correct = np.array([[int(np.argmax(r[1])) == int(np.argmax(r[2])) for r in case] for case in grouped], dtype=float)
    corr = np.corrcoef(correct.T)
    pair = []
    for i in range(5):
        for j in range(i + 1, 5):
            if np.isfinite(corr[i, j]):
                pair.append(corr[i, j])
    exact = float(np.all(correct == 1.0, axis=1).mean())
    prod = float(np.prod(correct.mean(axis=0)))
    return {"pair_corr_mean": float(np.mean(pair)) if pair else 0.0,
            "actual_case_exact": exact, "indep_case_exact": prod,
            "per_q_acc": correct.mean(axis=0).tolist()}


def _stack_feature(ps: np.ndarray) -> np.ndarray:
    return ps.reshape(len(ps), -1)


def _log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def _nll_records(records: list[tuple]) -> float:
    total = 0.0
    for qtype, logits, target, k in records:
        k = int(k)
        z = np.asarray(logits[:k], dtype=np.float64)
        t = np.asarray(target[:k], dtype=np.float64)
        p = _log_softmax(z)
        total += float(-np.sum(t * p))
    return total / max(1, len(records))


def fit_temps(records: list[tuple]) -> list[float]:
    temps = [1.0, 1.0, 1.0]
    for qt in (0, 1, 2):
        sub = [(q, np.asarray(z), np.asarray(t), k) for (q, z, t, k) in records if int(q) == qt]
        if not sub:
            continue
        best = None
        best_nll = None
        for T in TEMP_GRID:
            rr = [(q, np.asarray(z) / T, t, k) for (q, z, t, k) in sub]
            nll = _nll_records(rr)
            if best_nll is None or nll < best_nll:
                best_nll = nll
                best = T
        temps[qt] = float(best)
    return temps


def _fit_ridge(X: np.ndarray, T: np.ndarray, lam: float) -> np.ndarray:
    F = X.shape[1]
    A = X.T @ X + lam * np.eye(F)
    W = np.zeros((T.shape[1], F))
    for k in range(T.shape[1]):
        W[k] = np.linalg.solve(A, X.T @ T[:, k])
    return W


def _predict(W: np.ndarray, X: np.ndarray, L: np.ndarray, M: np.ndarray) -> np.ndarray:
    Z = L + X @ W.T
    Z = np.where(M, Z, -1e9)
    return Z


def _eval_stack(X: np.ndarray, T: np.ndarray, L: np.ndarray, M: np.ndarray,
                W: np.ndarray) -> float:
    Z = _predict(W, X, L, M)
    return _nll_from_arrays(Z, T, M)


def _nll_from_arrays(Z: np.ndarray, T: np.ndarray, M: np.ndarray) -> float:
    # per-row masked softmax
    z = np.where(M, Z, -1e9)
    z = z - z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    p = np.where(M, p, 0.0)
    p = p / np.clip(p.sum(axis=-1, keepdims=True), 1e-12, None)
    lp = np.log(np.clip(p, 1e-12, 1.0))
    return float(-(T * lp).sum(axis=-1)[M.any(axis=-1)].mean())


def stacking_probe(records_by_seed: list[list[tuple]], n_cases: int,
                   workflow_by_case: list[str], qtype_by_case: np.ndarray,
                   seed: int = 0) -> dict:
    """Pooled 5-fold case-level CV per seed; 200 cases, per-workflow W_m."""
    # arrays
    P = np.zeros((n_cases, 5, KMAX))
    L = np.zeros((n_cases, 5, KMAX))
    T = np.zeros((n_cases, 5, KMAX))
    M = np.zeros((n_cases, 5, KMAX), dtype=bool)
    for ci in range(n_cases):
        for m in range(5):
            qtype, logits, target, k = records_by_seed[ci * 5 + m]
            k = int(k)
            P[ci, m, :k] = np.asarray(logits[:k], dtype=np.float64)  # placeholder replaced below
            # p = softmax(logits)
            z = np.asarray(logits[:k], dtype=np.float64)
            z = z - z.max()
            e = np.exp(z)
            P[ci, m, :k] = e / e.sum()
            L[ci, m, :k] = z
            T[ci, m, :k] = np.asarray(target[:k], dtype=np.float64)
            M[ci, m, :k] = True
    X = P.reshape(n_cases, -1)
    # OOF predictions
    stack_Z = np.zeros_like(L)
    native_Z = np.zeros_like(L)
    temps_stack = []
    temps_native = []
    for w in WORKFLOWS:
        idx_w = np.array([i for i, xx in enumerate(workflow_by_case) if xx == w])
        kf = KFold(n_splits=5, shuffle=True, random_state=20261221)
        for tr_local, va_local in kf.split(idx_w):
            tr = idx_w[tr_local]
            va = idx_w[va_local]
            tr_Z = np.zeros((len(tr), 5, KMAX))
            tr_T = T[tr]
            tr_M = M[tr]
            # For each question fit residual ridge; inner CV selects lambda.
            for m in range(5):
                best_lam = LAMBDA_GRID[0]
                best_inner = None
                inner = KFold(n_splits=5, shuffle=True, random_state=1234 + m)
                for lam in LAMBDA_GRID:
                    inner_nll = []
                    for itr, iva in inner.split(tr):
                        W = _fit_ridge(X[tr[itr]], T[tr[itr], m], lam)
                        Z = _predict(W, X[tr[iva]], L[tr[iva], m], M[tr[iva], m])
                        inner_nll.append(_nll_from_arrays(Z, T[tr[iva], m], M[tr[iva], m]))
                    val = float(np.mean(inner_nll))
                    if best_inner is None or val < best_inner:
                        best_inner = val
                        best_lam = lam
                W = _fit_ridge(X[tr], T[tr, m], best_lam)
                tr_Z[:, m] = _predict(W, X[tr], L[tr, m], M[tr, m])
                stack_Z[va, m] = _predict(W, X[va], L[va, m], M[va, m])
            # Calibrate both heads on the training fold only.
            tr_records_native = []
            tr_records_stack = []
            for j, ci in enumerate(tr):
                for m in range(5):
                    qtype, logits, target, k = records_by_seed[ci * 5 + m]
                    tr_records_native.append((qtype, logits, target, k))
                    tr_records_stack.append((qtype, tr_Z[j, m], target, k))
            ts = fit_temps(tr_records_native)
            tt = fit_temps(tr_records_stack)
            temps_native.append(ts)
            temps_stack.append(tt)
            # apply fold's temperatures to validation
            for m in range(5):
                for ci in va:
                    native_Z[ci, m] = L[ci, m] / ts[int(qtype_by_case[ci, m])]
                    stack_Z[ci, m] = stack_Z[ci, m] / tt[int(qtype_by_case[ci, m])]
    # Build records and evaluate with no extra temperature (already calibrated)
    native_recs = []
    stack_recs = []
    for ci in range(n_cases):
        for m in range(5):
            qtype, logits, target, k = records_by_seed[ci * 5 + m]
            native_recs.append((qtype, native_Z[ci, m, :int(k)], target, k))
            stack_recs.append((qtype, stack_Z[ci, m, :int(k)], target, k))
    nmet = metrics_for_records(native_recs, temperatures=[1.0, 1.0, 1.0])
    smet = metrics_for_records(stack_recs, temperatures=[1.0, 1.0, 1.0])
    gold = np.array([[int(np.argmax(r[2])) for r in records_by_seed[ci * 5:(ci + 1) * 5]]
                     for ci in range(n_cases)])
    n_pred = np.array([[int(np.argmax(r[1])) for r in native_recs[ci * 5:(ci + 1) * 5]]
                       for ci in range(n_cases)])
    s_pred = np.array([[int(np.argmax(r[1])) for r in stack_recs[ci * 5:(ci + 1) * 5]]
                       for ci in range(n_cases)])
    return {
        "native_macro": float(nmet["macro_primary"]),
        "native_overall": float(nmet["overall"]["accuracy"]),
        "native_nll": float(nmet["overall"]["nll"]),
        "native_case_exact": float(np.all(n_pred == gold, axis=1).mean()),
        "stack_macro": float(smet["macro_primary"]),
        "stack_overall": float(smet["overall"]["accuracy"]),
        "stack_nll": float(smet["overall"]["nll"]),
        "stack_case_exact": float(np.all(s_pred == gold, axis=1).mean()),
        "temps_native": temps_native,
        "temps_stack": temps_stack,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/QML-laya"))
    ap.add_argument("--out-dir", type=Path, default=Path("/root/autodl-tmp/QML-laya/results/gate0"))
    ap.add_argument("--perm", type=int, default=1000)
    args = ap.parse_args()
    root = args.root
    data = root / "data" / "typed_decisions_jsonl"
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    train = load_cases(data / "train.jsonl")
    dev = load_cases(data / "dev.jsonl")
    calib = load_cases(data / "calib.jsonl")
    labels, qtypes, workflows = train_labels(train)
    print("train", labels.shape, "dev", len(dev), "calib", len(calib), flush=True)

    nmi_rows = nmi_probe(labels, workflows, args.perm)
    (out / "nmi.csv").write_text("scope,m,n,nmi,p,p_bh\n" + "\n".join(
        f"{r['scope']},{r['m']},{r['n']},{r['nmi']:.6f},{r['p']:.6f},{r['p_bh']:.6f}" for r in nmi_rows),
        encoding="utf-8")
    print("NMI done", flush=True)

    cond = conditional_accuracy(labels, workflows, out)
    (out / "conditional_accuracy.csv").write_text("scope,m,accuracy,majority,gain,n\n" + "\n".join(
        f"{r['scope']},{r['m']},{r['accuracy']:.6f},{r['majority']:.6f},{r['gain']:.6f},{r['n']}" for r in cond),
        encoding="utf-8")
    print("conditional done", flush=True)

    dev_records = load_records(root / "results" / "stage_b_native_continued" / "native_continued" / "seed_17" / "records.pt")[0]
    # error correlation and native metrics over all 30 seeds
    error_rows = []
    native_rows = []
    stack_rows = []
    for seed in SEEDS:
        d, c = load_records(root / "results" / "stage_b_native_continued" / "native_continued" / f"seed_{seed}" / "records.pt")
        recs = list(d) + list(c)
        grouped, _ = records_to_arrays(recs, 200)
        er = error_probe(grouped)
        er["seed"] = seed
        error_rows.append(er)
        nm = native_metrics(grouped)
        nm["seed"] = seed
        native_rows.append(nm)
        # Stacking: only use cases with workflow mapping from dev+calib in order.
        wf = [x["workflow"] for x in dev + calib]
        qtype_by_case = np.array([[int(r[0]) for r in case] for case in grouped])
        st = stacking_probe(recs, 200, wf, qtype_by_case, seed=seed)
        st["seed"] = seed
        stack_rows.append(st)
        print("seed", seed, "native", round(nm["macro"], 4), "stack", round(st["stack_macro"], 4), flush=True)

    (out / "error_correlation.csv").write_text(
        "seed,pair_corr_mean,actual_case_exact,indep_case_exact\n" + "\n".join(
            f"{r['seed']},{r['pair_corr_mean']:.6f},{r['actual_case_exact']:.6f},{r['indep_case_exact']:.6f}"
            for r in error_rows), encoding="utf-8")
    (out / "stacking_seeds.csv").write_text(
        "seed,native_macro,native_overall,native_nll,native_case_exact,stack_macro,stack_overall,stack_nll,stack_case_exact\n" + "\n".join(
            f"{r['seed']},{r['native_macro']:.6f},{r['native_overall']:.6f},{r['native_nll']:.6f},{r['native_case_exact']:.6f},"
            f"{r['stack_macro']:.6f},{r['stack_overall']:.6f},{r['stack_nll']:.6f},{r['stack_case_exact']:.6f}"
            for r in stack_rows), encoding="utf-8")
    def mean_std(rows, key):
        vals = [float(r[key]) for r in rows]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
    summary = {
        "nmi": {"max": max(float(r["nmi"]) for r in nmi_rows),
                "min_p_bh": min(float(r["p_bh"]) for r in nmi_rows),
                "n_significant_bh_0.05": sum(float(r["p_bh"]) < 0.05 for r in nmi_rows),
                "n_tests": len(nmi_rows)},
        "conditional": {"mean_gain": float(np.mean([r["gain"] for r in cond])),
                        "mean_acc": float(np.mean([r["accuracy"] for r in cond])),
                        "mean_majority": float(np.mean([r["majority"] for r in cond]))},
        "error": {k: mean_std(error_rows, k) for k in ["pair_corr_mean", "actual_case_exact", "indep_case_exact"]},
        "native_raw": {k: mean_std(native_rows, k) for k in ["macro", "overall", "nll", "case_exact"]},
        "native_cal": {k: mean_std(stack_rows, "native_" + k) for k in ["macro", "overall", "nll", "case_exact"]},
        "stack": {k: mean_std(stack_rows, k) for k in ["stack_macro", "stack_overall", "stack_nll", "stack_case_exact"]},
    }
    # Paired per-seed differences
    summary["diff"] = {
        "macro_pp": float(np.mean([r["stack_macro"] - r["native_macro"] for r in stack_rows]) * 100),
        "overall_pp": float(np.mean([r["stack_overall"] - r["native_overall"] for r in stack_rows]) * 100),
        "case_exact_pp": float(np.mean([r["stack_case_exact"] - r["native_case_exact"] for r in stack_rows]) * 100),
        "nll": float(np.mean([r["stack_nll"] - r["native_nll"] for r in stack_rows])),
    }
    summary["go"] = bool(
        summary["nmi"]["n_significant_bh_0.05"] > 0 and (
            summary["diff"]["macro_pp"] >= 0.4
            or summary["diff"]["case_exact_pp"] >= 1.0
            or summary["diff"]["nll"] <= -0.005
        )
    )
    summary["nogo"] = bool(
        summary["diff"]["macro_pp"] < 0.1
        and summary["diff"]["case_exact_pp"] <= 0.0
    )
    (out / "gate0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("GATE0_DONE", json.dumps({k: summary[k] for k in ["nmi", "conditional", "error", "diff", "go"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
