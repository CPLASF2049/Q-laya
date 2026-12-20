"""Case-level sufficient statistics and paired case-bootstrap CIs for Gate 0b/0c."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/QML-laya")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.gate0b_ceiling import load_all  # noqa: E402


def discover(gate, root):
    runs = defaultdict(list)
    if gate == "gate0b":
        for npz in root.glob("*/*/fold*/*.npz"):
            scenario = npz.parts[-4]; seed = int(npz.parts[-3].replace("seed", ""))
            model = npz.stem
            runs[(scenario, seed, None, model)].append(npz)
    else:
        for npz in root.glob("*/*/fold*/r*/*.npz"):
            scenario = npz.parts[-5]; seed = int(npz.parts[-4].replace("seed", ""))
            r = int(npz.parts[-2][1:]); model = npz.stem
            runs[(scenario, seed, r, model)].append(npz)
    return runs


def combine(paths, variant, case_lookup, decision_case):
    arrays = []
    for p in paths:
        d = np.load(p, allow_pickle=True)
        arrays.append({k: d[k] for k in d.files})
    idx = np.concatenate([a["decision_index"] for a in arrays])
    raw = np.concatenate([a[variant] for a in arrays], axis=0)
    tgt = np.concatenate([a["target"] for a in arrays], axis=0)
    mask = np.concatenate([a["mask"] for a in arrays], axis=0)
    qty = np.concatenate([a["qtype"] for a in arrays], axis=0)
    order = np.argsort(idx)
    return idx[order], raw[order], tgt[order], mask[order], qty[order]


def case_stats(idx, raw, tgt, mask, qty, decision_case, n_cases, K):
    # per-case sums by qtype; score confusion for QWK
    n = np.zeros((n_cases, 3), dtype=np.float64)
    correct = np.zeros((n_cases, 3), dtype=np.float64)
    nll = np.zeros((n_cases, 3), dtype=np.float64)
    brier = np.zeros((n_cases, 3), dtype=np.float64)
    rps = np.zeros((n_cases, 3), dtype=np.float64)
    conf = np.zeros((n_cases, K, K), dtype=np.float64)
    for i in range(len(idx)):
        ci = decision_case[idx[i]]
        ki = int(mask[i].sum())
        z = raw[i, :ki].astype(np.float64)
        t = tgt[i, :ki].astype(np.float64)
        z = z - z.max()
        p = np.exp(z) / np.exp(z).sum()
        gold = int(np.argmax(t)); pred = int(np.argmax(p))
        q = int(qty[i])
        n[ci, q] += 1
        correct[ci, q] += float(pred == gold)
        nll[ci, q] += float(-np.sum(t * np.log(np.clip(p, 1e-12, 1.0))))
        brier[ci, q] += float(np.sum((p - t) ** 2))
        if q == 1:
            conf[ci, gold, pred] += 1.0
            if ki > 1:
                cp = np.cumsum(p)[:-1]; ct = np.cumsum(t)[:-1]
                rps[ci, q] += float(np.mean((cp - ct) ** 2))
    return {"n": n, "correct": correct, "nll": nll, "brier": brier, "rps": rps, "conf": conf}


def avg_stats(stats_list):
    out = {}
    for k in stats_list[0]:
        out[k] = np.mean([s[k] for s in stats_list], axis=0)
    return out


def qwk_batch(conf):
    # conf [B,K,K]
    K = conf.shape[-1]
    total = conf.sum(axis=(1, 2)).clip(min=1e-12)
    row = conf.sum(axis=2); col = conf.sum(axis=1)
    idx = np.arange(K, dtype=np.float64)
    W = (idx[:, None] - idx[None, :]) ** 2 / max((K - 1) ** 2, 1)
    obs = (conf * W[None, :, :]).sum(axis=(1, 2)) / total
    exp = (row[:, :, None] * col[:, None, :] * W[None, :, :]).sum(axis=(1, 2)) / (total ** 2)
    return 1.0 - obs / np.where(exp > 0, exp, 1.0)


def metrics_from_stats(stats, W):
    n = W @ stats["n"]
    cor = W @ stats["correct"]
    nll = W @ stats["nll"]
    brier = W @ stats["brier"]
    rps = W @ stats["rps"]
    conf = (W @ stats["conf"].reshape(stats["conf"].shape[0], -1)).reshape(-1, stats["conf"].shape[1], stats["conf"].shape[2])
    choice_acc = cor[:, 0] / np.clip(n[:, 0], 1, None)
    noul_acc = cor[:, 2] / np.clip(n[:, 2], 1, None)
    score_qwk = qwk_batch(conf)
    macro = (choice_acc + score_qwk + noul_acc) / 3.0
    # overall accuracy/NLL/Brier using all decisions
    total_n = n.sum(axis=1)
    overall_acc = cor.sum(axis=1) / np.clip(total_n, 1, None)
    overall_nll = nll.sum(axis=1) / np.clip(total_n, 1, None)
    overall_brier = brier.sum(axis=1) / np.clip(total_n, 1, None)
    score_rps = rps[:, 1] / np.clip(n[:, 1], 1, None)
    return {"macro_primary": macro, "choice_accuracy": choice_acc, "score_qwk": score_qwk,
            "noul_accuracy": noul_acc, "overall_accuracy": overall_acc,
            "overall_nll": overall_nll, "overall_brier_soft": overall_brier,
            "score_rps": score_rps,
            "nll_choice": nll[:, 0] / np.clip(n[:, 0], 1, None),
            "nll_score": nll[:, 1] / np.clip(n[:, 1], 1, None),
            "nll_noul": nll[:, 2] / np.clip(n[:, 2], 1, None)}


def run_metrics_point(stats):
    # one-row stats -> a dict of scalar point estimates
    W = np.ones((1, stats["n"].shape[0]), dtype=np.float64)
    m = metrics_from_stats(stats, W)
    return {k: float(v[0]) for k, v in m.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--variant", default="perqtype_cal")
    ap.add_argument("--seed", type=int, default=20261220)
    args = ap.parse_args()
    data = load_all()
    decision_case_list = data["case_id"]
    cases = sorted(set(decision_case_list))
    case_lookup = {c: i for i, c in enumerate(cases)}
    decision_case = np.asarray([case_lookup[c] for c in decision_case_list], dtype=np.int64)
    n_cases = len(cases)
    K = int(data["k"].max())
    for gate, root in (("gate0b", ROOT / "results/gate0b_grid"), ("gate0c", ROOT / "results/gate0c_grid")):
        if not root.exists():
            continue
        rng = np.random.default_rng(args.seed)
        W = np.zeros((args.boot, n_cases), dtype=np.float32)
        for b in range(args.boot):
            idx = rng.integers(0, n_cases, size=n_cases)
            W[b] = np.bincount(idx, minlength=n_cases)
        runs = discover(gate, root)
        grouped = defaultdict(lambda: defaultdict(list))  # key -> seed -> stats
        for (scenario, seed, r, model), paths in runs.items():
            key = (scenario, r, model) if gate == "gate0c" else (scenario, model)
            idx, raw, tgt, mask, qty = combine(paths, args.variant, case_lookup, decision_case)
            if len(idx) != len(decision_case_list):
                print("SKIP incomplete", gate, scenario, seed, r, model, len(idx), flush=True)
                continue
            st = case_stats(idx, raw, tgt, mask, qty, decision_case, n_cases, K)
            grouped[key][seed].append(st)
        # save per-model averaged stats and bootstrap CIs
        out = {"gate": gate, "variant": args.variant, "boot": args.boot, "models": {}, "pairs": {}}
        model_arrays = {}
        for key, seedmap in sorted(grouped.items()):
            seed_stats = []
            for seed, st_list in seedmap.items():
                # a seed should have exactly one entry; extra seeds are separate
                seed_stats.extend(st_list)
            if not seed_stats:
                continue
            avg = avg_stats(seed_stats)
            point = run_metrics_point(avg)
            boot = metrics_from_stats(avg, W)
            ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boot.items()}
            key_str = "|".join(str(x) for x in key)
            out["models"][key_str] = {"key": list(key), "n_seed_runs": len(seed_stats),
                                      "point": point,
                                      "ci": ci,
                                      "bootstrap_mean": {k: float(np.mean(v)) for k, v in boot.items()}}
            model_arrays[key] = {'stats': avg, 'boot': boot}
        # Key paired contrasts
        pairs = []
        if gate == "gate0b":
            for scenario in ("full", "10", "25"):
                for a, b in [("full_linear", "native_tstar"), ("full_linear_nobase", "full_linear"),
                             ("full_mlp", "full_linear"), ("deepsets", "full_mlp"),
                             ("deepsets", "native_tstar"), ("rbf", "full_linear")]:
                    ka = (scenario, a); kb = (scenario, b)
                    if ka in model_arrays and kb in model_arrays:
                        pairs.append((ka, kb))
        else:
            for scenario in ("full", "10", "25"):
                for r in (8, 16, 32, 64):
                    for a, b in [("pqk", "pqk_noent"), ("pqk", "rbf_raw"),
                                 ("linear_phi", "linear_phi_noent"), ("rq", "rbf_raw")]:
                        if a == "rq":
                            continue
                        ka = (scenario, r, a); kb = (scenario, r, b)
                        if ka in model_arrays and kb in model_arrays:
                            pairs.append((ka, kb))
        for ka, kb in pairs:
            ma = model_arrays[ka]["boot"]; mb = model_arrays[kb]["boot"]
            diffs = {k: ma[k] - mb[k] for k in ma}
            rec = {"a": "|".join(str(x) for x in ka), "b": "|".join(str(x) for x in kb),
                   "point_diff": {k: float(ma[k].mean() - mb[k].mean()) for k in ma},
                   "ci95": {k: [float(np.percentile(diffs[k], 2.5)), float(np.percentile(diffs[k], 97.5))]
                            for k in diffs}}
            out["pairs"][f"{rec['a']}__vs__{rec['b']}"] = rec
        path = ROOT / "results" / f"{gate}_bootstrap_{args.variant}.json"
        path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("WROTE", path, "models", len(out["models"]), "pairs", len(out["pairs"]), flush=True)
    print("BOOTSTRAP_DONE", flush=True)


if __name__ == "__main__":
    main()
