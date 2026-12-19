"""Case-level bootstrap and paired comparisons for typed-decision test records.

The test set has 400 cases, each with 5 decisions.  The case is the resampling
unit: each bootstrap replicate gives each case a multinomial count from 400
with-replacement case draws and retains all 5 decisions of that case.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

SEEDS = [17, 29, 43, 59, 71, 89, 101, 127, 149, 173, 191, 211, 233, 257, 281, 307,
         331, 359, 389, 419, 449, 479, 509, 541, 577, 613, 653, 691, 733, 773]
N_BINS = 15
BOOTSTRAP_SEED = 20261219
METRICS = [
    "macro_primary", "overall_accuracy", "overall_nll", "overall_soft", "overall_brier_soft", "overall_ece",
    "choice_accuracy", "choice_nll", "choice_brier", "choice_soft", "choice_ece",
    "score_accuracy", "score_qwk", "score_nll", "score_brier", "score_soft", "score_ece", "score_mae", "score_rps",
    "noul_accuracy", "noul_nll", "noul_brier", "noul_soft", "noul_ece",
    "workflow_agent_trace_observability_accuracy", "workflow_customer_service_accuracy",
    "workflow_invoice_processing_accuracy", "workflow_security_incidents_accuracy",
]
WORKFLOWS = ["agent_trace_observability", "customer_service", "invoice_processing", "security_incidents"]
CONTROL_MODELS = ["hybrid_mlp", "hybrid_linear"]


def _softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def load_records(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _config_temperature(config: dict[str, Any], qtype: int, k: int) -> float:
    by = config.get("temperature_by_options") or {}
    if by:
        size = "2" if k <= 2 else "3-5" if k <= 5 else "6-10" if k <= 10 else "11+"
        name = {0: "choice", 1: "score", 2: "noul"}[int(qtype)]
        key = f"{name}:{size}"
        if key in by:
            return float(by[key])
    return float((config.get("temperatures") or [1.0, 1.0, 1.0])[int(qtype)])


def _brier_bin(conf: float) -> int:
    # The historical metric uses lower-inclusive bins: (0, 1/15] -> bin 0.
    return int(np.clip(np.ceil(conf * N_BINS) - 1, 0, N_BINS - 1))


class CaseStats:
    def __init__(self, records: Sequence[dict[str, Any]], config: dict[str, Any]):
        self.records = list(records)
        self.case_ids = []
        seen = set()
        for r in self.records:
            c = r["case_id"]
            if c not in seen:
                seen.add(c)
                self.case_ids.append(c)
        self.n_cases = len(self.case_ids)
        self.case_index = {c: i for i, c in enumerate(self.case_ids)}
        self.case_workflow = [None] * self.n_cases
        for r in self.records:
            self.case_workflow[self.case_index[r["case_id"]]] = r["workflow"]
        self.workflow_index = {w: i for i, w in enumerate(WORKFLOWS)}
        C = self.n_cases
        self.n_all = np.zeros(C)
        self.correct_all = np.zeros(C)
        self.nll_all = np.zeros(C)
        self.soft_all = np.zeros(C)
        self.brier_soft_all = np.zeros(C)
        self.n_t = np.zeros((C, 3))
        self.correct_t = np.zeros((C, 3))
        self.nll_t = np.zeros((C, 3))
        self.brier_t = np.zeros((C, 3))
        self.soft_t = np.zeros((C, 3))
        self.brier_soft_t = np.zeros((C, 3))
        self.mae_t = np.zeros((C, 3))
        self.rps_t = np.zeros((C, 3))
        self.ece_n = np.zeros((C, 3, N_BINS))
        self.ece_correct = np.zeros((C, 3, N_BINS))
        self.ece_conf = np.zeros((C, 3, N_BINS))
        self.ece_n_all = np.zeros((C, N_BINS))
        self.ece_correct_all = np.zeros((C, N_BINS))
        self.ece_conf_all = np.zeros((C, N_BINS))
        self.wf_n = np.zeros((C, len(WORKFLOWS)))
        self.wf_correct = np.zeros((C, len(WORKFLOWS)))
        self.n_score = np.zeros(C)
        self.qwk_conf = None
        self.K = None
        score = [r for r in self.records if int(r["qtype"]) == 1]
        if score:
            self.K = max(int(r["k"]) for r in score)
            self.qwk_conf = np.zeros((C, self.K * self.K))
        for r in self.records:
            ci = self.case_index[r["case_id"]]
            q = int(r["qtype"])
            k = int(r["k"])
            z = np.asarray(r["logits"][:k], dtype=np.float64)
            t = np.asarray(r["target"][:k], dtype=np.float64)
            T = max(_config_temperature(config, q, k), 1e-6)
            p = _softmax(z / T)
            pred = int(np.argmax(p))
            gold = int(np.argmax(t))
            correct = float(pred == gold)
            nll = float(-np.sum(t * np.log(np.clip(p, 1e-12, 1.0))))
            soft = float(np.sum(p * t))
            brier_soft = float(np.sum((p - t) ** 2))
            brier = float((p[1] - t[1]) ** 2) if q == 2 else brier_soft
            conf = float(p.max())
            self.n_all[ci] += 1
            self.correct_all[ci] += correct
            self.nll_all[ci] += nll
            self.soft_all[ci] += soft
            self.brier_soft_all[ci] += brier_soft
            self.n_t[ci, q] += 1
            self.correct_t[ci, q] += correct
            self.nll_t[ci, q] += nll
            self.brier_t[ci, q] += brier
            self.soft_t[ci, q] += soft
            self.brier_soft_t[ci, q] += brier_soft
            if q == 1:
                exp_p = float(np.sum(np.arange(k) * p))
                exp_t = float(np.sum(np.arange(k) * t))
                self.mae_t[ci, q] += abs(exp_p - exp_t)
                if k > 1:
                    cp = np.cumsum(p)[:-1]
                    ct = np.cumsum(t)[:-1]
                    self.rps_t[ci, q] += float(np.mean((cp - ct) ** 2))
                    self.n_score[ci] += 1
                self.qwk_conf[ci, gold * self.K + pred] += 1
            b = _brier_bin(conf)
            self.ece_n[ci, q, b] += 1
            self.ece_correct[ci, q, b] += correct
            self.ece_conf[ci, q, b] += conf
            self.ece_n_all[ci, b] += 1
            self.ece_correct_all[ci, b] += correct
            self.ece_conf_all[ci, b] += conf
            wf = self.workflow_index[str(r["workflow"])]
            self.wf_n[ci, wf] += 1
            self.wf_correct[ci, wf] += correct

    @staticmethod
    def _div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        out = np.full(a.shape, np.nan, dtype=np.float64)
        mask = b > 0
        out[mask] = a[mask] / b[mask]
        return out

    def evaluate(self, weights: np.ndarray) -> dict[str, np.ndarray]:
        W = np.asarray(weights, dtype=np.float64)
        B = W.shape[0]
        N_all = W @ self.n_all
        out: dict[str, np.ndarray] = {}
        out["overall_accuracy"] = self._div(W @ self.correct_all, N_all)
        out["overall_nll"] = self._div(W @ self.nll_all, N_all)
        out["overall_soft"] = self._div(W @ self.soft_all, N_all)
        out["overall_brier_soft"] = self._div(W @ self.brier_soft_all, N_all)
        ece_all_n = (W @ self.ece_n_all.reshape(self.n_cases, -1)).reshape(B, N_BINS)
        ece_all_c = (W @ self.ece_correct_all.reshape(self.n_cases, -1)).reshape(B, N_BINS)
        ece_all_f = (W @ self.ece_conf_all.reshape(self.n_cases, -1)).reshape(B, N_BINS)
        out["overall_ece"] = np.sum(np.abs(ece_all_c - ece_all_f), axis=1) / N_all

        N_t = W @ self.n_t
        names = ["choice", "score", "noul"]
        correct_t = W @ self.correct_t
        nll_t = W @ self.nll_t
        brier_t = W @ self.brier_t
        soft_t = W @ self.soft_t
        ece_n = (W @ self.ece_n.reshape(self.n_cases, -1)).reshape(B, 3, N_BINS)
        ece_c = (W @ self.ece_correct.reshape(self.n_cases, -1)).reshape(B, 3, N_BINS)
        ece_f = (W @ self.ece_conf.reshape(self.n_cases, -1)).reshape(B, 3, N_BINS)
        ece_t = np.sum(np.abs(ece_c - ece_f), axis=2) / N_t
        for j, name in enumerate(names):
            out[f"{name}_accuracy"] = self._div(correct_t[:, j], N_t[:, j])
            out[f"{name}_nll"] = self._div(nll_t[:, j], N_t[:, j])
            out[f"{name}_brier"] = self._div(brier_t[:, j], N_t[:, j])
            out[f"{name}_soft"] = self._div(soft_t[:, j], N_t[:, j])
            out[f"{name}_ece"] = ece_t[:, j]
        out["score_mae"] = self._div(W @ self.mae_t[:, 1], N_t[:, 1])
        out["score_rps"] = self._div(W @ self.rps_t[:, 1], N_t[:, 1])
        if self.K and self.K > 1:
            conf = (W @ self.qwk_conf).reshape(B, self.K, self.K)
            N_s = W @ self.n_score
            row = conf.sum(axis=2)
            col = conf.sum(axis=1)
            idx = np.arange(self.K)
            w = ((idx[:, None] - idx[None, :]) ** 2) / float((self.K - 1) ** 2)
            observed = np.sum(conf * w[None, :, :], axis=(1, 2)) / N_s
            expected = np.sum(row[:, :, None] * col[:, None, :] * w[None, :, :], axis=(1, 2)) / (N_s ** 2)
            out["score_qwk"] = np.where(expected > 0, 1.0 - observed / expected, np.nan)
        else:
            out["score_qwk"] = np.full(B, np.nan)
        out["macro_primary"] = (out["choice_accuracy"] + out["score_qwk"] + out["noul_accuracy"]) / 3.0
        N_wf = W @ self.wf_n
        correct_wf = W @ self.wf_correct
        for j, wf in enumerate(WORKFLOWS):
            out[f"workflow_{wf}_accuracy"] = self._div(correct_wf[:, j], N_wf[:, j])
        return out


def load_model(path: Path, config: dict[str, Any]) -> CaseStats:
    return CaseStats(load_records(path), config)


def make_weights(n_cases: int, B: int, seed: int = BOOTSTRAP_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_cases, np.full(n_cases, 1.0 / n_cases), size=B).astype(np.float64)


def ci(draws: np.ndarray, point: np.ndarray | float) -> tuple[float, float, float]:
    d = np.asarray(draws, dtype=np.float64)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return float("nan"), float("nan"), float("nan")
    return (float(point), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)))


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/QML-laya"))
    ap.add_argument("--native-root", type=Path, default=Path("/root/QML-laya-native"))
    ap.add_argument("--out-dir", type=Path, default=Path("/root/autodl-tmp/QML-laya/results/supplement"))
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--config", choices=["raw", "cal"], default="cal")
    ap.add_argument("--official-refit", type=Path, default=None)
    ap.add_argument("--include-controls", action="store_true", default=False)
    args = ap.parse_args()
    root = args.root
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    # Load configurations from the eval JSONs (seeds use saved calibration; official uses refit).
    configs: dict[tuple[str, int | None], dict[str, Any]] = {}
    core_models = ["hybrid_q8", "native"]
    models = core_models + (CONTROL_MODELS if args.include_controls else [])
    for model in models:
        for seed in SEEDS:
            if model == "hybrid_q8":
                run = root / "results" / "q_laya_hybrid" / "hybrid_q8" / f"seed_{seed}"
            elif model == "native":
                run = args.native_root / "results" / "stage_b" / "native" / f"seed_{seed}"
            else:
                run = root / "results" / "stage_b_controls" / model / f"seed_{seed}"
            meta = json.loads((run / "eval_test.json").read_text(encoding="utf-8"))
            config = {"temperatures": [1.0, 1.0, 1.0]} if args.config == "raw" else {"temperatures": meta["temperatures"]}
            configs[(model, seed)] = config
    for name, path in [("official", root / "results" / "official_laya" / "eval_test.json")]:
        meta = json.loads(path.read_text(encoding="utf-8"))
        if args.config == "raw":
            config = {"temperatures": [1.0, 1.0, 1.0]}
        elif name == "official" and args.official_refit and args.official_refit.exists():
            config = json.loads(args.official_refit.read_text(encoding="utf-8"))
        else:
            config = {"temperatures": meta["temperatures"], "temperature_by_options": meta.get("temperature_by_options")}
        configs[(name, None)] = config
    # Build stats and a common case draw.
    stats: dict[tuple[str, int | None], CaseStats] = {}
    for model in models:
        for seed in SEEDS:
            if model == "hybrid_q8":
                run = root / "results" / "q_laya_hybrid" / "hybrid_q8" / f"seed_{seed}"
            elif model == "native":
                run = args.native_root / "results" / "stage_b" / "native" / f"seed_{seed}"
            else:
                run = root / "results" / "stage_b_controls" / model / f"seed_{seed}"
            stats[(model, seed)] = load_model(run / "eval_test_records.jsonl.gz", configs[(model, seed)])
    stats[("official", None)] = load_model(root / "results" / "official_laya" / "eval_test_records.jsonl.gz",
                                           configs[("official", None)])
    n_cases = next(iter(stats.values())).n_cases
    W = make_weights(n_cases, args.B)
    pointW = np.ones((1, n_cases))
    draws: dict[tuple[str, int | None], dict[str, np.ndarray]] = {}
    points: dict[tuple[str, int | None], dict[str, np.ndarray]] = {}
    for key, st in stats.items():
        points[key] = st.evaluate(pointW)
        draws[key] = st.evaluate(W)
    rows = []
    for (model, seed), pt in points.items():
        if seed is None:
            continue
        for metric in METRICS:
            p, lo, hi = ci(draws[(model, seed)][metric], float(pt[metric][0]))
            rows.append({"model": model, "seed": seed, "metric": metric, "point": p, "ci_low": lo, "ci_high": hi})
    write_csv(out / f"per_seed_{args.config}.csv", rows)
    # 30-seed mean trajectories.
    mean_rows = []
    mean_draws: dict[str, np.ndarray] = {}
    for model in models:
        for metric in METRICS:
            arr = np.stack([draws[(model, s)][metric] for s in SEEDS], axis=0)
            mdraw = np.mean(arr, axis=0)
            mpoint = float(np.mean([float(points[(model, s)][metric][0]) for s in SEEDS]))
            mean_draws[f"{model}:{metric}"] = mdraw
            p, lo, hi = ci(mdraw, mpoint)
            mean_rows.append({"model": model, "metric": metric, "point_mean": p, "ci_low": lo, "ci_high": hi, "n_seeds": len(SEEDS)})
    # Official single-model bootstrap.
    for metric in METRICS:
        p, lo, hi = ci(draws[("official", None)][metric], float(points[("official", None)][metric][0]))
        mean_rows.append({"model": "official", "metric": metric, "point_mean": p, "ci_low": lo, "ci_high": hi, "n_seeds": 1})
    write_csv(out / f"mean_{args.config}.csv", mean_rows)
    # Paired 30-seed mean differences (same W).
    paired_rows = []
    for metric in METRICS:
        arr = np.stack([draws[("hybrid_q8", s)][metric] - draws[("native", s)][metric] for s in SEEDS], axis=0)
        mdraw = np.mean(arr, axis=0)
        mpoint = float(np.mean([float(points[("hybrid_q8", s)][metric][0]) - float(points[("native", s)][metric][0]) for s in SEEDS]))
        p, lo, hi = ci(mdraw, mpoint)
        paired_rows.append({"comparison": "hybrid_q8-native", "seed": "mean", "metric": metric, "point_mean_diff": p, "ci_low": lo, "ci_high": hi})
        for i, seed in enumerate(SEEDS):
            d = draws[("hybrid_q8", seed)][metric] - draws[("native", seed)][metric]
            pp, l, h = ci(d, float(points[("hybrid_q8", seed)][metric][0]) - float(points[("native", seed)][metric][0]))
            paired_rows.append({"comparison": "hybrid_q8-native", "seed": seed, "metric": metric, "point_mean_diff": pp, "ci_low": l, "ci_high": h})
    write_csv(out / f"paired_hybrid_native_{args.config}.csv", paired_rows)
    if args.include_controls:
        control_rows = []
        for control in CONTROL_MODELS:
            for metric in METRICS:
                arr = np.stack([draws[("hybrid_q8", s)][metric] - draws[(control, s)][metric] for s in SEEDS], axis=0)
                mdraw = np.mean(arr, axis=0)
                mpoint = float(np.mean([float(points[("hybrid_q8", s)][metric][0]) - float(points[(control, s)][metric][0]) for s in SEEDS]))
                p, lo, hi = ci(mdraw, mpoint)
                control_rows.append({"comparison": f"hybrid_q8-{control}", "seed": "mean", "metric": metric, "point_mean_diff": p, "ci_low": lo, "ci_high": hi})
                for seed in SEEDS:
                    d = draws[("hybrid_q8", seed)][metric] - draws[(control, seed)][metric]
                    pp, l, h = ci(d, float(points[("hybrid_q8", seed)][metric][0]) - float(points[(control, seed)][metric][0]))
                    control_rows.append({"comparison": f"hybrid_q8-{control}", "seed": seed, "metric": metric, "point_mean_diff": pp, "ci_low": l, "ci_high": h})
        write_csv(out / f"paired_controls_{args.config}.csv", control_rows)
    # Official paired comparisons, each seed, same W.
    official_rows = []
    for model in ["hybrid_q8", "native"]:
        for metric in METRICS:
            arr = np.stack([draws[(model, s)][metric] - draws[("official", None)][metric] for s in SEEDS], axis=0)
            mdraw = np.mean(arr, axis=0)
            mpoint = float(np.mean([float(points[(model, s)][metric][0]) - float(points[("official", None)][metric][0]) for s in SEEDS]))
            p, lo, hi = ci(mdraw, mpoint)
            official_rows.append({"comparison": f"{model}-official", "seed": "mean", "metric": metric, "point_mean_diff": p, "ci_low": lo, "ci_high": hi})
            for i, seed in enumerate(SEEDS):
                d = draws[(model, seed)][metric] - draws[("official", None)][metric]
                pp, l, h = ci(d, float(points[(model, seed)][metric][0]) - float(points[("official", None)][metric][0]))
                official_rows.append({"comparison": f"{model}-official", "seed": seed, "metric": metric, "point_mean_diff": pp, "ci_low": l, "ci_high": h})
    write_csv(out / f"paired_official_{args.config}.csv", official_rows)
    print("BOOTSTRAP_DONE", args.config, args.B, n_cases, flush=True)


if __name__ == "__main__":
    main()
