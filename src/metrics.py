"""Metrics for the shared typed-decision head.

Primary metrics follow the project plan:
  choice: Accuracy (plus Brier/NLL/ECE)
  score:  QWK (plus MAE/RPS/NLL/ECE)
  noul:   Accuracy (plus Brier/NLL/ECE)
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np
from sklearn.metrics import cohen_kappa_score

QTYPE_NAMES = {0: "choice", 1: "score", 2: "noul"}


def _softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def _ece(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float | None:
    if len(conf) < 2:
        return None
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        n = int(mask.sum())
        if n:
            total += (n / len(conf)) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(total)


def _binary_brier(p: np.ndarray, t: np.ndarray) -> float:
    return float(((p[1] - t[1]) ** 2).mean()) if len(p) else float("nan")


def _temp_bucket(qtype: int, k: int) -> str:
    size = "2" if k <= 2 else "3-5" if k <= 5 else "6-10" if k <= 10 else "11+"
    return f"{QTYPE_NAMES[int(qtype)]}:{size}"


def metrics_for_records(records: Sequence[tuple[int, Any, Any, int]],
                        temperatures: Sequence[float] | None = None,
                        temperature_by_options: dict[str, float] | None = None,
                        workflows: Sequence[str] | None = None) -> dict[str, Any]:
    """Compute per-type, overall and workflow metrics for decision records.

    The target may be a one-hot distribution or a teacher distribution.
    QWK uses the argmax of both distributions; MAE uses the expected level;
    RPS uses the cumulative distribution.

    ``soft_accuracy`` is the official Laya definition: the mean inner product
    of the predicted and target probability distributions over all decisions.
    ``brier_soft`` is the mean squared L2 distance between those distributions.
    Per-type ``brier`` remains the historical definition (binary for noul).
    """
    temps = list(temperatures) if temperatures is not None else [1.0, 1.0, 1.0]
    by_options = dict(temperature_by_options or {})
    if workflows is not None and len(workflows) != len(records):
        raise ValueError(f"workflows length {len(workflows)} != records {len(records)}")
    buckets: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
    workflow_rows: dict[str, list[dict[str, Any]]] = {}
    all_rows: list[dict[str, Any]] = []
    for i, (qtype, logits, target, k) in enumerate(records):
        qtype = int(qtype)
        z = np.asarray(logits[:k], dtype=np.float64)
        t = np.asarray(target[:k], dtype=np.float64)
        T = by_options.get(_temp_bucket(qtype, int(k)), temps[qtype])
        p = _softmax(z / max(float(T), 1e-6))
        pred = int(np.argmax(p))
        gold = int(np.argmax(t))
        correct = float(pred == gold)
        nll = float(-np.sum(t * np.log(np.clip(p, 1e-12, 1.0))))
        soft = float(np.sum(p * t))
        brier_soft = float(np.sum((p - t) ** 2))
        if qtype == 2:
            brier = float((p[1] - t[1]) ** 2)
        else:
            brier = brier_soft
        item = {"p": p, "t": t, "k": int(k), "qtype": qtype, "pred": pred, "gold": gold,
                "correct": correct, "nll": nll, "soft": soft, "brier": brier,
                "brier_soft": brier_soft, "conf": float(p.max())}
        buckets[qtype].append(item)
        all_rows.append(item)
        if workflows is not None:
            workflow_rows.setdefault(str(workflows[i]), []).append(item)

    def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "items": len(rows),
            "accuracy": float(np.mean([r["correct"] for r in rows])) if rows else None,
            "nll": float(np.mean([r["nll"] for r in rows])) if rows else None,
            "soft_accuracy": float(np.mean([r["soft"] for r in rows])) if rows else None,
            "brier_soft": float(np.mean([r["brier_soft"] for r in rows])) if rows else None,
            "ece": _ece(np.array([r["conf"] for r in rows]), np.array([r["correct"] for r in rows]))
            if len(rows) >= 2 else None,
        }

    by_type: dict[str, Any] = {}
    for qt, name in QTYPE_NAMES.items():
        rows = buckets[qt]
        if not rows:
            continue
        entry: dict[str, Any] = summary(rows)
        entry["brier"] = float(np.mean([r["brier"] for r in rows]))
        if qt == 1:
            y_true = [r["gold"] for r in rows]
            y_pred = [r["pred"] for r in rows]
            labels = list(range(max(r["k"] for r in rows)))
            entry["qwk"] = float(cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=labels))
            entry["mae"] = float(np.mean([
                abs(float(np.sum(np.arange(r["k"]) * r["p"])) -
                    float(np.sum(np.arange(r["k"]) * r["t"])))
                for r in rows
            ]))
            rps = []
            for r in rows:
                k = r["k"]
                if k <= 1:
                    continue
                cp = np.cumsum(r["p"])[:-1]
                ct = np.cumsum(r["t"])[:-1]
                rps.append(float(np.mean((cp - ct) ** 2)))
            entry["rps"] = float(np.mean(rps)) if rps else None
        by_type[name] = entry

    primary = {}
    if "choice" in by_type:
        primary["choice"] = by_type["choice"]["accuracy"]
    if "score" in by_type:
        primary["score"] = by_type["score"]["qwk"]
    if "noul" in by_type:
        primary["noul"] = by_type["noul"]["accuracy"]
    macro_primary = float(np.mean(list(primary.values()))) if primary else None
    overall = summary(all_rows)
    out: dict[str, Any] = {
        "overall": overall, "by_type": by_type, "macro_primary": macro_primary,
        "temperatures": [float(x) for x in temps],
    }
    if workflows is not None:
        out["by_workflow"] = {name: summary(rows) for name, rows in sorted(workflow_rows.items())}
    return out


def metrics_for_type(records: Sequence[tuple[int, Any, Any, int]], qtype: int,
                     temperature: float | None = None) -> dict[str, Any]:
    sub = [r for r in records if int(r[0]) == qtype]
    temps = [1.0, 1.0, 1.0]
    if temperature is not None:
        temps[qtype] = float(temperature)
    out = metrics_for_records(sub, temps)
    name = QTYPE_NAMES[qtype]
    return out["by_type"].get(name, {"items": 0})
