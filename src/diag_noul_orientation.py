"""Check noul label orientation / AUROC on the cached base zero-shot logits."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/QML-laya")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def manual_auroc(y, score):
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    pos = score[y == 1]
    neg = score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # exact Mann-Whitney U with tie handling
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=np.float64)
    ranks[order] = np.arange(1, len(score) + 1, dtype=np.float64)
    s = score[order]
    # average ranks for ties
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s[j] == s[i]:
            j += 1
        if j > i + 1:
            ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    u = ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def check(split):
    c = torch.load(ROOT / "cache/trunk_features" / f"{split}.pt", map_location="cpu", weights_only=False)
    qtype = c["qtype"].numpy()
    k = c["k"].numpy()
    targets = c["targets"].numpy()
    native = c["native_logits"].numpy()
    offsets = c["offsets"].numpy()
    rows = []
    for i in np.flatnonzero(qtype == 2):
        ki = int(k[i])
        s, e = int(offsets[i]), int(offsets[i + 1])
        t = np.asarray(targets[s:e], dtype=np.float64)
        z = np.asarray(native[s:e], dtype=np.float64)
        if ki != 2:
            rows.append({"k": ki, "skip": True})
            continue
        gold = int(np.argmax(t))
        score = float(z[1] - z[0])
        rows.append({"gold": gold, "score": score, "target": t.tolist(), "logits": z.tolist()})
    valid = [r for r in rows if "gold" in r]
    y = np.array([r["gold"] for r in valid])
    s = np.array([r["score"] for r in valid])
    t = np.array([r["target"] for r in valid])
    acc = float(np.mean((s >= 0).astype(np.int64) == y))
    out = {
        "split": split,
        "n_noul": len(valid),
        "k_counts": {str(x): int(sum(1 for r in rows if r.get("k") == x)) for x in sorted(set(r.get("k") for r in rows))},
        "positive_rate_P(gold==true)": float(y.mean()),
        "mean_target_false": float(t[:, 0].mean()),
        "mean_target_true": float(t[:, 1].mean()),
        "target_entropy_mean": float(-(t * np.log(np.clip(t, 1e-12, 1.0))).sum(axis=1).mean()),
        "auroc": manual_auroc(y, s),
        "pearson_score_gold": float(np.corrcoef(s, y)[0, 1]),
        "raw_accuracy": acc,
        "inverted_accuracy": float(1.0 - acc),
        "score_mean": float(s.mean()), "score_std": float(s.std()),
        "target_examples": [r["target"] for r in valid[:3]],
    }
    return out


def main():
    out = {"train": check("train"), "dev": check("dev")}
    # combined
    labels = []
    scores = []
    for split in ("train", "dev"):
        c = torch.load(ROOT / "cache/trunk_features" / f"{split}.pt", map_location="cpu", weights_only=False)
        offsets = c["offsets"].numpy()
        ks = c["k"].numpy()
        targs = c["targets"].numpy()
        nats = c["native_logits"].numpy()
        for i in np.flatnonzero(c["qtype"].numpy() == 2):
            ki = int(ks[i])
            if ki != 2:
                continue
            a, b = int(offsets[i]), int(offsets[i + 1])
            t = np.asarray(targs[a:b], dtype=np.float64)
            z = np.asarray(nats[a:b], dtype=np.float64)
            labels.append(int(np.argmax(t)))
            scores.append(float(z[1] - z[0]))
    labels = np.array(labels); scores = np.array(scores)
    out["combined"] = {"n": len(labels), "positive_rate": float(labels.mean()), "auroc": manual_auroc(labels, scores),
                        "pearson": float(np.corrcoef(scores, labels)[0, 1]),
                        "accuracy": float(np.mean((scores >= 0).astype(np.int64) == labels))}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    path = ROOT / "results/gate0b/noul_orientation.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
