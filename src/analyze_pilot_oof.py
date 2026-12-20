"""Per-type / continuous metrics from Gate 0b and Gate 0c pilot OOF files."""
from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("/root/autodl-tmp/QML-laya")
sys.path.insert(0, str(ROOT))
from src.metrics import metrics_for_records  # noqa: E402


def load_gate0b():
    grouped = defaultdict(list)
    with gzip.open(ROOT / "results/gate0b/gate0b_oof.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            grouped[r["model"]].append((r["decision_index"], r))
    return grouped


def load_gate0c():
    grouped = defaultdict(list)
    with gzip.open(ROOT / "results/gate0c/gate0c_oof.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            grouped[(r["r"], r["model"])].append((r["decision_index"], r))
    return grouped


def summarize(rows):
    rows = [r for _, r in sorted(rows, key=lambda x: x[0])]
    return rows


def metric_summary(records):
    m = metrics_for_records(records, [1.0, 1.0, 1.0])
    out = {
        "macro_primary": m["macro_primary"],
        "overall_accuracy": m["overall"]["accuracy"],
    }
    for typ in ("choice", "score", "noul"):
        t = m["by_type"].get(typ, {})
        out[f"{typ}_accuracy"] = t.get("accuracy")
        out[f"{typ}_nll"] = t.get("nll")
        out[f"{typ}_brier"] = t.get("brier")
        out[f"{typ}_ece"] = t.get("ece")
        if typ == "score":
            out["score_qwk"] = t.get("qwk")
            out["score_mae"] = t.get("mae")
            out["score_rps"] = t.get("rps")
    return out


def main():
    out = {"gate0b": {}, "gate0c": {}}
    gb = load_gate0b()
    for model, rows in sorted(gb.items()):
        rows = summarize(rows)
        recs = [(r["qtype"], r["logits_cal"], r["target"], r["k"]) for r in rows]
        out["gate0b"][model] = metric_summary(recs)
    gc = load_gate0c()
    for (r, model), rows in sorted(gc.items()):
        rows = summarize(rows)
        recs = [(x["qtype"], x["logits"], x["target"], x["k"]) for x in rows]
        out["gate0c"][f"r{r}_{model}"] = metric_summary(recs)
    for split, d in out.items():
        path = ROOT / "results" / ("gate0b" if split == "gate0b" else "gate0c") / f"{split}_pilot_breakdown.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("WROTE", path)
    for model, d in out["gate0b"].items():
        print("G0B", model, {k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()})
    for name, d in out["gate0c"].items():
        print("G0C", name, {k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()})


if __name__ == "__main__":
    main()
