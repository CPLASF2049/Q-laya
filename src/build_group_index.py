"""Build (case_id, question_id) grouping sidecar for the frozen trunk feature caches."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
ROOT = Path("/root/autodl-tmp/QML-laya")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    out = {}
    for split in ("train", "dev", "calib", "test"):
        cache_path = ROOT / "cache/trunk_features" / f"{split}.pt"
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        rows = [json.loads(line) for line in (ROOT / "data/typed_decisions_jsonl" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        qids = []
        for row in rows:
            gold = row.get("gold") or {}
            expected = row.get("expected") or {}
            for qid in row.get("questions", {}):
                if qid in gold or qid in expected:
                    qids.append(qid)
        if len(qids) != len(cache["case_id"]):
            raise RuntimeError(f"{split}: qids {len(qids)} != decisions {len(cache['case_id'])}")
        cases = sorted(set(cache["case_id"]))
        case_map = {c: i for i, c in enumerate(cases)}
        qpairs = sorted({(c, q) for c, q in zip(cache["case_id"], qids)})
        qmap = {p: i for i, p in enumerate(qpairs)}
        case_group = torch.tensor([case_map[c] for c in cache["case_id"]], dtype=torch.long)
        question_group = torch.tensor([qmap[(c, q)] for c, q in zip(cache["case_id"], qids)], dtype=torch.long)
        group_index = {f"{c}::{q}": i for i, (c, q) in enumerate(zip(cache["case_id"], qids))}
        out[split] = {
            "question_id": qids,
            "case_group": case_group,
            "question_group": question_group,
            "group_index": group_index,
            "case_ids": cases,
            "question_pairs": qpairs,
        }
        print(split, "decisions", len(qids), "cases", len(cases), "question_pairs", len(qpairs), flush=True)
    path = ROOT / "cache/trunk_features/group_index.pt"
    torch.save(out, path)
    print("WROTE", path)


if __name__ == "__main__":
    main()
