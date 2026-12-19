"""Helpers for saving per-decision evaluation records and split metadata."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch


def load_split_metadata(project_root: Path, split: str) -> tuple[list[str], list[str]]:
    """Return (case_id, workflow) aligned with items_from_rows(split.jsonl)."""
    path = Path(project_root) / "cache" / "trunk_features" / f"{split}.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    meta = torch.load(path, map_location="cpu", weights_only=False)
    return [str(x) for x in meta["case_id"]], [str(x) for x in meta["workflow"]]


def write_per_item_records(path: Path, records: Sequence[tuple[int, Any, Any, int]],
                           case_ids: Sequence[str], workflows: Sequence[str],
                           model: str, seed: int | None, split: str) -> None:
    """Write one JSON line per decision: raw logits, target, prediction and metadata."""
    if len(case_ids) != len(records) or len(workflows) != len(records):
        raise ValueError(
            f"metadata mismatch: records={len(records)} case_ids={len(case_ids)} "
            f"workflows={len(workflows)}"
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for i, (qtype, logits, target, k) in enumerate(records):
            k = int(k)
            z = np.asarray(logits[:k], dtype=np.float64)
            t = np.asarray(target[:k], dtype=np.float64)
            row = {
                "record_index": i,
                "model": model,
                "seed": seed,
                "split": split,
                "case_id": case_ids[i],
                "workflow": workflows[i],
                "qtype": int(qtype),
                "k": k,
                "logits": [float(x) for x in z],
                "target": [float(x) for x in t],
                "gold": int(np.argmax(t)),
                "pred": int(np.argmax(z)),
                "correct": int(np.argmax(z) == np.argmax(t)),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
