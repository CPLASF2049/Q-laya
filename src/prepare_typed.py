"""Convert the official LocalLLaMA/typed-decisions parquet files into Laya JSONL rows.

The official benchmark has 1,200 train cases and 400 test cases, each case with
multiple questions across choice/score/noul.  We hold out a case-level dev and
calibration split from the train cases, stratified by workflow, so no state of a
case can appear in more than one of train/dev/calib.  The official test split is
left untouched for the final evaluation.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "typed_decisions"
OUT = ROOT / "data" / "typed_decisions_jsonl"
SEED = 20261214
DEV_CASES_PER_WORKFLOW = 25
CALIB_CASES_PER_WORKFLOW = 25


def parse_jsonish(value):
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return value
    return value


def normalize_row(row: dict, split: str) -> dict:
    return {
        "id": row["id"],
        "workflow": row["workflow"],
        "split": split,
        "state": parse_jsonish(row["state"]),
        "questions": parse_jsonish(row["questions"]),
        "gold": parse_jsonish(row["gold"]),
        "factors": parse_jsonish(row.get("factors")),
        "label_agreement": parse_jsonish(row.get("label_agreement")),
        "n_questions": int(row["n_questions"]),
    }


def decision_type_counts(rows: list[dict]) -> dict:
    counts = Counter()
    for row in rows:
        for q in row["questions"].values():
            counts[q["type"]] += 1
    return dict(counts)


def split_train_cases(frame: pd.DataFrame) -> tuple[list[dict], list[dict], list[dict]]:
    rng = random.Random(SEED)
    train_ids: list[str] = []
    dev_ids: list[str] = []
    calib_ids: list[str] = []
    for workflow, group in frame.groupby("workflow", sort=True):
        ids = sorted(group["id"].astype(str).tolist())
        if len(ids) != 300:
            raise ValueError(f"unexpected case count for {workflow}: {len(ids)}")
        rng.shuffle(ids)
        dev_ids.extend(ids[:DEV_CASES_PER_WORKFLOW])
        calib_ids.extend(ids[DEV_CASES_PER_WORKFLOW:DEV_CASES_PER_WORKFLOW + CALIB_CASES_PER_WORKFLOW])
        train_ids.extend(ids[DEV_CASES_PER_WORKFLOW + CALIB_CASES_PER_WORKFLOW:])
    # Restore a stable case-ID order within each split.
    train_ids.sort()
    dev_ids.sort()
    calib_ids.sort()
    return train_ids, dev_ids, calib_ids


def write_jsonl(path: Path, rows: list[dict]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
    path.write_text(text, encoding="utf-8")
    return {
        "path": str(path),
        "cases": len(rows),
        "decisions": sum(len(row["questions"]) for row in rows),
        "types": decision_type_counts(rows),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main() -> None:
    train_frame = pd.read_parquet(RAW / "train.parquet")
    test_frame = pd.read_parquet(RAW / "test.parquet")
    if sorted(train_frame["workflow"].unique()) != sorted(test_frame["workflow"].unique()):
        raise ValueError("train/test workflows differ")

    train_ids, dev_ids, calib_ids = split_train_cases(train_frame)
    train_map = {str(row["id"]): row for _, row in train_frame.iterrows()}
    test_map = {str(row["id"]): row for _, row in test_frame.iterrows()}
    if len(train_ids) != 1000 or len(dev_ids) != 100 or len(calib_ids) != 100:
        raise ValueError("unexpected split sizes")

    splits = {
        "train": [normalize_row(train_map[i], "train") for i in train_ids],
        "dev": [normalize_row(train_map[i], "dev") for i in dev_ids],
        "calib": [normalize_row(train_map[i], "calib") for i in calib_ids],
        "test": [normalize_row(row, "test") for _, row in test_frame.sort_values("id").iterrows()],
    }

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": "LocalLLaMA/typed-decisions",
        "source_revision": "1d1b030867a4c6c921bd257965c66d0c96c6abce",
        "seed": SEED,
        "dev_cases_per_workflow": DEV_CASES_PER_WORKFLOW,
        "calib_cases_per_workflow": CALIB_CASES_PER_WORKFLOW,
        "splits": {},
        "leakage": "case-level by source row id; dev/calib/train are disjoint sets of cases",
    }
    for name, rows in splits.items():
        manifest["splits"][name] = write_jsonl(OUT / f"{name}.jsonl", rows)
        print(name, manifest["splits"][name]["cases"], "cases",
              manifest["splits"][name]["decisions"], "decisions",
              manifest["splits"][name]["types"], flush=True)

    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    print("WROTE", OUT, flush=True)


if __name__ == "__main__":
    main()
