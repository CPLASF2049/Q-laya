"""Recover per-fold calibration T from OOF raw/cal logits for selected models."""
from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/root/autodl-tmp/QML-laya")
sys.path.insert(0, str(ROOT))
from src.gate0b_ceiling import assign_folds, load_all  # noqa: E402

data = load_all()
folds = assign_folds(data["case_id"], data["workflow"], 5, 20261220)


def read_oof(path):
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
    return out


def t_of(r):
    raw = np.asarray(r["logits_raw"], dtype=np.float64)
    cal = np.asarray(r["logits_cal"] if "logits_cal" in r else r["logits"], dtype=np.float64)
    # cal = raw / T; use median ratio over options with nonzero |raw|
    mask = np.abs(raw) > 1e-8
    if not mask.any():
        return None
    return float(np.median(raw[mask] / cal[mask]))


for path, label, filt in (
    (ROOT / "results/gate0b/gate0b_oof.jsonl.gz", "gate0b_deepsets", lambda r: r["model"] == "deepsets"),
    (ROOT / "results/gate0b/gate0b_oof.jsonl.gz", "gate0b_full_mlp", lambda r: r["model"] == "full_mlp"),
    (ROOT / "results/gate0c/gate0c_oof.jsonl.gz", "gate0c_r64_linear_phi", lambda r: r["model"] == "linear_phi" and r["r"] == 64),
):
    rows = [r for r in read_oof(path) if filt(r)]
    by_fold = defaultdict(list)
    for r in rows:
        by_fold[int(folds[int(r["decision_index"])])].append(t_of(r))
    print(label, {f: round(float(np.median(v)), 6) for f, v in sorted(by_fold.items())}, flush=True)
