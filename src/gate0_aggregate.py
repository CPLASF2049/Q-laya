"""Aggregate Gate 0b/0c grid OOF shards into per-seed and 10-seed summary metrics."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/QML-laya")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.metrics import metrics_for_records  # noqa: E402


def load_fold(path):
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def metrics_for_arrays(arr, variant="raw"):
    raw = torch.from_numpy(arr["raw"]).float()
    tgt = torch.from_numpy(arr["target"]).float()
    mask = torch.from_numpy(arr["mask"]).bool()
    qty = torch.from_numpy(arr["qtype"]).long()
    recs = []
    for i in range(raw.size(0)):
        ki = int(mask[i].sum().item())
        recs.append((int(qty[i]), raw[i, :ki].tolist(), tgt[i, :ki].tolist(), ki))
    return metrics_for_records(recs, [1.0, 1.0, 1.0])


def combine(fold_arrays, variant):
    idx = np.concatenate([a["decision_index"] for a in fold_arrays])
    raw = np.concatenate([a[variant] for a in fold_arrays], axis=0)
    tgt = np.concatenate([a["target"] for a in fold_arrays], axis=0)
    mask = np.concatenate([a["mask"] for a in fold_arrays], axis=0)
    qty = np.concatenate([a["qtype"] for a in fold_arrays], axis=0)
    order = np.argsort(idx)
    return {"decision_index": idx[order], "raw": raw[order], "target": tgt[order],
            "mask": mask[order], "qtype": qty[order]}


def flat_metrics(m):
    out = {"macro_primary": m["macro_primary"]}
    for k, v in m["overall"].items():
        if isinstance(v, (int, float)):
            out[f"overall_{k}"] = v
    for typ, d in m.get("by_type", {}).items():
        for k, v in d.items():
            if isinstance(v, (int, float)):
                out[f"{typ}_{k}"] = v
    return out


def main():
    all_summaries = {}
    for gate, root in (("gate0b", ROOT / "results/gate0b_grid"), ("gate0c", ROOT / "results/gate0c_grid")):
        if not root.exists():
            continue
        groups = defaultdict(dict)  # run key -> seed -> {variant: flat}
        per_seed_rows = []
        # reconstruct per (run key, seed) -> list of fold arrays
        runs = defaultdict(list)
        for fold_dir in sorted(root.glob("*/*/fold*")):
            scenario = fold_dir.parts[-3]
            seed = int(fold_dir.parts[-2].replace("seed", ""))
            if gate == "gate0b":
                for npz in fold_dir.glob("*.npz"):
                    runs[(scenario, npz.stem, seed)].append((fold_dir, load_fold(npz)))
            else:
                for rdir in fold_dir.glob("r*"):
                    if not rdir.is_dir():
                        continue
                    r = int(rdir.name[1:])
                    for npz in rdir.glob("*.npz"):
                        runs[(scenario, r, npz.stem, seed)].append((fold_dir, load_fold(npz)))
        for key, fold_list in sorted(runs.items()):
            fold_arrays = [a for _, a in fold_list]
            variants = {}
            for variant in ("raw", "global_cal", "perqtype_cal"):
                arr = combine(fold_arrays, variant)
                variants[variant] = flat_metrics(metrics_for_arrays(arr, variant))
            rec = {"key": list(key), "seed": key[-1], "n_folds": len(fold_arrays), "variants": variants}
            per_seed_rows.append(rec)
            run_key = key[:-1]
            groups[run_key].setdefault(key[-1], variants)
        # aggregate seed mean/std
        agg = []
        for run_key, seed_map in sorted(groups.items()):
            variants_out = {}
            for variant in ("raw", "global_cal", "perqtype_cal"):
                fields = list(next(iter(seed_map.values()))[variant].keys())
                out = {}
                for f in fields:
                    vals = [seed_map[s][variant][f] for s in seed_map]
                    out[f] = {"mean": float(np.mean(vals)),
                              "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                              "n_seeds": len(vals)}
                variants_out[variant] = out
            agg.append({"key": list(run_key), "n_seeds": len(seed_map), "variants": variants_out})
        outdir = ROOT / "results"; outdir.mkdir(parents=True, exist_ok=True)
        p1 = outdir / f"{gate}_grid_per_seed.json"
        p1.write_text(json.dumps(per_seed_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        p2 = outdir / f"{gate}_grid_summary.json"
        p2.write_text(json.dumps(agg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        all_summaries[gate] = agg
        print("WROTE", p1, len(per_seed_rows), p2, len(agg), flush=True)
    print("AGG_DONE", flush=True)


if __name__ == "__main__":
    main()
