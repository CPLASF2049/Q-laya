"""Evaluate the official Laya typed-decisions checkpoint in the project harness."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LAYA_SOURCE = Path(os.environ.get("LAYA_SOURCE", "/home/ms26/q-laya-v0/source"))
sys.path.insert(0, str(LAYA_SOURCE))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from laya.train import calibration_records, items_from_rows, load_checkpoint, read_data, resolve_device  # noqa: E402
from metrics import metrics_for_records  # noqa: E402
from eval_records import load_split_metadata, write_per_item_records  # noqa: E402
from train_stage_a import fit_temperatures  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--official-dir", default="/root/autodl-tmp/QML-laya/model_official")
    ap.add_argument("--split", default="test", choices=["train", "dev", "calib", "test"])
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "official_laya")
    ap.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "typed_decisions_jsonl")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--fit-temps-out", type=Path, default=None,
                    help="On calib, fit per-type temperatures and write JSON here")
    args = ap.parse_args()

    model, tok, cfg = load_checkpoint(args.official_dir)
    device = resolve_device(args.device)
    model.to(device).eval()
    max_len = int(cfg.get("max_len", 512))
    head_max_len = int(cfg.get("head_max_len", 192))
    rows = read_data(str(args.data_dir / f"{args.split}.jsonl"))
    items, skipped = items_from_rows(tok, rows, max_len, head_max_len)
    records = calibration_records(model, tok, items, device, max_len, head_max_len,
                                  batch_size=args.batch_size)
    if args.fit_temps_out is not None:
        temps_refit = fit_temperatures(records)
        args.fit_temps_out.parent.mkdir(parents=True, exist_ok=True)
        args.fit_temps_out.write_text(json.dumps(
            {"temperatures": [float(x) for x in temps_refit]}, indent=2) + "\n", encoding="utf-8")
        print("REFIT_TEMPERATURES", temps_refit, "->", args.fit_temps_out, flush=True)
    case_ids, workflows = load_split_metadata(PROJECT_ROOT, args.split)
    base_temps = [float(x) for x in cfg.get("temperature", [1.0, 1.0, 1.0])]
    by_options = {str(k): float(v) for k, v in (cfg.get("temperature_by_options") or {}).items()}
    raw = metrics_for_records(records, [1.0, 1.0, 1.0], workflows=workflows)
    shipped = metrics_for_records(records, base_temps, temperature_by_options=by_options,
                                  workflows=workflows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / f"eval_{args.split}_records.jsonl.gz"
    write_per_item_records(records_path, records, case_ids, workflows, "official", None, args.split)
    out = {
        "head": "official", "seed": None, "split": args.split,
        "items": len(items), "skipped": skipped,
        "temperatures": base_temps, "temperature_by_options": by_options,
        "records_file": records_path.name,
        "raw": raw, "shipped": shipped,
    }
    out_path = out_dir / f"eval_{args.split}.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False), flush=True)
    print("WROTE", out_path, flush=True)


if __name__ == "__main__":
    main()
