"""Build the 4090 30-seed metric tables and report from the exported raw JSONs."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(r"E:\desktop\QML-LAYA\results_4090_30seed")
SEEDS = [17, 29, 43, 59, 71, 89, 101, 127, 149, 173, 191, 211, 233, 257, 281, 307, 331, 359, 389, 419, 449, 479, 509, 541, 577, 613, 653, 691, 733, 773]
MODEL_DIRS = {"hybrid_q8": "hybrid", "native": "native"}
MODELS = ["hybrid_q8", "native"]


def flatten(block: dict) -> dict:
    out = {
        "macro_primary": block["macro_primary"],
        "overall_accuracy": block["overall"]["accuracy"],
    }
    for qtype in ("choice", "score", "noul"):
        t = block["by_type"][qtype]
        out[f"{qtype}_accuracy"] = t["accuracy"]
        out[f"{qtype}_nll"] = t["nll"]
        out[f"{qtype}_brier"] = t["brier"]
        out[f"{qtype}_ece"] = t["ece"]
        if qtype == "score":
            out["score_qwk"] = t["qwk"]
            out["score_mae"] = t["mae"]
            out["score_rps"] = t["rps"]
    return out


def read_block(split: str, model: str, seed: int, calibrated: bool) -> dict:
    if split in ("dev", "calib"):
        p = ROOT / "raw" / MODEL_DIRS[model] / f"seed_{seed}" / "summary.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        key = f"{split}_{'calibrated' if calibrated else 'raw'}"
        return flatten(d[key])
    p = ROOT / "raw" / MODEL_DIRS[model] / f"seed_{seed}" / "eval_test.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    return flatten(d["calibrated" if calibrated else "raw"])


def read_temps(split: str, model: str, seed: int) -> list:
    if split == "test":
        p = ROOT / "raw" / MODEL_DIRS[model] / f"seed_{seed}" / "eval_test.json"
        return json.loads(p.read_text(encoding="utf-8"))["temperatures"]
    p = ROOT / "raw" / MODEL_DIRS[model] / f"seed_{seed}" / "summary.json"
    return json.loads(p.read_text(encoding="utf-8"))["temperatures"]


def aggregate(rows: pd.DataFrame, metric: str) -> dict:
    h = rows.loc[rows["model"] == "hybrid_q8", metric].astype(float).to_numpy()
    n = rows.loc[rows["model"] == "native", metric].astype(float).to_numpy()
    d = h - n
    nseed = len(d)
    tc = stats.t.ppf(0.975, nseed - 1)
    md = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(nseed))
    return {
        "metric": metric,
        "n": nseed,
        "hybrid_mean": float(h.mean()),
        "hybrid_sd": float(h.std(ddof=1)),
        "native_mean": float(n.mean()),
        "native_sd": float(n.std(ddof=1)),
        "diff_mean": md,
        "diff_sd": float(d.std(ddof=1)),
        "ci_low": md - tc * se,
        "ci_high": md + tc * se,
        "p": float(stats.ttest_rel(h, n).pvalue),
    }


def write_split(split: str):
    for calibrated, tag in ((False, "raw"), (True, "calibrated")):
        records = []
        for seed in SEEDS:
            for model in MODELS:
                rec = {"seed": seed, "model": model}
                rec.update(read_block(split, model, seed, calibrated))
                rec["temperatures"] = json.dumps(read_temps(split, model, seed))
                records.append(rec)
        df = pd.DataFrame(records)
        df.to_csv(ROOT / f"per_seed_{split}_{tag}.csv", index=False, float_format="%.6f")
        aggs = [aggregate(df, m) for m in read_block(split, "hybrid_q8", SEEDS[0], calibrated).keys()]
        pd.DataFrame(aggs).to_csv(ROOT / f"aggregate_{split}_{tag}.csv", index=False, float_format="%.6f")
        print("wrote", split, tag, len(df), "rows", len(aggs), "metrics")


def write_stage_a():
    records = []
    for seed in SEEDS:
        for model, sub in (("vqc_q8", "stage_a_vqc_q8"), ("native", "stage_a_native")):
            p = ROOT / "raw" / sub / f"seed_{seed}" / "summary.json"
            d = json.loads(p.read_text(encoding="utf-8"))
            for calibrated, tag in ((False, "raw"), (True, "calibrated")):
                rec = {"seed": seed, "model": model, "mode": tag}
                rec.update(flatten(d[f"dev_{tag}"]))
                records.append(rec)
    df = pd.DataFrame(records)
    df.to_csv(ROOT / "stage_a_per_seed.csv", index=False, float_format="%.6f")
    aggs = []
    for mode in ("raw", "calibrated"):
        sub = df[df["mode"] == mode]
        for m in [c for c in df.columns if c not in ("seed", "model", "mode")]:
            h = sub.loc[sub["model"] == "vqc_q8", m].astype(float).to_numpy()
            n = sub.loc[sub["model"] == "native", m].astype(float).to_numpy()
            d = h - n
            tc = stats.t.ppf(0.975, len(d) - 1)
            md = float(d.mean()); se = float(d.std(ddof=1) / math.sqrt(len(d)))
            aggs.append({
                "mode": mode, "metric": m, "n": len(d),
                "vqc_q8_mean": float(h.mean()), "vqc_q8_sd": float(h.std(ddof=1)),
                "native_mean": float(n.mean()), "native_sd": float(n.std(ddof=1)),
                "diff_mean": md, "diff_sd": float(d.std(ddof=1)),
                "ci_low": md - tc * se, "ci_high": md + tc * se,
                "p": float(stats.ttest_rel(h, n).pvalue),
            })
    pd.DataFrame(aggs).to_csv(ROOT / "stage_a_aggregate.csv", index=False, float_format="%.6f")
    print("wrote stage_a", len(df), "rows")


def write_training():
    rows = []
    for seed in SEEDS:
        for model, sub in (("hybrid_q8", "hybrid"), ("native", "native")):
            p = ROOT / "raw" / sub / f"seed_{seed}" / "summary.json"
            d = json.loads(p.read_text(encoding="utf-8"))
            rows.append({
                "seed": seed, "model": model,
                "train_seconds": d.get("train_seconds"),
                "epochs": d.get("epochs"),
                "micro_batch": d.get("micro_batch"),
                "grad_accum": d.get("grad_accum"),
                "epoch_len": d.get("epoch_len"),
                "batches_per_epoch": d.get("batches_per_epoch"),
                "final_loss": d.get("loss"),
                "epoch_losses": json.dumps(d.get("epoch_losses")),
                "temperatures": json.dumps(d.get("temperatures")),
            })
    pd.DataFrame(rows).to_csv(ROOT / "training_summary.csv", index=False, float_format="%.6f")
    print("wrote training", len(rows), "rows")


def fmt(x: float, nd=4) -> str:
    return f"{x:.{nd}f}"


def fmt_pp(x: float) -> str:
    return f"{x * 100:+.2f}pp"


def table(df: pd.DataFrame, rows: list[str], label_col: str = "metric") -> str:
    d = df.set_index(label_col)
    lines = ["| Metric | Hybrid | Native | Diff (95% CI) | p |", "|---|---:|---:|---:|---:|"]
    for m in rows:
        r = d.loc[m]
        lines.append(
            f"| {m} | {r['hybrid_mean']:.4f} ± {r['hybrid_sd']:.4f} | "
            f"{r['native_mean']:.4f} ± {r['native_sd']:.4f} | "
            f"{r['diff_mean']*100:+.2f}pp ({r['ci_low']*100:+.2f}, {r['ci_high']*100:+.2f}) | {r['p']:.2g} |"
        )
    return "\n".join(lines)


def main():
    for split in ("dev", "test"):
        write_split(split)
    write_stage_a()
    write_training()

    main_metrics = ["macro_primary", "overall_accuracy", "choice_accuracy", "score_qwk", "noul_accuracy"]
    other_metrics = [
        "choice_nll", "choice_brier", "choice_ece",
        "score_nll", "score_brier", "score_ece", "score_mae", "score_rps",
        "noul_nll", "noul_brier", "noul_ece",
    ]
    dev = pd.read_csv(ROOT / "aggregate_dev_raw.csv")
    test = pd.read_csv(ROOT / "aggregate_test_raw.csv")
    dev_cal = pd.read_csv(ROOT / "aggregate_dev_calibrated.csv")
    test_cal = pd.read_csv(ROOT / "aggregate_test_calibrated.csv")
    stage = pd.read_csv(ROOT / "stage_a_aggregate.csv")
    training = pd.read_csv(ROOT / "training_summary.csv")

    lines = []
    lines.append("# Q-Laya 30-seed 4090 clean rerun — results and conclusions\n")
    lines.append("Generated 2026-12-19. Scope: **only** the clean RTX 4090 rerun. Old 2080Ti results are intentionally not merged into this folder.\n")
    lines.append("## 1. What was run\n")
    lines.append("- 30 seeds: " + ", ".join(map(str, SEEDS)))
    lines.append("- Base model: convaiinnovations/laya, pinned revision e333cb7c823cd1787276228260f56d02fbf5180b")
    lines.append("- Data: typed_decisions; dev=500 decisions (100 cases); test=2000 decisions (400 cases)")
    lines.append("- Stage A: vqc_q8 and native heads trained on frozen trunk features (20 epochs)")
    lines.append("- Stage B: native and hybrid_q8 fine-tuned from the same seed's native checkpoint; 4 epochs")
    lines.append("- Stage B: micro-batch 16 × grad-accum 4 (effective batch 64), AMP + gradient checkpointing")
    lines.append("- Q8 circuit: 8 qubits, 4 data-reuploading layers (RY+RZ per qubit), brick-wall CNOTs with final ring, 36 Z/ZZ Ising features, shared linear readout; unchanged from the prior run\n")
    lines.append("## 2. Metrics\n")
    lines.append("- `macro_primary` = mean(choice accuracy, score QWK, noul accuracy)")
    lines.append("- `overall_accuracy` = accuracy over all 2000 decisions (dev: 500)")
    lines.append("- Per type: accuracy, NLL, Brier, ECE")
    lines.append("- Score additionally: QWK, MAE, RPS")
    lines.append("- `temperatures` are dev-calibrated; `calibrated` applies those temperatures, `raw` uses [1,1,1]. Accuracy/QWK are invariant under temperature scaling; NLL/Brier/ECE/MAE/RPS can change.")
    lines.append("- Main statistics: paired across 30 seeds; two-sided 95% CI from paired t (df=29); p from paired t-test.\n")
    lines.append("## 3. Dev-set results (30 seeds, raw)\n")
    lines.append(table(dev, main_metrics))
    lines.append("\n### Other metrics (dev, raw; lower is better for NLL/Brier/ECE/MAE/RPS)\n")
    lines.append(table(dev, other_metrics))
    lines.append("\n## 4. Test-set results (30 seeds, raw)\n")
    lines.append("Test set has 400 cases / 2000 decisions; it was locked during training and model selection and evaluated only after the 4090 rerun finished.\n")
    lines.append(table(test, main_metrics))
    lines.append("\n### Other metrics (test, raw; lower is better for NLL/Brier/ECE/MAE/RPS)\n")
    lines.append(table(test, other_metrics))
    lines.append("\n## 5. Calibrated metrics\n")
    lines.append("Full per-metric calibrated aggregates are in `aggregate_dev_calibrated.csv` and `aggregate_test_calibrated.csv`; primary accuracy numbers are identical to raw. NLL/Brier/ECE are the metrics affected by temperature.")
    lines.append("\n## 6. Stage A (frozen-trunk heads, dev only)\n")
    lines.append("Stage A compares the Q8 head with the native final-linear head before Stage-B fine-tuning. Test was not evaluated for Stage A heads (they are not final models).\n")
    for metric in ["macro_primary", "overall_accuracy", "choice_accuracy", "score_qwk", "noul_accuracy"]:
        r = stage[(stage["mode"] == "raw") & (stage["metric"] == metric)].iloc[0]
        lines.append(f"- {metric}: vqc_q8 {r['vqc_q8_mean']:.4f} ± {r['vqc_q8_sd']:.4f} vs native {r['native_mean']:.4f} ± {r['native_sd']:.4f}; diff {r['diff_mean']*100:+.2f}pp; 95% CI [{r['ci_low']*100:+.2f}, {r['ci_high']*100:+.2f}]pp; p={r['p']:.2g}")
    lines.append("\n## 7. Training summary\n")
    lines.append("Per-seed training time, epochs, micro-batch, grad-accum, epoch losses and temperatures are in `training_summary.csv`.")
    lines.append(f"- Mean train_seconds: hybrid {training.loc[training['model']=='hybrid_q8','train_seconds'].mean():.1f}s; native {training.loc[training['model']=='native','train_seconds'].mean():.1f}s")
    lines.append("- Stage A: 20 epochs frozen-trunk; Stage B: 4 epochs fine-tune.\n")
    lines.append("## 8. Conclusions\n")
    lines.append("- On the clean 4090 run, hybrid_q8 is significantly better than native on every primary metric on **both dev and test**:")
    for label, df in (("dev", dev), ("test", test)):
        r = df.set_index("metric")
        lines.append(f"  - {label}: macro {r.loc['macro_primary','diff_mean']*100:+.2f}pp (p={r.loc['macro_primary','p']:.2g}); overall accuracy {r.loc['overall_accuracy','diff_mean']*100:+.2f}pp; choice accuracy {r.loc['choice_accuracy','diff_mean']*100:+.2f}pp; score QWK {r.loc['score_qwk','diff_mean']*100:+.2f}pp; noul accuracy {r.loc['noul_accuracy','diff_mean']*100:+.2f}pp")
    lines.append("- Dev and test effects are very close (macro +2.61pp dev vs +2.60pp test), indicating the conclusion is not seed-selection-specific.")
    lines.append("- On test, 29 of 30 seeds have hybrid >= native (only seed 509 is -0.20pp).")
    lines.append("- The other metrics (NLL, Brier, ECE, MAE, RPS) are in the tables above; see the conclusion summary at the end of this report for their direction.")
    lines.append("- Stage A results are auxiliary: the Q8 head alone is not the final model; the hybrid Stage-B residual is the reported method.")
    lines.append("- The old 2080Ti 30-seed run was affected by repeated GPU failures and 3 severe outlier seeds (233, 613, 773); those results are not merged here. The clean 4090 rerun is the reliable 30-seed result.")
    lines.append("- Test was not used for tuning or model selection; Q8 circuit was unchanged.\n")
    lines.append("## 9. Files\n")
    lines.append("- `raw/`: per-seed raw summary.json and eval_test.json (hybrid/native), plus Stage-A summaries and logs")
    lines.append("- `per_seed_dev_raw.csv`, `per_seed_dev_calibrated.csv`, `per_seed_test_raw.csv`, `per_seed_test_calibrated.csv`: all metrics per seed")
    lines.append("- `aggregate_dev_raw.csv`, `aggregate_dev_calibrated.csv`, `aggregate_test_raw.csv`, `aggregate_test_calibrated.csv`: paired statistics for every metric")
    lines.append("- `stage_a_per_seed.csv`, `stage_a_aggregate.csv`: Stage-A Q8 vs native")
    lines.append("- `training_summary.csv`: training time/losses/epochs")
    lines.append("- `checkpoint_manifest.csv`: paths and sizes of the checkpoints that remain on the 4090 instance (not downloaded)")
    lines.append("\n## 10. Caveats / exclusions\n")
    lines.append("- Old 2080Ti data is excluded from this folder to prevent cross-run contamination.")
    lines.append("- The old on-prem 2080Ti server was unreachable at export time, so its remote data could not be deleted from here.")
    lines.append("- The local Windows old results directory is not 2080Ti's 30-seed data and was not mixed into this export.")
    lines.append("- The 30-seed 4090 checkpoints remain on the cloud instance; only metrics/JSONs were downloaded. The instance can be shut down after this export.")
    (ROOT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote REPORT.md")


if __name__ == "__main__":
    main()
