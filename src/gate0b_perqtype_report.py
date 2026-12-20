"""Gate 0b per-qtype decomposition: 10-seed summaries plus bootstrap 95% CIs."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path("/root/autodl-tmp/QML-laya")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else None


def ms(d, field):
    v = d[field]
    return f"{v['mean']:.4f}±{v['std']:.4f}"


def ci_text(v, key):
    lo, hi = v["ci"][key]
    return f"{v['point'][key]:.4f} [{lo:.4f},{hi:.4f}]"


def main():
    summary = load_json(ROOT / "results/gate0b_grid_summary.json") or []
    boot = load_json(ROOT / "results/gate0b_bootstrap_perqtype_cal.json") or {}
    models = boot.get("models", {})
    pairs = boot.get("pairs", {})
    lines = ["# Gate 0b per-qtype decomposition (complete nested-CV grid)", "",
             "Per-qtype calibration, 5-fold case-level outer OOF, 10 seeds "
             "(deterministic full-data convex models: 1 seed, seed_std=0). "
             "Cells show 10-seed mean±std; bracket is case-level paired bootstrap 95% CI.", ""]
    csv_rows = []
    for scenario in ("full", "10", "25"):
        rows = [x for x in summary if x["key"][0] == scenario]
        if not rows:
            continue
        lines += [f"## Scenario {scenario}", "",
                  "| Model | seeds | Macro [CI] | ChoiceAcc [CI] | ScoreQWK [CI] | NoulAcc [CI] | NLL choice | NLL score | NLL noul |",
                  "|---|---:|---|---|---|---|---:|---:|---:|"]
        for x in sorted(rows, key=lambda z: z["key"][1]):
            model = x["key"][1]
            d = x["variants"]["perqtype_cal"]
            key = f"{scenario}|{model}"
            b = models.get(key)
            def cell(metric):
                if b is None:
                    return "NA"
                return ci_text(b, metric)
            lines.append(f"| {model} | {x['n_seeds']} | {cell('macro_primary')} | {cell('choice_accuracy')} | {cell('score_qwk')} | {cell('noul_accuracy')} | {ms(d,'choice_nll')} | {ms(d,'score_nll')} | {ms(d,'noul_nll')} |")
            csv_rows.append({
                "scenario": scenario, "model": model, "n_seeds": x["n_seeds"],
                "macro_mean": d["macro_primary"]["mean"], "macro_std": d["macro_primary"]["std"],
                "choice_acc_mean": d["choice_accuracy"]["mean"], "choice_acc_std": d["choice_accuracy"]["std"],
                "score_qwk_mean": d["score_qwk"]["mean"], "score_qwk_std": d["score_qwk"]["std"],
                "noul_acc_mean": d["noul_accuracy"]["mean"], "noul_acc_std": d["noul_accuracy"]["std"],
                "nll_choice_mean": d["choice_nll"]["mean"], "nll_choice_std": d["choice_nll"]["std"],
                "nll_score_mean": d["score_nll"]["mean"], "nll_score_std": d["score_nll"]["std"],
                "nll_noul_mean": d["noul_nll"]["mean"], "nll_noul_std": d["noul_nll"]["std"],
                "macro_ci_lo": b["ci"]["macro_primary"][0] if b else "", "macro_ci_hi": b["ci"]["macro_primary"][1] if b else "",
                "choice_acc_ci_lo": b["ci"]["choice_accuracy"][0] if b else "", "choice_acc_ci_hi": b["ci"]["choice_accuracy"][1] if b else "",
                "score_qwk_ci_lo": b["ci"]["score_qwk"][0] if b else "", "score_qwk_ci_hi": b["ci"]["score_qwk"][1] if b else "",
                "noul_acc_ci_lo": b["ci"]["noul_accuracy"][0] if b else "", "noul_acc_ci_hi": b["ci"]["noul_accuracy"][1] if b else "",
            })
        lines.append("\n### Per-qtype paired contrasts (case-level bootstrap 95% CI)\n")
        lines.append("| A − B | ΔChoiceAcc | ΔScoreQWK | ΔNoulAcc | ΔNLL choice | ΔNLL score | ΔNLL noul |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for name, v in sorted(pairs.items()):
            if not name.startswith(f"{scenario}|"):
                continue
            def pcell(metric):
                return f"{v['point_diff'][metric]:+.4f} [{v['ci95'][metric][0]:+.4f},{v['ci95'][metric][1]:+.4f}]"
            lines.append(f"| {name} | {pcell('choice_accuracy')} | {pcell('score_qwk')} | {pcell('noul_accuracy')} | {pcell('nll_choice')} | {pcell('nll_score')} | {pcell('nll_noul')} |")
    path = ROOT / "docs/GATE0B_PERQTYPE_2026-12-20.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    csv_path = ROOT / "results/gate0b_perqtype_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader(); w.writerows(csv_rows)
    print("WROTE", path, "and", csv_path)


if __name__ == "__main__":
    main()
