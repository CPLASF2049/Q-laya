"""Render Gate 0b/0c full-grid summaries and bootstrap contrasts to Markdown/CSV."""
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


def get_summary(gate):
    arr = load_json(ROOT / "results" / f"{gate}_grid_summary.json") or []
    return {tuple(x["key"]): x for x in arr}


def table_gate0b(summ):
    lines = []
    for scenario in ("full", "10", "25"):
        rows = [v for k, v in sorted(summ.items()) if k[0] == scenario]
        if not rows:
            continue
        lines.append(f"\n### Gate 0b — {scenario}\n")
        lines.append("| Model | seeds | Macro | OverallAcc | NLL | Brier_soft | ECE | ChoiceAcc | ScoreQWK | NoulAcc | ScoreRPS |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for x in rows:
            d = x["variants"]["perqtype_cal"]
            lines.append(f"| {x['key'][1]} | {x['n_seeds']} | {ms(d, 'macro_primary')} | {ms(d, 'overall_accuracy')} | {ms(d, 'overall_nll')} | {ms(d, 'overall_brier_soft')} | {ms(d, 'overall_ece')} | {ms(d, 'choice_accuracy')} | {ms(d, 'score_qwk')} | {ms(d, 'noul_accuracy')} | {ms(d, 'score_rps')} |")
        lines.append("\nRaw/global/per-qtype overall NLL:\n")
        lines.append("| Model | raw | global | per-qtype |")
        lines.append("|---|---:|---:|---:|")
        for x in rows:
            vr = x["variants"]
            lines.append(f"| {x['key'][1]} | {ms(vr['raw'], 'overall_nll')} | {ms(vr['global_cal'], 'overall_nll')} | {ms(vr['perqtype_cal'], 'overall_nll')} |")
    return lines


def table_gate0c(summ):
    lines = []
    for scenario in ("full", "10", "25"):
        lines.append(f"\n### Gate 0c — {scenario} (MacroPrimary mean±std)\n")
        lines.append("| r | Model | seeds | Macro | OverallAcc | NLL | Brier_soft | ScoreQWK | NoulAcc | ScoreRPS |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in (8, 16, 32, 64):
            rows = [v for k, v in sorted(summ.items()) if k[0] == scenario and k[1] == r]
            for x in rows:
                d = x["variants"]["perqtype_cal"]
                lines.append(f"| {r} | {x['key'][2]} | {x['n_seeds']} | {ms(d, 'macro_primary')} | {ms(d, 'overall_accuracy')} | {ms(d, 'overall_nll')} | {ms(d, 'overall_brier_soft')} | {ms(d, 'score_qwk')} | {ms(d, 'noul_accuracy')} | {ms(d, 'score_rps')} |")
    return lines


def pair_lines(gate, boot):
    if not boot or not boot.get("pairs"):
        return []
    lines = ["\n### Key paired contrasts (per-qtype calibration, bootstrap 95% CI)\n",
             "| A − B | ΔMacro | ΔOverallAcc | ΔNLL | ΔBrier_soft |"]
    lines.append("|---|---:|---:|---:|---:|")
    for name, v in sorted(boot["pairs"].items()):
        ci = v["ci95"]; pt = v["point_diff"]
        def cell(k):
            return f"{pt[k]:+.4f} [{ci[k][0]:+.4f},{ci[k][1]:+.4f}]"
        lines.append(f"| {v['a']} − {v['b']} | {cell('macro_primary')} | {cell('overall_accuracy')} | {cell('overall_nll')} | {cell('overall_brier_soft')} |")
    return lines


def write_csvs():
    for gate in ("gate0b", "gate0c"):
        arr = load_json(ROOT / "results" / f"{gate}_grid_summary.json")
        if not arr:
            continue
        path = ROOT / "results" / f"{gate}_grid_table.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["key", "variant", "metric", "mean", "std", "n_seeds"])
            for x in arr:
                for variant, metrics in x["variants"].items():
                    for metric, v in metrics.items():
                        w.writerow([ "|".join(map(str, x["key"])), variant, metric, v["mean"], v["std"], v["n_seeds"]])
        print("WROTE", path)


def main():
    b = load_json(ROOT / "results/gate0b_grid_summary.json")
    c = load_json(ROOT / "results/gate0c_grid_summary.json")
    l1 = []
    if b:
        l1 += table_gate0b(get_summary("gate0b"))
    l2 = []
    if c:
        l2 += table_gate0c(get_summary("gate0c"))
    boot_b = load_json(ROOT / "results/gate0b_bootstrap_perqtype_cal.json")
    boot_c = load_json(ROOT / "results/gate0c_bootstrap_perqtype_cal.json")
    lines = ["# Gate 0b / Gate 0c full nested-CV grid", "",
             "Base zero-shot trunk features, train+dev 5-fold case-level OOF; 10 seeds "
             "(deterministic convex models on full data run once and seed_std=0). "
             "All metrics use inner-CV posthoc temperatures.", ""]
    if l1:
        lines += ["## Gate 0b (classical ceiling)"] + l1 + pair_lines("gate0b", boot_b)
    if l2:
        lines += ["\n## Gate 0c (PQK / classical kernel controls)"] + l2 + pair_lines("gate0c", boot_c)
    path = ROOT / "docs/GATE0_FULL_GRID_REPORT.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_csvs()
    print("WROTE", path)


if __name__ == "__main__":
    main()
