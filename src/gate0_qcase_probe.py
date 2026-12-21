"""
Gate 0: 15分钟零重训跨题相关性与经典堆叠天花板探针
用法示例:
  python src/gate0_qcase_probe.py \
    --train-jsonl data/train.jsonl \
    --dev-jsonl data/dev.jsonl \
    --calib-jsonl data/calib.jsonl \
    --records-glob "results/stage_b_native_continued/*/records.pt"
"""
import argparse
import glob
import json
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import normalized_mutual_info_score


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def softmax_np(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def compute_nll(logits, target):
    p = softmax_np(logits)
    y = np.asarray(target, dtype=np.float64)
    return float(-np.sum(y * np.log(np.clip(p, 1e-12, 1.0))))


def part1_gold_nmi(train_cases):
    by_wf = defaultdict(list)
    for row in train_cases:
        wf = row.get("meta", {}).get("workflow", row.get("workflow", "default"))
        gold = row["gold"]
        qnames = list(row["questions"].keys())
        labels = []
        for qn in qnames:
            probs = gold[qn]["probabilities"]
            best_k = max(probs.items(), key=lambda kv: kv[1])[0]
            labels.append(str(best_k))
        if len(labels) == 5:
            by_wf[wf].append((qnames, labels))

    print("=== [1] Train Gold 跨题归一化互信息 (NMI) ===")
    for wf, items in sorted(by_wf.items()):
        qnames = items[0][0]
        mat = np.array([it[1] for it in items])
        pair_nmis = []
        print(f"\nWorkflow: {wf} (n={len(items)} cases)")
        for i in range(5):
            for j in range(i + 1, 5):
                nmi = normalized_mutual_info_score(mat[:, i], mat[:, j])
                pair_nmis.append(nmi)
                if nmi >= 0.05:
                    print(f"  {qnames[i]} <-> {qnames[j]}: NMI = {nmi:.4f}")
        print(f"  -> mean NMI = {np.mean(pair_nmis):.4f}, max NMI = {np.max(pair_nmis):.4f}")


def group_records_to_cases(records, meta_rows):
    assert len(records) == len(meta_rows) * 5, (
        f"records={len(records)} 与 meta_rows*5={len(meta_rows)*5} 不匹配"
    )
    cases = []
    for c_idx, row in enumerate(meta_rows):
        wf = row.get("meta", {}).get("workflow", row.get("workflow", "default"))
        qs = records[c_idx * 5 : (c_idx + 1) * 5]
        cases.append({"case_idx": c_idx, "workflow": wf, "qs": qs})
    return cases


def evaluate_case_preds(cases, pred_logits_per_case):
    q_correct = [[] for _ in range(5)]
    case_all_ok = []
    nlls = []
    for case, plogits in zip(cases, pred_logits_per_case):
        ok_5 = True
        for m in range(5):
            _, _, target, k = case["qs"][m]
            lg = np.asarray(plogits[m][:k], dtype=np.float64)
            y = np.asarray(target[:k], dtype=np.float64)
            hit = int(np.argmax(lg) == np.argmax(y))
            q_correct[m].append(hit)
            ok_5 = ok_5 and bool(hit)
            nlls.append(compute_nll(lg, y))
        case_all_ok.append(int(ok_5))

    per_q_acc = [float(np.mean(c)) for c in q_correct]
    return {
        "overall_acc": float(np.mean([x for c in q_correct for x in c])),
        "case_exact_match": float(np.mean(case_all_ok)),
        "indep_expected_cem": float(np.prod(per_q_acc)),
        "mean_nll": float(np.mean(nlls)),
    }


def fit_stacking_one_seed(cases, n_folds=5, l2_grid=(0.1, 1.0, 10.0, 50.0)):
    wf_to_indices = defaultdict(list)
    for idx, c in enumerate(cases):
        wf_to_indices[c["workflow"]].append(idx)

    fold_id = np.zeros(len(cases), dtype=int)
    for wf, idxs in wf_to_indices.items():
        for rank, c_idx in enumerate(idxs):
            fold_id[c_idx] = rank % n_folds

    oof_logits = [[None] * 5 for _ in range(len(cases))]
    base_logits = [
        [np.asarray(c["qs"][m][1][: c["qs"][m][3]], dtype=np.float64) for m in range(5)]
        for c in cases
    ]

    for wf, idxs in wf_to_indices.items():
        ks = [cases[idxs[0]]["qs"][m][3] for m in range(5)]
        X_all = {c_idx: np.concatenate([softmax_np(base_logits[c_idx][m]) for m in range(5)])
                 for c_idx in idxs}
        d_in = sum(ks)

        for f in range(n_folds):
            tr = [i for i in idxs if fold_id[i] != f]
            va = [i for i in idxs if fold_id[i] == f]
            X_tr = torch.tensor(np.stack([X_all[i] for i in tr]), dtype=torch.float64)
            X_va = torch.tensor(np.stack([X_all[i] for i in va]), dtype=torch.float64)

            for m in range(5):
                km = ks[m]
                s_tr = torch.tensor(np.stack([base_logits[i][m] for i in tr]), dtype=torch.float64)
                y_tr = torch.tensor(
                    np.stack([np.asarray(cases[i]["qs"][m][2][:km], dtype=np.float64) for i in tr]),
                    dtype=torch.float64,
                )
                s_va = torch.tensor(np.stack([base_logits[i][m] for i in va]), dtype=torch.float64)

                n_in = max(1, len(tr) // 5)
                best_l2, best_val_loss = l2_grid[-1], float("inf")
                for l2 in l2_grid:
                    W = torch.zeros((d_in, km), dtype=torch.float64, requires_grad=True)
                    opt = torch.optim.LBFGS([W], lr=0.5, max_iter=40, line_search_fn="strong_wolfe")

                    def closure_in():
                        opt.zero_grad()
                        lg = s_tr[n_in:] + X_tr[n_in:] @ W
                        loss = -(y_tr[n_in:] * torch.log_softmax(lg, dim=-1)).sum(dim=-1).mean()
                        loss = loss + 0.5 * l2 * W.pow(2).sum()
                        loss.backward()
                        return loss

                    opt.step(closure_in)
                    with torch.no_grad():
                        lg_in = s_tr[:n_in] + X_tr[:n_in] @ W
                        vloss = float(-(y_tr[:n_in] * torch.log_softmax(lg_in, dim=-1)).sum(dim=-1).mean())
                    if vloss < best_val_loss:
                        best_val_loss, best_l2 = vloss, l2

                W = torch.zeros((d_in, km), dtype=torch.float64, requires_grad=True)
                opt = torch.optim.LBFGS([W], lr=0.5, max_iter=50, line_search_fn="strong_wolfe")

                def closure_full():
                    opt.zero_grad()
                    lg = s_tr + X_tr @ W
                    loss = -(y_tr * torch.log_softmax(lg, dim=-1)).sum(dim=-1).mean()
                    loss = loss + 0.5 * best_l2 * W.pow(2).sum()
                    loss.backward()
                    return loss

                opt.step(closure_full)
                with torch.no_grad():
                    pred_va = (s_va + X_va @ W).numpy()
                for local_idx, c_idx in enumerate(va):
                    oof_logits[c_idx][m] = pred_va[local_idx]

    return evaluate_case_preds(cases, base_logits), evaluate_case_preds(cases, oof_logits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--dev-jsonl", required=True)
    ap.add_argument("--calib-jsonl", required=True)
    ap.add_argument("--records-glob", required=True)
    args = ap.parse_args()

    part1_gold_nmi(load_jsonl(args.train_jsonl))
    meta_200 = load_jsonl(args.dev_jsonl) + load_jsonl(args.calib_jsonl)
    paths = sorted(glob.glob(args.records_glob))
    assert paths, f"未找到 records.pt: {args.records_glob}"
    print(f"\n=== [2 & 3] Native-continued 跨题误差与 5-fold 线性堆叠 ({len(paths)} seeds) ===")

    diffs_acc, diffs_cem, diffs_nll, base_cems, indep_cems = [], [], [], [], []
    for p in paths:
        obj = torch.load(p, map_location="cpu", weights_only=False)
        recs = list(obj["dev_records"]) + list(obj["calib_records"])
        cases = group_records_to_cases(recs, meta_200)
        b_res, s_res = fit_stacking_one_seed(cases)
        diffs_acc.append(s_res["overall_acc"] - b_res["overall_acc"])
        diffs_cem.append(s_res["case_exact_match"] - b_res["case_exact_match"])
        diffs_nll.append(s_res["mean_nll"] - b_res["mean_nll"])
        base_cems.append(b_res["case_exact_match"])
        indep_cems.append(b_res["indep_expected_cem"])

    print(f"Base Case Exact Match (5题全对): {np.mean(base_cems):.4f} "
          f"(独立假设期望: {np.mean(indep_cems):.4f})")
    print(f"Stacking - Base OverallAcc:       {np.mean(diffs_acc)*100:+.3f}pp (std={np.std(diffs_acc)*100:.3f}pp)")
    print(f"Stacking - Base Case Exact Match: {np.mean(diffs_cem)*100:+.3f}pp (std={np.std(diffs_cem)*100:.3f}pp)")
    print(f"Stacking - Base Mean NLL:         {np.mean(diffs_nll):+.5f} (std={np.std(diffs_nll):.5f})")


if __name__ == "__main__":
    main()
