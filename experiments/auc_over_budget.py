"""
Compute AUC-over-budget from existing per-target result JSONs.

For each (target, method, seed), collects top-1 scores at B=100,500,1000,5000
and computes trapezoidal AUC. Reports per-target and aggregate statistics.

AUC definition follows SEISMO (Krüger et al. 2026):
  s_t = max_{i<=t} F(m_i),  AUC = integral of s_t / budget
Since we have 4 budget snapshots (not per-call trajectories), we approximate
with trapezoidal integration over the 4 points.
"""

import json
import os

import numpy as np


BUDGETS = [100, 500, 1000, 5000]
SEEDS = [20260707, 20260708, 20260709]
METHODS = ["spec_e", "spec_e_plus", "retrieval_only"]
RESULTS_DIR = "results/dockstring_sweep"


def load_top1(target: str, method: str, seed: int, budget: int) -> float | None:
    fname = f"{method}_budget{budget}_seed{seed}.json"
    fpath = os.path.join(RESULTS_DIR, target, fname)
    if not os.path.exists(fpath):
        return None
    with open(fpath) as f:
        data = json.load(f)
    return data["summary"]["top1"]


def trapezoidal_auc(budgets: list[int], scores: list[float]) -> float:
    auc = 0.0
    for i in range(len(budgets) - 1):
        dx = budgets[i + 1] - budgets[i]
        avg_score = (scores[i] + scores[i + 1]) / 2.0
        auc += dx * avg_score
    return auc / budgets[-1]


def main():
    targets = sorted([
        d for d in os.listdir(RESULTS_DIR)
        if os.path.isdir(os.path.join(RESULTS_DIR, d))
    ])

    results = {}
    for method in METHODS:
        method_aucs = {}
        for target in targets:
            seed_aucs = []
            for seed in SEEDS:
                scores = []
                complete = True
                for budget in BUDGETS:
                    s = load_top1(target, method, seed, budget)
                    if s is None:
                        complete = False
                        break
                    scores.append(s)
                if complete:
                    auc = trapezoidal_auc(BUDGETS, scores)
                    seed_aucs.append(auc)
            if seed_aucs:
                method_aucs[target] = {
                    "mean_auc": float(np.mean(seed_aucs)),
                    "std_auc": float(np.std(seed_aucs)),
                    "n_seeds": len(seed_aucs),
                }
        results[method] = method_aucs

    print(f"{'Target':<15} {'retrieval_only':>16} {'spec_e (expand)':>16} {'spec_e+ (iter)':>16}")
    print("-" * 65)

    all_targets_with_all = []
    for target in targets:
        row = f"{target:<15}"
        has_all = True
        for method in METHODS:
            if target in results[method]:
                r = results[method][target]
                row += f"  {r['mean_auc']:>7.2f}±{r['std_auc']:.2f}"
            else:
                row += f"  {'---':>14}"
                has_all = False
        if has_all:
            all_targets_with_all.append(target)
        print(row)

    print("\n" + "=" * 65)
    print("AGGREGATE (targets with all 3 methods complete):")
    print(f"  {len(all_targets_with_all)} targets")
    for method in METHODS:
        aucs = [results[method][t]["mean_auc"] for t in all_targets_with_all
                if t in results[method]]
        if aucs:
            print(f"  {method:<20} mean AUC: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")

    out_path = os.path.join(RESULTS_DIR, "auc_over_budget.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
