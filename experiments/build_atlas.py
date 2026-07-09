"""
Build the budget-crossover atlas from DOCKSTRING sweep results.

Produces:
  1. Heatmap: 58 targets × 4 budgets, SPEC-E+ top-100 mean scores
  2. Improvement map: SPEC-E+ minus SPEC-E per target/budget
  3. Consolidated sweep_all_budgets.json with averaged results
"""

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_sweep_results(results_dir: str, budgets: list[int],
                       seeds: list[int]) -> dict:
    exclude = {"selectivity", "multiobjective_F2_QED", "baseline"}
    targets = sorted([
        d for d in os.listdir(results_dir)
        if os.path.isdir(os.path.join(results_dir, d))
        and d not in exclude
    ])

    all_results = []
    missing = []

    for target in targets:
        target_dir = os.path.join(results_dir, target)
        for budget in budgets:
            for method in ["spec_e", "spec_e_plus"]:
                seed_scores = []
                for seed in seeds:
                    fname = f"{method}_budget{budget}_seed{seed}.json"
                    fpath = os.path.join(target_dir, fname)
                    if not os.path.exists(fpath):
                        missing.append(f"{target}/{fname}")
                        continue
                    with open(fpath) as f:
                        data = json.load(f)
                    seed_scores.append(data["summary"]["top100_mean"])

                if seed_scores:
                    all_results.append({
                        "target": target,
                        "method": method,
                        "budget": budget,
                        "top100_mean": float(np.mean(seed_scores)),
                        "top100_std": float(np.std(seed_scores)),
                        "n_seeds": len(seed_scores),
                    })

    return {"results": all_results, "missing": missing, "targets": targets}


def build_heatmap_data(results: list[dict], targets: list[str],
                       budgets: list[int]) -> dict:
    matrix = {}
    for method in ["spec_e", "spec_e_plus"]:
        matrix[method] = {}
        for target in targets:
            matrix[method][target] = {}
            for budget in budgets:
                matching = [
                    r for r in results
                    if r["target"] == target and r["method"] == method
                    and r["budget"] == budget
                ]
                if matching:
                    matrix[method][target][budget] = matching[0]["top100_mean"]
                else:
                    matrix[method][target][budget] = None
    return matrix


def compute_improvement(matrix: dict, targets: list[str],
                        budgets: list[int]) -> dict:
    improvement = {}
    for target in targets:
        improvement[target] = {}
        for budget in budgets:
            e = matrix["spec_e"].get(target, {}).get(budget)
            ep = matrix["spec_e_plus"].get(target, {}).get(budget)
            if e is not None and ep is not None:
                improvement[target][budget] = ep - e
            else:
                improvement[target][budget] = None
    return improvement


def print_atlas(matrix: dict, targets: list[str], budgets: list[int]):
    print(f"\n{'TARGET':15s}", end="")
    for b in budgets:
        print(f" | {'B='+str(b):>10s}", end="")
    print(f" | {'delta_100':>10s}")
    print("-" * (17 + 13 * len(budgets) + 13))

    for target in targets:
        print(f"{target:15s}", end="")
        for b in budgets:
            val = matrix["spec_e_plus"].get(target, {}).get(b)
            if val is not None:
                print(f" | {val:10.3f}", end="")
            else:
                print(f" | {'---':>10s}", end="")

        e100 = matrix["spec_e"].get(target, {}).get(100)
        ep100 = matrix["spec_e_plus"].get(target, {}).get(100)
        if e100 is not None and ep100 is not None:
            delta = ep100 - e100
            print(f" | {delta:+10.3f}", end="")
        else:
            print(f" | {'---':>10s}", end="")
        print()


def main():
    results_dir = "results/dockstring_sweep"
    budgets = [100, 500, 1000, 5000]
    seeds = [20260707, 20260708, 20260709]

    print("Loading sweep results...")
    data = load_sweep_results(results_dir, budgets, seeds)
    results = data["results"]
    targets = data["targets"]

    if data["missing"]:
        print(f"\n  WARNING: {len(data['missing'])} missing result files")
        budget_counts = {}
        for m in data["missing"]:
            for b in budgets:
                if f"budget{b}" in m:
                    budget_counts[b] = budget_counts.get(b, 0) + 1
        for b, c in sorted(budget_counts.items()):
            print(f"    Budget {b}: {c} missing")

    available_budgets = sorted(set(r["budget"] for r in results))
    print(f"\n  {len(targets)} targets, budgets: {available_budgets}")
    print(f"  {len(results)} total aggregated results")

    matrix = build_heatmap_data(results, targets, available_budgets)
    improvement = compute_improvement(matrix, targets, available_budgets)

    print("\n" + "=" * 80)
    print("SPEC-E+ TOP-100 MEAN SCORES (CROSSOVER ATLAS)")
    print("=" * 80)
    print_atlas(matrix, targets, available_budgets)

    wins = {"spec_e": 0, "spec_e_plus": 0, "tie": 0}
    for target in targets:
        e = matrix["spec_e"].get(target, {}).get(100)
        ep = matrix["spec_e_plus"].get(target, {}).get(100)
        if e is not None and ep is not None:
            if ep < e - 0.01:
                wins["spec_e_plus"] += 1
            elif e < ep - 0.01:
                wins["spec_e"] += 1
            else:
                wins["tie"] += 1

    print(f"\nAt budget=100: SPEC-E+ wins on {wins['spec_e_plus']}/{len(targets)}, "
          f"SPEC-E wins on {wins['spec_e']}, ties: {wins['tie']}")

    if 500 in available_budgets:
        improvements_500 = [
            improvement[t][500] for t in targets
            if improvement[t].get(500) is not None
        ]
        if improvements_500:
            print(f"At budget=500: avg SPEC-E+ improvement = {np.mean(improvements_500):.3f} kcal/mol")

    out_path = os.path.join(results_dir, "sweep_all_budgets.json")
    with open(out_path, "w") as f:
        json.dump({
            "results": results,
            "targets": targets,
            "budgets": available_budgets,
            "matrix": {
                method: {
                    target: {str(b): v for b, v in bvals.items()}
                    for target, bvals in tvals.items()
                }
                for method, tvals in matrix.items()
            },
            "improvement": {
                target: {str(b): v for b, v in bvals.items()}
                for target, bvals in improvement.items()
            },
        }, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
