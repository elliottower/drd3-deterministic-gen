"""
Random baseline with 10 seeds across all budgets.
CPU-only — random picks from precomputed score dictionary.
"""
import json
import math
import os
import sys
import time

import numpy as np
from tqdm import tqdm

sys.path.insert(0, ".")
from experiments.dockstring_sweep import load_dockstring_dataset
from filters.medchem_gate import passes_all


ALL_SEEDS = [
    20260701, 20260702, 20260703, 20260704, 20260705,
    20260706, 20260707, 20260708, 20260709, 20260710,
]
ALL_BUDGETS = [100, 200, 300, 500, 1000, 5000]
EXCLUDE = {"multiobjective_F2_QED", "selectivity", "PPARD"}
RESULTS_DIR = "results/dockstring_sweep"


def main():
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] Loading DOCKSTRING dataset...")
    dataset = load_dockstring_dataset("data/dockstring-dataset.tsv")
    targets = sorted([t for t in dataset.keys() if t not in EXCLUDE])
    print(f"  {len(targets)} targets (excluding {len(EXCLUDE)} non-standard)\n")

    all_smiles = set()
    for t in targets:
        all_smiles.update(s for s, v in dataset[t].items() if not math.isnan(v))
    print(f"[{time.strftime('%H:%M:%S')}] Precomputing filter for {len(all_smiles)} unique SMILES...")
    filter_cache = {}
    for s in tqdm(all_smiles, desc="Filtering"):
        filter_cache[s] = passes_all(s)
    n_pass = sum(filter_cache.values())
    print(f"[{time.strftime('%H:%M:%S')}] {n_pass}/{len(all_smiles)} pass filter\n")

    all_results = {}

    for target in tqdm(targets, desc="Targets"):
        scores = dataset[target]
        valid = {s: v for s, v in scores.items() if not math.isnan(v)}
        filtered_smiles = [s for s in valid if filter_cache.get(s, False)]

        target_results = {}
        for budget in ALL_BUDGETS:
            for seed in ALL_SEEDS:
                out_dir = os.path.join(RESULTS_DIR, target)
                fname = f"random_budget{budget}_seed{seed}.json"
                fpath = os.path.join(out_dir, fname)
                if os.path.exists(fpath):
                    continue

                rng = np.random.default_rng(seed)
                n_pick = min(budget, len(filtered_smiles))
                picks = rng.choice(len(filtered_smiles), size=n_pick, replace=False)
                picked_scores = sorted([valid[filtered_smiles[i]] for i in picks])

                summary = {
                    "spec": "random",
                    "budget": budget,
                    "seed": seed,
                    "total_docked": n_pick,
                    "top100_mean": float(np.mean(picked_scores[:100])),
                    "top10_mean": float(np.mean(picked_scores[:10])) if len(picked_scores) >= 10 else float(np.mean(picked_scores)),
                    "top1": float(min(picked_scores)) if picked_scores else 0.0,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                }

                os.makedirs(out_dir, exist_ok=True)
                with open(fpath, "w") as f:
                    json.dump({"summary": summary}, f, indent=2)

        for budget in ALL_BUDGETS:
            top1s = []
            for seed in ALL_SEEDS:
                fpath = os.path.join(RESULTS_DIR, target, f"random_budget{budget}_seed{seed}.json")
                with open(fpath) as f:
                    top1s.append(json.load(f)["summary"]["top1"])
            target_results[budget] = {
                "mean": float(np.mean(top1s)),
                "std": float(np.std(top1s)),
            }
        all_results[target] = target_results

    print("\nRandom baseline summary (top-1, mean ± std across 10 seeds):")
    print(f"{'Target':15s} | " + " | ".join(f"B={b:>5d}" for b in ALL_BUDGETS))
    print("-" * 100)
    for target in targets[:10]:
        parts = []
        for b in ALL_BUDGETS:
            r = all_results[target][b]
            parts.append(f"{r['mean']:6.2f}±{r['std']:.2f}")
        print(f"{target:15s} | " + " | ".join(parts))
    print(f"... ({len(targets)} targets total)")

    auc_by_target = {}
    for target in targets:
        top1s_by_budget = {}
        for budget in ALL_BUDGETS:
            vals = []
            for seed in ALL_SEEDS:
                fpath = os.path.join(RESULTS_DIR, target, f"random_budget{budget}_seed{seed}.json")
                with open(fpath) as f:
                    vals.append(json.load(f)["summary"]["top1"])
            top1s_by_budget[budget] = float(np.mean(vals))
        auc_by_target[target] = top1s_by_budget

    out_path = os.path.join(RESULTS_DIR, "random_baseline_10seed.json")
    with open(out_path, "w") as f:
        json.dump({"per_target": all_results, "auc_inputs": auc_by_target}, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
