"""
Compute best-in-data ceiling and random baseline per target.
Uses DOCKSTRING precomputed scores — zero docking compute.
"""
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from experiments.dockstring_sweep import load_dockstring_dataset
from filters.medchem_gate import passes_all


def main():
    print("Loading DOCKSTRING dataset...")
    dataset = load_dockstring_dataset("data/dockstring-dataset.tsv")
    targets = sorted(dataset.keys())
    print(f"  {len(targets)} targets\n")

    seeds = [20260707, 20260708, 20260709]
    budget = 100
    results = {}

    for target in targets:
        scores = dataset[target]
        valid = {s: v for s, v in scores.items() if not math.isnan(v)}
        all_scores = sorted(valid.values())

        # Best-in-data ceiling: best top-100 mean possible
        ceiling_100 = float(np.mean(all_scores[:100])) if len(all_scores) >= 100 else float(np.mean(all_scores))
        ceiling_1 = all_scores[0] if all_scores else 0.0

        # Best-in-data with filter gate
        filtered_scores = sorted([v for s, v in valid.items() if passes_all(s)])
        ceiling_filtered = float(np.mean(filtered_scores[:100])) if len(filtered_scores) >= 100 else 0.0

        # Random baseline: pick 100 random filtered molecules
        random_top100s = []
        filtered_smiles = [s for s in valid if passes_all(s)]
        for seed in seeds:
            rng = np.random.default_rng(seed)
            if len(filtered_smiles) >= budget:
                picks = rng.choice(len(filtered_smiles), size=budget, replace=False)
                random_scores = sorted([valid[filtered_smiles[i]] for i in picks])
                random_top100s.append(float(np.mean(random_scores[:100])))

        random_mean = float(np.mean(random_top100s)) if random_top100s else 0.0
        random_std = float(np.std(random_top100s)) if random_top100s else 0.0

        results[target] = {
            "n_molecules": len(valid),
            "n_filtered": len(filtered_smiles),
            "ceiling_top100": ceiling_100,
            "ceiling_top1": ceiling_1,
            "ceiling_filtered_top100": ceiling_filtered,
            "random_top100_mean": random_mean,
            "random_top100_std": random_std,
        }

    # Print summary
    print(f"{'Target':15s} | {'Ceiling':>8s} | {'Ceil(filt)':>10s} | {'Random':>12s} | {'N_mol':>7s} | {'N_filt':>7s}")
    print("-" * 75)
    for t in targets:
        r = results[t]
        print(f"{t:15s} | {r['ceiling_top100']:8.3f} | {r['ceiling_filtered_top100']:10.3f} | "
              f"{r['random_top100_mean']:7.3f}+/-{r['random_top100_std']:.3f} | "
              f"{r['n_molecules']:7d} | {r['n_filtered']:7d}")

    out_path = "results/dockstring_sweep/baselines.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
