"""
Run retrieval-only baseline across all DOCKSTRING targets at all budgets.
Extremely fast since there's no neighbor expansion — just MaxMin pick + lookup.
"""

import json
import math
import os
import time

import numpy as np
from tqdm import tqdm

from experiments.dockstring_sweep import load_dockstring_dataset, make_lookup_oracle
from experiments.retrieval_only import run_retrieval_only
from experiments.spec_e_baseline import maxmin_diverse_pick
from index.build_index import load_index


BUDGETS = [100, 500, 1000, 5000]
SEEDS = [20260707, 20260708, 20260709]


def main():
    tsv_path = "data/dockstring-dataset.tsv"
    index_path = "data/dockstring_fp_index.pkl"
    results_dir = "results/dockstring_sweep"

    print("Loading DOCKSTRING dataset...")
    dataset = load_dockstring_dataset(tsv_path)
    targets = sorted(dataset.keys())
    print(f"  {len(targets)} targets")

    print("Loading FP index...")
    smiles_list, fps = load_index(index_path)
    print(f"  {len(smiles_list)} molecules")

    print("Pre-warming MaxMin cache...")
    for seed in SEEDS:
        for k in [15, 40, 60, 150]:
            maxmin_diverse_pick(fps, k, seed)
    print("  Cache warm")

    total_runs = len(targets) * len(BUDGETS) * len(SEEDS)
    skipped = 0
    completed = 0
    t0 = time.time()

    print(f"\nRunning {total_runs} retrieval-only runs "
          f"({len(targets)} targets × {len(BUDGETS)} budgets × {len(SEEDS)} seeds)\n")

    all_results = []
    for target in targets:
        scores = dataset[target]
        oracle = make_lookup_oracle(scores)
        out_dir = os.path.join(results_dir, target)

        for budget in BUDGETS:
            for seed in SEEDS:
                fname = f"retrieval_only_budget{budget}_seed{seed}.json"
                fpath = os.path.join(out_dir, fname)
                if os.path.exists(fpath):
                    skipped += 1
                    continue

                run_retrieval_only(budget, seed, oracle, smiles_list, fps, out_dir)
                completed += 1

                with open(fpath) as f:
                    summary = json.load(f)["summary"]
                all_results.append({
                    "target": target, "budget": budget, "seed": seed,
                    "method": "retrieval_only", **summary,
                })

    elapsed = time.time() - t0
    print(f"\nDone! {completed} runs in {elapsed:.0f}s "
          f"({skipped} skipped as existing)")


if __name__ == "__main__":
    main()
