"""
Retrieval-only baseline: diverse pick and dock, no neighbor expansion.

The simplest CBR variant — retrieve cases, evaluate them, stop.
No reuse of scores, no expansion, no iteration, no adaptation.
"""

import argparse
import json
import os
import time

import numpy as np
from tqdm import tqdm

from filters.medchem_gate import passes_all, filter_stats
from index.build_index import load_index
from experiments.spec_e_baseline import maxmin_diverse_pick


SEED_BUDGET = {100: 15, 500: 40, 1000: 60, 5000: 150}


def run_retrieval_only(budget: int, seed: int, oracle_fn,
                       zinc_smiles: list[str], zinc_fps: list,
                       results_dir: str) -> dict[str, float]:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] Retrieval-only | budget={budget} | seed={seed}")

    if budget in SEED_BUDGET:
        n_seeds = min(SEED_BUDGET[budget], len(zinc_smiles))
    else:
        n_seeds = min(max(budget // 3, 1), len(zinc_smiles))

    print(f"  Selecting {n_seeds} diverse seeds via MaxMin...")
    seed_indices = maxmin_diverse_pick(zinc_fps, n_seeds, seed)
    seed_smiles = [zinc_smiles[i] for i in seed_indices]

    fstats = filter_stats(seed_smiles)
    print(f"  Filter stats on seeds: {fstats}")

    filtered_seeds = [s for s in seed_smiles if passes_all(s)]
    print(f"  {len(filtered_seeds)} seeds pass filter gate")

    to_dock = filtered_seeds[:budget]
    print(f"  Docking {len(to_dock)} seeds (no expansion)...")

    docked = {}
    for s in tqdm(to_dock, desc="Docking seeds"):
        score = oracle_fn(s)
        docked[s] = score

    top100 = dict(sorted(docked.items(), key=lambda x: x[1])[:100])

    scores = list(top100.values())
    result_summary = {
        "spec": "retrieval_only",
        "budget": budget,
        "seed": seed,
        "total_docked": len(docked),
        "top100_mean": float(np.mean(scores)) if scores else 0.0,
        "top10_mean": float(np.mean(sorted(scores)[:10])) if len(scores) >= 10 else 0.0,
        "top1": float(min(scores)) if scores else 0.0,
        "n_pass_filter": sum(1 for s in top100 if passes_all(s)),
        "timestamp": timestamp,
    }
    print(f"\n  Results: top100={result_summary['top100_mean']:.3f}, "
          f"top10={result_summary['top10_mean']:.3f}, "
          f"top1={result_summary['top1']:.3f}")

    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir,
                            f"retrieval_only_budget{budget}_seed{seed}.json")
    with open(out_path, "w") as f:
        json.dump({"summary": result_summary, "top100": top100}, f, indent=2)
    print(f"  Saved to {out_path}")

    return top100
