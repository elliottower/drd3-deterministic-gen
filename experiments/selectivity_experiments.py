"""
Selectivity and multi-objective experiments on DOCKSTRING precomputed scores.

Tests whether fingerprint retrieval (SPEC-E/E+) works for harder objectives:
  1. JAK2-over-LCK selectivity
  2. DRD3-over-DRD2 selectivity
  3. Promiscuous PPAR (good across all three subtypes)
"""

import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.dockstring_sweep import load_dockstring_dataset, make_lookup_oracle
from experiments.spec_e_baseline import run_spec_e
from experiments.spec_e_plus import run_spec_e_plus
from filters.medchem_gate import passes_all
from index.build_index import build_fp_index, save_index, load_index


BUDGET = 100
SEEDS = [20260707, 20260708, 20260709]


def make_selectivity_oracle(
    scores_on: dict[str, float],
    scores_off: dict[str, float],
) -> callable:
    """Oracle for selectivity: on-target score minus off-target score.
    Lower (more negative) on-target + higher (less negative) off-target = better.
    """
    def oracle(smiles: str) -> float:
        on = scores_on.get(smiles, math.nan)
        off = scores_off.get(smiles, math.nan)
        if math.isnan(on) or math.isnan(off):
            return np.inf
        return on - off
    return oracle


def make_promiscuous_oracle(
    scores_a: dict[str, float],
    scores_b: dict[str, float],
    scores_c: dict[str, float],
) -> callable:
    """Oracle for promiscuous binding: worst (max) score across three targets.
    A molecule must dock well to ALL three — the bottleneck subtype limits it.
    """
    def oracle(smiles: str) -> float:
        a = scores_a.get(smiles, math.nan)
        b = scores_b.get(smiles, math.nan)
        c = scores_c.get(smiles, math.nan)
        if math.isnan(a) or math.isnan(b) or math.isnan(c):
            return np.inf
        return max(a, b, c)
    return oracle


def run_random_baseline(
    oracle_fn, smiles_list: list[str], budget: int, seeds: list[int],
) -> list[float]:
    """Random filtered baseline: pick `budget` random filtered molecules, score them."""
    filtered = [s for s in smiles_list if passes_all(s)]
    top100_means = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        if len(filtered) < budget:
            picks = filtered
        else:
            idx = rng.choice(len(filtered), size=budget, replace=False)
            picks = [filtered[i] for i in idx]
        scores = sorted([oracle_fn(s) for s in picks if oracle_fn(s) != np.inf])
        if scores:
            top100_means.append(float(np.mean(scores[:100])))
    return top100_means


def run_experiment(
    name: str,
    oracle_fn,
    smiles_list: list[str],
    fps: list,
    results_dir: str,
):
    """Run SPEC-E, SPEC-E+, and random baseline for one experiment."""
    print(f"\n{'='*60}")
    print(f"EXPERIMENT: {name}")
    print(f"{'='*60}")

    exp_dir = os.path.join(results_dir, name)
    os.makedirs(exp_dir, exist_ok=True)

    all_results = []

    for seed in SEEDS:
        for method_name, method_fn in [("spec_e", run_spec_e),
                                       ("spec_e_plus", run_spec_e_plus)]:
            method_fn(BUDGET, seed, oracle_fn, smiles_list, fps, exp_dir)
            fname = f"{method_name}_budget{BUDGET}_seed{seed}.json"
            fpath = os.path.join(exp_dir, fname)
            with open(fpath) as f:
                summary = json.load(f)["summary"]
            all_results.append({
                "experiment": name,
                "method": method_name,
                "seed": seed,
                **summary,
            })

    random_scores = run_random_baseline(oracle_fn, smiles_list, BUDGET, SEEDS)
    all_results.append({
        "experiment": name,
        "method": "random",
        "seed": "all",
        "top100_mean": float(np.mean(random_scores)) if random_scores else 0.0,
        "top100_std": float(np.std(random_scores)) if random_scores else 0.0,
    })

    return all_results


def main():
    tsv_path = "data/dockstring-dataset.tsv"
    index_path = "data/dockstring_fp_index.pkl"
    results_dir = "results/dockstring_sweep/selectivity"

    print("Loading DOCKSTRING dataset...")
    dataset = load_dockstring_dataset(tsv_path)
    targets = sorted(dataset.keys())
    print(f"  {len(targets)} targets")

    all_smiles = set()
    for t in targets:
        all_smiles.update(dataset[t].keys())
    all_smiles = sorted(all_smiles)
    print(f"  {len(all_smiles)} unique molecules")

    if os.path.exists(index_path):
        print(f"Loading FP index from {index_path}...")
        smiles_list, fps = load_index(index_path)
    else:
        print("Building FP index...")
        smiles_list, fps = build_fp_index(all_smiles)
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        save_index(smiles_list, fps, index_path)
        print(f"  Saved to {index_path}")

    all_results = []

    # 1. JAK2 over LCK selectivity
    oracle_jak2_lck = make_selectivity_oracle(dataset["JAK2"], dataset["LCK"])
    all_results.extend(run_experiment(
        "JAK2_over_LCK", oracle_jak2_lck, smiles_list, fps, results_dir))

    # 2. DRD3 over DRD2 selectivity
    oracle_drd3_drd2 = make_selectivity_oracle(dataset["DRD3"], dataset["DRD2"])
    all_results.extend(run_experiment(
        "DRD3_over_DRD2", oracle_drd3_drd2, smiles_list, fps, results_dir))

    # 3. Promiscuous PPAR
    oracle_ppar = make_promiscuous_oracle(
        dataset["PPARA"], dataset["PPARD"], dataset["PPARG"])
    all_results.extend(run_experiment(
        "promiscuous_PPAR", oracle_ppar, smiles_list, fps, results_dir))

    # Save all results
    out_path = os.path.join(results_dir, "selectivity_summary.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Print summary table
    print(f"\n{'='*80}")
    print("SELECTIVITY / MULTI-OBJECTIVE SUMMARY (top100 mean)")
    print(f"{'='*80}")
    experiments = sorted(set(r["experiment"] for r in all_results))
    for exp in experiments:
        exp_results = [r for r in all_results if r["experiment"] == exp]
        print(f"\n  {exp}:")
        for method in ["spec_e", "spec_e_plus", "random"]:
            matching = [r for r in exp_results if r["method"] == method]
            if not matching:
                continue
            if method == "random":
                r = matching[0]
                print(f"    {method:12s} | top100={r['top100_mean']:.3f} "
                      f"+/- {r.get('top100_std', 0):.3f}")
            else:
                scores = [r["top100_mean"] for r in matching]
                mean = np.mean(scores)
                std = np.std(scores)
                print(f"    {method:12s} | top100={mean:.3f} +/- {std:.3f}")

    print(f"\nAll results saved to {out_path}")


if __name__ == "__main__":
    main()
