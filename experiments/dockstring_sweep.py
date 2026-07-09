"""
Run SPEC-E and SPEC-E+ across all DOCKSTRING targets using precomputed scores.

DOCKSTRING provides ~260K molecules with Vina docking scores against 58 targets.
Since scores are precomputed, the oracle is a lookup table — zero compute.
This enables the budget-crossover atlas: at what budget does retrieval stop winning?
"""

import argparse
import json
import math
import os
import time

import numpy as np
from tqdm import tqdm

from filters.medchem_gate import passes_all
from geometry.fingerprints import morgan_fp_rdkit, bulk_tanimoto
from index.build_index import build_fp_index, save_index, load_index
from experiments.spec_e_baseline import maxmin_diverse_pick, run_spec_e
from experiments.spec_e_plus import run_spec_e_plus


def load_dockstring_dataset(tsv_path: str) -> dict[str, dict[str, float]]:
    with open(tsv_path) as f:
        lines = f.readlines()
    header = lines[0].strip().split("\t")
    smiles_col = header.index("smiles")
    target_cols = [(i, header[i]) for i in range(len(header))
                   if header[i] not in ("inchikey", "smiles")]
    dataset: dict[str, dict[str, float]] = {}
    for line in tqdm(lines[1:], desc="Loading DOCKSTRING"):
        tokens = line.strip("\n").split("\t")
        smiles = tokens[smiles_col]
        for i, target in target_cols:
            if i >= len(tokens) or tokens[i] == "":
                continue
            dataset.setdefault(target, {})[smiles] = float(tokens[i])
    return dataset


def make_lookup_oracle(scores: dict[str, float]):
    def oracle(smiles: str) -> float:
        s = scores.get(smiles, math.nan)
        if math.isnan(s):
            return np.inf
        return s
    return oracle


def run_target(target: str, scores: dict[str, float],
               smiles_list: list[str], fps: list,
               budgets: list[int], seeds: list[int],
               results_dir: str) -> list[dict]:
    oracle = make_lookup_oracle(scores)
    results = []

    for budget in budgets:
        for seed in seeds:
            for method_name, method_fn in [("spec_e", run_spec_e),
                                           ("spec_e_plus", run_spec_e_plus)]:
                out_dir = os.path.join(results_dir, target)
                method_fn(budget, seed, oracle, smiles_list, fps, out_dir)

                fname = f"{method_name}_budget{budget}_seed{seed}.json"
                with open(os.path.join(out_dir, fname)) as f:
                    summary = json.load(f)["summary"]

                results.append({
                    "target": target,
                    "method": method_name,
                    "budget": budget,
                    "seed": seed,
                    **summary,
                })
    return results


def main():
    parser = argparse.ArgumentParser(
        description="DOCKSTRING sweep: SPEC-E/E+ across all targets")
    parser.add_argument("--tsv", type=str, default="data/dockstring-dataset.tsv")
    parser.add_argument("--index-path", type=str,
                        default="data/dockstring_fp_index.pkl")
    parser.add_argument("--budgets", type=int, nargs="+",
                        default=[100, 500, 1000, 5000])
    parser.add_argument("--seeds", type=int, nargs="+",
                        default=[20260707, 20260708, 20260709])
    parser.add_argument("--targets", type=str, nargs="*", default=None,
                        help="Subset of targets (default: all)")
    parser.add_argument("--results-dir", type=str,
                        default="results/dockstring_sweep")
    args = parser.parse_args()

    print(f"Loading DOCKSTRING dataset from {args.tsv}...")
    dataset = load_dockstring_dataset(args.tsv)
    all_targets = sorted(dataset.keys())
    print(f"  {len(all_targets)} targets loaded")
    for t in all_targets:
        n_valid = sum(1 for v in dataset[t].values() if not math.isnan(v))
        print(f"    {t}: {n_valid} molecules with scores")

    targets = args.targets if args.targets else all_targets

    all_smiles = set()
    for t in targets:
        all_smiles.update(dataset[t].keys())
    all_smiles = sorted(all_smiles)
    print(f"\n{len(all_smiles)} unique molecules across selected targets")

    if os.path.exists(args.index_path):
        print(f"Loading FP index from {args.index_path}...")
        smiles_list, fps = load_index(args.index_path)
    else:
        print("Building fingerprint index...")
        smiles_list, fps = build_fp_index(all_smiles)
        os.makedirs(os.path.dirname(args.index_path), exist_ok=True)
        save_index(smiles_list, fps, args.index_path)
        print(f"  Saved to {args.index_path}")

    print(f"\nRunning {len(targets)} targets × {len(args.budgets)} budgets × "
          f"{len(args.seeds)} seeds × 2 methods = "
          f"{len(targets) * len(args.budgets) * len(args.seeds) * 2} runs\n")

    all_results = []
    for target in targets:
        print(f"\n{'='*60}")
        print(f"TARGET: {target} ({len(dataset[target])} molecules)")
        print(f"{'='*60}")

        target_scores = dataset[target]
        results = run_target(
            target, target_scores, smiles_list, fps,
            args.budgets, args.seeds, args.results_dir,
        )
        all_results.extend(results)

    os.makedirs(args.results_dir, exist_ok=True)
    out_path = os.path.join(args.results_dir, "sweep_summary.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAll results saved to {out_path}")

    print("\n" + "="*80)
    print("SUMMARY (top100 mean)")
    print("="*80)
    for target in targets:
        target_results = [r for r in all_results if r["target"] == target]
        for method in ["spec_e", "spec_e_plus"]:
            for budget in args.budgets:
                matching = [r for r in target_results
                            if r["method"] == method and r["budget"] == budget]
                if matching:
                    scores = [r["top100_mean"] for r in matching]
                    mean = np.mean(scores)
                    std = np.std(scores)
                    print(f"  {target:15s} | {method:12s} | B={budget:5d} | "
                          f"top100={mean:.3f} +/- {std:.3f}")


if __name__ == "__main__":
    main()
