"""
Oracle-ranker gap analysis: decompose the gap between retrieval top-1
and library ceiling into retrieval-quality vs budget-constraint components.

For each (target, method, seed, budget):
  1. Re-run the retrieval logic (MaxMin seeds + neighbor expansion) WITHOUT
     budget truncation to get the FULL candidate pool
  2. Look up ALL candidates' DOCKSTRING scores (free — precomputed)
  3. Decompose:
     - library_ceiling: best score among ALL ~260K molecules
     - retrieval_ceiling: best score among FULL retrieved candidate pool
     - method_top1: best score actually found (with budget truncation)
     - retrieval_gap = library_ceiling - retrieval_ceiling
         (how much potential does our retrieval strategy miss?)
     - budget_gap = retrieval_ceiling - method_top1
         (how much does budget truncation cost us?)

If budget_gap >> retrieval_gap: a surrogate ranker (MolPAL-style) would help
If retrieval_gap >> budget_gap: generation is needed (library doesn't contain good enough molecules)
If both are small: retrieval is already near-optimal
"""

import json
import os
import time

import numpy as np
from tqdm import tqdm

from experiments.dockstring_sweep import load_dockstring_dataset
from experiments.spec_e_baseline import maxmin_diverse_pick
from filters.medchem_gate import passes_all
from geometry.fingerprints import morgan_fp_rdkit, bulk_tanimoto
from index.build_index import load_index


SEED_BUDGET_SPEC_E = {100: 15, 500: 40, 1000: 60, 5000: 150}
SEED_BUDGET_SPEC_E_PLUS = {100: 10, 500: 25, 1000: 40, 5000: 100}
BUDGETS = [100]
SEEDS_RNG = [20260707]
RESULTS_DIR = "results/dockstring_sweep"


def get_full_retrieval_pool(method: str, budget: int, seed: int,
                            zinc_smiles: list[str], zinc_fps: list,
                            scores: dict[str, float]) -> dict:
    if method == "retrieval_only":
        sb = SEED_BUDGET_SPEC_E
    elif method == "spec_e":
        sb = SEED_BUDGET_SPEC_E
    else:
        sb = SEED_BUDGET_SPEC_E_PLUS

    n_seeds = min(sb.get(budget, max(budget // 3, 1)), len(zinc_smiles))
    seed_indices = maxmin_diverse_pick(zinc_fps, n_seeds, seed)
    seed_smiles = [zinc_smiles[i] for i in seed_indices]
    filtered_seeds = [s for s in seed_smiles if passes_all(s)]

    pool = set(filtered_seeds)
    pool_scores = {}
    for s in filtered_seeds:
        if s in scores:
            pool_scores[s] = scores[s]

    if method == "retrieval_only":
        return pool_scores

    best_seeds = sorted(pool_scores.items(), key=lambda x: x[1])[:5]
    for best_smi, _ in best_seeds:
        best_fp = morgan_fp_rdkit(best_smi)
        if best_fp is None:
            continue
        sims = bulk_tanimoto(best_fp, zinc_fps)
        top_idx = np.argsort(sims)[::-1]
        for idx in top_idx[:2000]:
            s = zinc_smiles[idx]
            if s not in pool and passes_all(s) and s in scores:
                pool_scores[s] = scores[s]
                pool.add(s)

    return pool_scores


def main():
    tsv_path = "data/dockstring-dataset.tsv"
    index_path = "data/dockstring_fp_index.pkl"

    print("Loading DOCKSTRING dataset...")
    dataset = load_dockstring_dataset(tsv_path)
    targets = sorted(dataset.keys())

    print("Loading FP index...")
    smiles_list, fps = load_index(index_path)

    print("Pre-warming MaxMin cache...")
    for seed in SEEDS_RNG:
        for k in [10, 15, 25, 40, 60, 100, 150]:
            maxmin_diverse_pick(fps, k, seed)
    print("Cache warm\n")

    ceilings_path = os.path.join(RESULTS_DIR, "ceilings_raw.json")
    if os.path.exists(ceilings_path):
        with open(ceilings_path) as f:
            ceilings = json.load(f)
    else:
        print("Computing ceilings...")
        ceilings = {}
        for target in targets:
            scores = dataset[target]
            top100 = sorted(scores.values())[:100]
            ceilings[target] = {
                "top1": float(min(scores.values())),
                "top100_mean": float(np.mean(top100)),
            }

    sample_targets = targets[:10]
    methods = ["retrieval_only", "spec_e", "spec_e_plus"]
    all_gaps = []

    print(f"Analyzing oracle-ranker gap for {len(sample_targets)} targets × "
          f"{len(BUDGETS)} budgets × {len(SEEDS_RNG)} seeds × {len(methods)} methods\n")

    for target in tqdm(sample_targets, desc="Targets"):
        scores = dataset[target]
        ceiling_top1 = ceilings[target]["top1"] if target in ceilings else min(scores.values())

        for budget in BUDGETS:
            for seed in SEEDS_RNG:
                for method in methods:
                    result_fname = f"{method}_budget{budget}_seed{seed}.json"
                    result_path = os.path.join(RESULTS_DIR, target, result_fname)
                    if not os.path.exists(result_path):
                        continue
                    with open(result_path) as f:
                        result = json.load(f)
                    method_top1 = result["summary"]["top1"]

                    pool_scores = get_full_retrieval_pool(
                        method, budget, seed, smiles_list, fps, scores)
                    if not pool_scores:
                        continue
                    retrieval_ceiling = min(pool_scores.values())

                    retrieval_gap = ceiling_top1 - retrieval_ceiling
                    budget_gap = retrieval_ceiling - method_top1

                    all_gaps.append({
                        "target": target,
                        "method": method,
                        "budget": budget,
                        "seed": seed,
                        "library_ceiling": float(ceiling_top1),
                        "retrieval_ceiling": float(retrieval_ceiling),
                        "method_top1": float(method_top1),
                        "retrieval_gap": float(retrieval_gap),
                        "budget_gap": float(budget_gap),
                        "pool_size": len(pool_scores),
                    })

    print("\n" + "=" * 80)
    print("GAP DECOMPOSITION SUMMARY")
    print("=" * 80)

    for method in methods:
        for budget in BUDGETS:
            subset = [g for g in all_gaps
                      if g["method"] == method and g["budget"] == budget]
            if not subset:
                continue
            r_gaps = [g["retrieval_gap"] for g in subset]
            b_gaps = [g["budget_gap"] for g in subset]
            pools = [g["pool_size"] for g in subset]
            print(f"\n{method} @ B={budget}:")
            print(f"  Retrieval gap (library - retrieval ceiling): "
                  f"{np.mean(r_gaps):.3f} ± {np.std(r_gaps):.3f} kcal/mol")
            print(f"  Budget gap    (retrieval ceiling - method):  "
                  f"{np.mean(b_gaps):.3f} ± {np.std(b_gaps):.3f} kcal/mol")
            print(f"  Pool size:    {np.mean(pools):.0f} ± {np.std(pools):.0f} molecules")
            r_frac = np.mean([g["retrieval_gap"] / (g["retrieval_gap"] + g["budget_gap"] + 1e-10)
                              for g in subset])
            print(f"  Retrieval fraction of total gap: {r_frac:.1%}")

    out_path = os.path.join(RESULTS_DIR, "oracle_ranker_gap.json")
    with open(out_path, "w") as f:
        json.dump(all_gaps, f, indent=2)
    print(f"\nSaved {len(all_gaps)} gap records to {out_path}")


if __name__ == "__main__":
    main()
