"""
Gap decomposition for all 57 standard DOCKSTRING targets.
Extends oracle_ranker_gap.py from 10 targets to 57, with 10 seeds.

Uses only precomputed DOCKSTRING scores — no new docking.
Output: results/dockstring_sweep/gap_decomposition_57.json
Figure: figures/fig3_gap_decomposition.pdf
"""
import json
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from tqdm import tqdm

sys.path.insert(0, ".")
from experiments.dockstring_sweep import load_dockstring_dataset
from experiments.spec_e_baseline import maxmin_diverse_pick
from filters.medchem_gate import passes_all
from geometry.fingerprints import morgan_fp_rdkit, bulk_tanimoto
from index.build_index import load_index


ALL_SEEDS = [
    20260701, 20260702, 20260703, 20260704, 20260705,
    20260706, 20260707, 20260708, 20260709, 20260710,
]
BUDGET = 100
EXCLUDE = {"multiobjective_F2_QED", "selectivity", "PPARD"}
RESULTS_DIR = "results/dockstring_sweep"

SEED_ALLOC_EXPANSION = {100: 15, 500: 40, 1000: 60, 5000: 150}
SEED_ALLOC_ITERATIVE = {100: 10, 500: 25, 1000: 40, 5000: 100}


def get_full_pool(method, seed, smiles_list, fps, scores, filter_cache):
    if method == "retrieval_only":
        alloc = SEED_ALLOC_EXPANSION
    elif method == "spec_e":
        alloc = SEED_ALLOC_EXPANSION
    else:
        alloc = SEED_ALLOC_ITERATIVE

    n_seeds = min(alloc[BUDGET], len(smiles_list))
    seed_indices = maxmin_diverse_pick(fps, n_seeds, seed)
    seed_smiles = [smiles_list[i] for i in seed_indices]
    filtered_seeds = [s for s in seed_smiles if filter_cache.get(s, False)]

    pool = set(filtered_seeds)
    pool_scores = {}
    for s in filtered_seeds:
        if s in scores and not math.isnan(scores[s]):
            pool_scores[s] = scores[s]

    if method == "retrieval_only":
        return pool_scores

    best_seeds = sorted(pool_scores.items(), key=lambda x: x[1])[:5]
    for best_smi, _ in best_seeds:
        best_fp = morgan_fp_rdkit(best_smi)
        if best_fp is None:
            continue
        sims = bulk_tanimoto(best_fp, fps)
        top_idx = np.argsort(sims)[::-1]
        for idx in top_idx[:2000]:
            s = smiles_list[idx]
            if s not in pool and filter_cache.get(s, False) and s in scores:
                if not math.isnan(scores[s]):
                    pool_scores[s] = scores[s]
                    pool.add(s)

    return pool_scores


def plot_gap_decomposition(gap_data, targets, random_gaps, out_path):
    fig, ax = plt.subplots(figsize=(8, 14))

    retrieval_gaps = []
    budget_gaps = []
    random_total_gaps = []
    for t in targets:
        d = gap_data[t]["spec_e"]
        retrieval_gaps.append(abs(d["retrieval_gap_mean"]))
        budget_gaps.append(abs(d["budget_gap_mean"]))
        random_total_gaps.append(abs(random_gaps.get(t, 0.0)))

    total = [r + b for r, b in zip(retrieval_gaps, budget_gaps)]
    budget_frac = [b / (t + 1e-10) for b, t in zip(budget_gaps, total)]
    sort_idx = np.argsort(budget_frac)[::-1]

    sorted_targets = [targets[i] for i in sort_idx]
    sorted_retrieval = [retrieval_gaps[i] for i in sort_idx]
    sorted_budget = [budget_gaps[i] for i in sort_idx]
    sorted_random = [random_total_gaps[i] for i in sort_idx]

    y = np.arange(len(sorted_targets))

    ax.barh(y, sorted_budget, color="#3182BD", label="Budget gap (surrogate would help)")
    ax.barh(y, sorted_retrieval, left=sorted_budget, color="#E6550D",
            label="Retrieval gap (generation needed)")
    ax.scatter(sorted_random, y, marker="D", color="#31A354", s=18, zorder=5,
               label="Random baseline gap")

    ax.set_yticks(y)
    ax.set_yticklabels(sorted_targets, fontsize=7)
    ax.set_xlabel("Gap from library ceiling (kcal/mol)", fontsize=11)
    ax.set_title("Oracle-ranker gap decomposition (expansion, B=100)", fontsize=12)
    ax.legend(loc="lower right", fontsize=9)
    ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.savefig(out_path.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    print(f"Saved {out_path}")
    plt.close()


def main():
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] Loading DOCKSTRING dataset...")
    dataset = load_dockstring_dataset("data/dockstring-dataset.tsv")
    targets = sorted([t for t in dataset.keys() if t not in EXCLUDE])
    print(f"  {len(targets)} standard targets\n")

    print("Loading FP index...")
    smiles_list, fps = load_index("data/dockstring_fp_index.pkl")

    all_smiles = set()
    for t in targets:
        all_smiles.update(s for s, v in dataset[t].items() if not math.isnan(v))
    print(f"[{time.strftime('%H:%M:%S')}] Precomputing filter for {len(all_smiles)} SMILES...")
    filter_cache = {}
    for s in tqdm(all_smiles, desc="Filtering"):
        filter_cache[s] = passes_all(s)
    n_pass = sum(filter_cache.values())
    print(f"[{time.strftime('%H:%M:%S')}] {n_pass}/{len(all_smiles)} pass filter\n")

    ceilings = {}
    for target in targets:
        scores = dataset[target]
        valid = {s: v for s, v in scores.items() if not math.isnan(v)}
        ceilings[target] = min(valid.values())

    methods = ["retrieval_only", "spec_e", "spec_e_plus"]
    gap_data = {}

    print(f"Computing gap decomposition: {len(targets)} targets x "
          f"{len(ALL_SEEDS)} seeds x {len(methods)} methods @ B={BUDGET}\n")

    for target in tqdm(targets, desc="Targets"):
        scores = {s: v for s, v in dataset[target].items() if not math.isnan(v)}
        ceiling = ceilings[target]
        gap_data[target] = {}

        for method in methods:
            r_gaps, b_gaps, pools = [], [], []
            for seed in ALL_SEEDS:
                result_path = os.path.join(
                    RESULTS_DIR, target,
                    f"{method}_budget{BUDGET}_seed{seed}.json")
                if not os.path.exists(result_path):
                    continue
                with open(result_path) as f:
                    method_top1 = json.load(f)["summary"]["top1"]

                pool_scores = get_full_pool(
                    method, seed, smiles_list, fps, scores, filter_cache)
                if not pool_scores:
                    continue

                retrieval_ceiling = min(pool_scores.values())
                r_gap = ceiling - retrieval_ceiling
                b_gap = retrieval_ceiling - method_top1

                r_gaps.append(r_gap)
                b_gaps.append(b_gap)
                pools.append(len(pool_scores))

            if r_gaps:
                gap_data[target][method] = {
                    "retrieval_gap_mean": float(np.mean(r_gaps)),
                    "retrieval_gap_std": float(np.std(r_gaps)),
                    "budget_gap_mean": float(np.mean(b_gaps)),
                    "budget_gap_std": float(np.std(b_gaps)),
                    "pool_size_mean": float(np.mean(pools)),
                    "pool_size_std": float(np.std(pools)),
                    "n_seeds": len(r_gaps),
                }

    out_path = os.path.join(RESULTS_DIR, "gap_decomposition_57.json")
    with open(out_path, "w") as f:
        json.dump(gap_data, f, indent=2)
    print(f"\nSaved to {out_path}")

    for method in methods:
        subset = [gap_data[t][method] for t in targets
                  if method in gap_data[t]]
        if not subset:
            continue
        mean_r = np.mean([d["retrieval_gap_mean"] for d in subset])
        mean_b = np.mean([d["budget_gap_mean"] for d in subset])
        mean_pool = np.mean([d["pool_size_mean"] for d in subset])
        total = abs(mean_r) + abs(mean_b)
        b_frac = abs(mean_b) / (total + 1e-10)
        print(f"\n{method} @ B={BUDGET} (n={len(subset)} targets):")
        print(f"  Retrieval gap: {mean_r:.3f} kcal/mol")
        print(f"  Budget gap:    {mean_b:.3f} kcal/mol")
        print(f"  Budget fraction: {b_frac:.1%}")
        print(f"  Pool size:     {mean_pool:.0f}")

    # Random baseline gap per target (ceiling - random top-1 at B=100)
    random_gaps = {}
    for target in targets:
        ceiling = ceilings[target]
        rand_top1s = []
        for seed in ALL_SEEDS:
            fpath = os.path.join(RESULTS_DIR, target,
                                 f"random_budget{BUDGET}_seed{seed}.json")
            if os.path.exists(fpath):
                with open(fpath) as f:
                    rand_top1s.append(json.load(f)["summary"]["top1"])
        if rand_top1s:
            random_gaps[target] = ceiling - float(np.mean(rand_top1s))

    plot_gap_decomposition(gap_data, targets, random_gaps,
                           "figures/fig3_gap_decomposition.pdf")

    # Crossover regression: what predicts where expansion beats iterative?
    print("\n" + "=" * 80)
    print("CROSSOVER REGRESSION")
    print("=" * 80)

    crossover_data = []
    for target in targets:
        ceiling = ceilings[target]
        exp_wins_at = []
        for b in [100, 200, 300, 500, 1000, 5000]:
            exp_scores, iter_scores = [], []
            for seed in ALL_SEEDS:
                exp_path = os.path.join(RESULTS_DIR, target,
                                        f"spec_e_budget{b}_seed{seed}.json")
                iter_path = os.path.join(RESULTS_DIR, target,
                                          f"spec_e_plus_budget{b}_seed{seed}.json")
                if os.path.exists(exp_path) and os.path.exists(iter_path):
                    with open(exp_path) as f:
                        exp_scores.append(json.load(f)["summary"]["top1"])
                    with open(iter_path) as f:
                        iter_scores.append(json.load(f)["summary"]["top1"])
            if exp_scores and np.mean(exp_scores) < np.mean(iter_scores):
                exp_wins_at.append(b)

        crossover_budget = min(exp_wins_at) if exp_wins_at else 10000

        pool_coverage = 0.0
        if "spec_e" in gap_data.get(target, {}):
            d = gap_data[target]["spec_e"]
            total_gap = abs(d["retrieval_gap_mean"]) + abs(d["budget_gap_mean"])
            pool_coverage = 1.0 - abs(d["retrieval_gap_mean"]) / (total_gap + 1e-10)

        valid_scores = [v for v in dataset[target].values() if not math.isnan(v)]
        filter_pass = sum(1 for s in dataset[target] if filter_cache.get(s, False))
        filter_rate = filter_pass / len(valid_scores) if valid_scores else 0

        crossover_data.append({
            "target": target,
            "crossover_budget": crossover_budget,
            "ceiling": ceiling,
            "pool_coverage": pool_coverage,
            "filter_rate": filter_rate,
        })

    if crossover_data:
        ceilings_arr = np.array([d["ceiling"] for d in crossover_data])
        coverage_arr = np.array([d["pool_coverage"] for d in crossover_data])
        filter_arr = np.array([d["filter_rate"] for d in crossover_data])
        crossover_arr = np.array([d["crossover_budget"] for d in crossover_data])

        for name, x in [("ceiling", ceilings_arr),
                         ("pool_coverage", coverage_arr),
                         ("filter_rate", filter_arr)]:
            r, p = stats.spearmanr(x, crossover_arr)
            print(f"  {name:20s}  Spearman r={r:.3f}  p={p:.4f}")

        # Simple OLS with all three predictors
        X = np.column_stack([ceilings_arr, coverage_arr, filter_arr])
        X = np.column_stack([np.ones(len(X)), X])
        y = crossover_arr
        try:
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            y_hat = X @ beta
            ss_res = np.sum((y - y_hat) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            print(f"\n  OLS R^2 = {r2:.3f}")
            print(f"  Coefficients: intercept={beta[0]:.1f}, "
                  f"ceiling={beta[1]:.1f}, coverage={beta[2]:.1f}, "
                  f"filter={beta[3]:.1f}")
        except np.linalg.LinAlgError:
            print("  OLS failed (singular matrix)")

        regression_path = os.path.join(RESULTS_DIR, "crossover_regression.json")
        with open(regression_path, "w") as f:
            json.dump(crossover_data, f, indent=2)
        print(f"\n  Saved to {regression_path}")


if __name__ == "__main__":
    main()
