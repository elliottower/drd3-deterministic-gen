"""
SPEC-E+: Multi-round fingerprint retrieval.

Improvement over SPEC-E: instead of one round of seed→neighbor expansion,
performs 3 rounds of expand-from-best. Each round refines toward
higher-scoring regions of chemical space.

Selected from 4 candidate strategies on synthetic structured oracle.
No real docking scores used during method selection.
"""

import argparse
import json
import os
import time

import numpy as np
from tqdm import tqdm

from filters.medchem_gate import passes_all, filter_stats
from geometry.fingerprints import morgan_fp_rdkit, bulk_tanimoto
from index.build_index import build_fp_index, save_index, load_index
from experiments.spec_e_baseline import maxmin_diverse_pick


SEED_BUDGET = {100: 10, 500: 25, 1000: 40, 5000: 100}
N_ROUNDS = 3
TOP_K_PER_ROUND = 3


def run_spec_e_plus(budget: int, seed: int, oracle_fn, zinc_smiles: list[str],
                    zinc_fps: list, results_dir: str) -> dict[str, float]:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] SPEC-E+ | budget={budget} | seed={seed}")

    if budget in SEED_BUDGET:
        n_seeds = min(SEED_BUDGET[budget], len(zinc_smiles))
    else:
        n_seeds = min(max(budget // 10, 1), len(zinc_smiles))
        print(f"  WARNING: budget {budget} not in pre-registered set")

    print(f"  Selecting {n_seeds} diverse seeds via MaxMin...")
    seed_indices = maxmin_diverse_pick(zinc_fps, n_seeds, seed)
    seed_smiles = [zinc_smiles[i] for i in seed_indices]

    fstats = filter_stats(seed_smiles)
    print(f"  Filter stats on seeds: {fstats}")

    filtered_seeds = [(s, i) for s, i in zip(seed_smiles, seed_indices)
                      if passes_all(s)]
    print(f"  {len(filtered_seeds)} seeds pass filter gate")

    docked = {}
    for s, _ in filtered_seeds[:budget]:
        score = oracle_fn(s)
        docked[s] = score

    remaining = budget - len(docked)
    print(f"  {len(docked)} calls used on seeds, {remaining} remaining")

    per_round = remaining // N_ROUNDS
    seen = set(docked.keys())

    for round_i in range(N_ROUNDS):
        if remaining <= 0 or not docked:
            break

        budget_this_round = per_round if round_i < N_ROUNDS - 1 else remaining

        best = sorted(docked.items(), key=lambda x: x[1])[:TOP_K_PER_ROUND]
        print(f"  Round {round_i+1}/{N_ROUNDS}: expanding top-{len(best)}, "
              f"budget={budget_this_round}")

        candidates = []
        for best_smi, best_score in best:
            best_fp = morgan_fp_rdkit(best_smi)
            if best_fp is None:
                continue
            sims = bulk_tanimoto(best_fp, zinc_fps)
            for idx in np.argsort(sims)[::-1]:
                s = zinc_smiles[idx]
                if s not in seen and passes_all(s):
                    candidates.append((s, float(sims[idx])))
                    seen.add(s)
                if len(candidates) >= budget_this_round * 3:
                    break

        candidates.sort(key=lambda x: -x[1])
        to_dock = [s for s, _ in candidates[:budget_this_round]]
        for s in tqdm(to_dock, desc=f"Round {round_i+1}"):
            score = oracle_fn(s)
            docked[s] = score
            remaining -= 1

    top100 = dict(sorted(docked.items(), key=lambda x: x[1])[:100])

    scores = list(top100.values())
    result_summary = {
        "spec": "E+",
        "budget": budget,
        "seed": seed,
        "total_docked": len(docked),
        "top100_mean": float(np.mean(scores)) if scores else 0.0,
        "top10_mean": float(np.mean(sorted(scores)[:10])) if len(scores) >= 10 else 0.0,
        "top1": float(min(scores)) if scores else 0.0,
        "n_pass_filter": sum(1 for s in top100 if passes_all(s)),
        "n_rounds": N_ROUNDS,
        "timestamp": timestamp,
    }
    print(f"\n  Results: top100={result_summary['top100_mean']:.3f}, "
          f"top10={result_summary['top10_mean']:.3f}, "
          f"top1={result_summary['top1']:.3f}")

    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir,
                            f"spec_e_plus_budget{budget}_seed{seed}.json")
    with open(out_path, "w") as f:
        json.dump({"summary": result_summary, "top100": top100}, f, indent=2)
    print(f"  Saved to {out_path}")

    return top100


def main():
    parser = argparse.ArgumentParser(description="SPEC-E+: multi-round retrieval")
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260707)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--index-path", type=str, default="data/zinc_fp_index.pkl")
    parser.add_argument("--receptor", type=str, default="data/3pbl.pdbqt")
    args = parser.parse_args()

    if os.path.exists(args.index_path):
        print(f"Loading pre-built index from {args.index_path}...")
        zinc_smiles, zinc_fps = load_index(args.index_path)
    else:
        print("Building fingerprint index (first run)...")
        from oracle.download_data import download_zinc250k, load_zinc_smiles
        csv_path = download_zinc250k()
        smiles_list = load_zinc_smiles(csv_path)
        zinc_smiles, zinc_fps = build_fp_index(smiles_list)
        os.makedirs(os.path.dirname(args.index_path), exist_ok=True)
        save_index(zinc_smiles, zinc_fps, args.index_path)

    if args.synthetic:
        print("=== SYNTHETIC MODE ===")
        rng = np.random.default_rng(args.seed)
        synthetic_scores = {}

        def oracle_fn(smiles: str) -> float:
            if smiles not in synthetic_scores:
                synthetic_scores[smiles] = float(rng.normal(-8.0, 2.0))
            return synthetic_scores[smiles]
    else:
        print("=== REAL MODE (Vina docking) ===")
        from oracle.download_data import download_receptor
        from oracle.vina_oracle import VinaOracle
        receptor_path = args.receptor
        if not os.path.exists(receptor_path):
            receptor_path = download_receptor()
        oracle = VinaOracle(receptor_path)

        def oracle_fn(smiles: str) -> float:
            return oracle(smiles)

    results_dir = f"results/drd3_{args.budget}"
    run_spec_e_plus(args.budget, args.seed, oracle_fn,
                    zinc_smiles, zinc_fps, results_dir)


if __name__ == "__main__":
    main()
