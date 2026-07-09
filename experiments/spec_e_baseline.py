"""
SPEC-E: Pure fingerprint nearest-neighbor screen (baseline).

Retrieve the ZINC molecules most similar (Tanimoto on Morgan FP) to a set of
known DRD3 active seeds, dock them, return top-100. Zero optimization.

This is the day-1 baseline and sanity check for the full pipeline.
Expected ceiling: best-in-data (top100 ~ -12).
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


_maxmin_cache: dict[tuple[int, int], list[int]] = {}


def maxmin_diverse_pick(fps, k: int, seed: int) -> list[int]:
    """Deterministic MaxMin diversity pick from fingerprints."""
    cache_key = (k, seed)
    if cache_key in _maxmin_cache:
        return _maxmin_cache[cache_key]
    rng = np.random.default_rng(seed)
    n = len(fps)
    if k >= n:
        result = list(range(n))
        _maxmin_cache[cache_key] = result
        return result
    first = int(rng.integers(0, n))
    picked = [first]
    min_dists = np.ones(n, dtype=np.float32)
    for _ in range(k - 1):
        last_fp = fps[picked[-1]]
        sims = np.array(
            [float(s) for s in
             __import__("rdkit").DataStructs.BulkTanimotoSimilarity(last_fp, fps)],
            dtype=np.float32
        )
        dists = 1.0 - sims
        min_dists = np.minimum(min_dists, dists)
        min_dists[picked] = -1.0
        next_idx = int(np.argmax(min_dists))
        picked.append(next_idx)
    _maxmin_cache[cache_key] = picked
    return picked


def run_spec_e(budget: int, seed: int, oracle_fn, zinc_smiles: list[str],
               zinc_fps: list, results_dir: str) -> dict[str, float]:
    """
    Run SPEC-E: retrieve diverse seeds, dock them, retrieve neighbors of best,
    dock filtered neighbors, return top-100.
    """
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] SPEC-E | budget={budget} | seed={seed}")

    SEED_BUDGET = {100: 15, 500: 40, 1000: 60, 5000: 150}
    if budget in SEED_BUDGET:
        n_seeds = min(SEED_BUDGET[budget], len(zinc_smiles))
    else:
        n_seeds = min(max(budget // 3, 1), len(zinc_smiles))
        print(f"  WARNING: budget {budget} not in pre-registered set "
              f"{set(SEED_BUDGET)}; using exploratory allocation")
    print(f"  Selecting {n_seeds} diverse seeds via MaxMin...")
    seed_indices = maxmin_diverse_pick(zinc_fps, n_seeds, seed)
    seed_smiles = [zinc_smiles[i] for i in seed_indices]

    fstats = filter_stats(seed_smiles)
    print(f"  Filter stats on seeds: {fstats}")

    filtered_seeds = [s for s in seed_smiles if passes_all(s)]
    print(f"  {len(filtered_seeds)} seeds pass filter gate")

    if len(filtered_seeds) > budget:
        filtered_seeds = filtered_seeds[:budget]

    print(f"  Docking {len(filtered_seeds)} seeds...")
    docked = {}
    for s in tqdm(filtered_seeds, desc="Docking seeds"):
        score = oracle_fn(s)
        docked[s] = score

    calls_used = len(docked)
    remaining = budget - calls_used
    print(f"  {calls_used} calls used on seeds, {remaining} remaining")

    if remaining > 0 and len(docked) > 0:
        best_seeds = sorted(docked.items(), key=lambda x: x[1])[:5]
        print(f"  Best seeds: {[(s[:30], f'{v:.2f}') for s, v in best_seeds]}")

        neighbors_seen = set(docked.keys())
        neighbor_candidates = []
        for best_smi, _ in best_seeds:
            best_fp = morgan_fp_rdkit(best_smi)
            if best_fp is None:
                continue
            sims = bulk_tanimoto(best_fp, zinc_fps)
            top_idx = np.argsort(sims)[::-1]
            for idx in top_idx:
                s = zinc_smiles[idx]
                if s not in neighbors_seen and passes_all(s):
                    neighbor_candidates.append((s, float(sims[idx])))
                    neighbors_seen.add(s)
                if len(neighbor_candidates) >= remaining * 3:
                    break

        neighbor_candidates.sort(key=lambda x: -x[1])
        to_dock = [s for s, _ in neighbor_candidates[:remaining]]
        print(f"  Docking {len(to_dock)} filtered neighbors...")
        for s in tqdm(to_dock, desc="Docking neighbors"):
            score = oracle_fn(s)
            docked[s] = score

    top100 = dict(sorted(docked.items(), key=lambda x: x[1])[:100])

    scores = list(top100.values())
    result_summary = {
        "spec": "E",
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
    out_path = os.path.join(results_dir, f"spec_e_budget{budget}_seed{seed}.json")
    with open(out_path, "w") as f:
        json.dump({"summary": result_summary, "top100": top100}, f, indent=2)
    print(f"  Saved to {out_path}")

    return top100


def main():
    parser = argparse.ArgumentParser(description="SPEC-E: fingerprint retrieval baseline")
    parser.add_argument("--budget", type=int, default=100,
                        choices=[100, 500, 1000, 5000])
    parser.add_argument("--seed", type=int, default=20260707)
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic scores (no Vina) for pipeline testing")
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
        print("=== SYNTHETIC MODE (no Vina) ===")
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
    run_spec_e(args.budget, args.seed, oracle_fn, zinc_smiles, zinc_fps, results_dir)


if __name__ == "__main__":
    main()
