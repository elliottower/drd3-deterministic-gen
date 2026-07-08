"""
Compare SPEC-E method variants on synthetic structured oracle.

The synthetic oracle assigns scores based on fingerprint similarity to
hidden "true binders" — so retrieval strategies that find nearby molecules
actually find better scores, just like real docking.

Variants tested:
  A: Current (15 seeds, 1 round, top-5 expand)
  B: Fewer seeds (8 seeds, more neighbors)
  C: Multi-round (3 rounds of expand-from-best)
  D: Weighted allocation (proportional budget to best seeds)

Run this on synthetic data to pick the best variant BEFORE real experiments.
"""

import json
import os
import time

import numpy as np
from tqdm import tqdm

from filters.medchem_gate import passes_all
from geometry.fingerprints import morgan_fp_rdkit, bulk_tanimoto
from index.build_index import build_fp_index, load_index
from experiments.spec_e_baseline import maxmin_diverse_pick


def make_structured_oracle(zinc_fps, n_binders: int = 20, rng_seed: int = 42):
    """Synthetic oracle where score correlates with proximity to hidden binders."""
    rng = np.random.default_rng(rng_seed)
    n = len(zinc_fps)
    binder_indices = rng.choice(n, size=n_binders, replace=False)

    binder_strengths = rng.uniform(-12.0, -9.0, size=n_binders)

    cache = {}

    def oracle(smiles_idx: int) -> float:
        if smiles_idx in cache:
            return cache[smiles_idx]
        fp = zinc_fps[smiles_idx]
        sims = np.array([
            float(s) for s in
            __import__("rdkit").DataStructs.BulkTanimotoSimilarity(
                fp, [zinc_fps[i] for i in binder_indices])
        ])
        score = float(np.min(binder_strengths * (0.3 + 0.7 * sims)))
        score += rng.normal(0, 0.3)
        cache[smiles_idx] = score
        return score

    return oracle, binder_indices


def variant_a(budget, seed, oracle_fn, zinc_smiles, zinc_fps):
    """Current: 15 seeds, 1 round, top-5 expand."""
    n_seeds = 15
    seed_indices = maxmin_diverse_pick(zinc_fps, n_seeds, seed)

    docked = {}
    for i in seed_indices:
        if passes_all(zinc_smiles[i]):
            docked[i] = oracle_fn(i)

    remaining = budget - len(docked)
    if remaining > 0 and docked:
        best = sorted(docked.items(), key=lambda x: x[1])[:5]
        seen = set(docked.keys())
        candidates = []
        for idx, _ in best:
            sims = bulk_tanimoto(zinc_fps[idx], zinc_fps)
            for j in np.argsort(sims)[::-1]:
                if j not in seen and passes_all(zinc_smiles[j]):
                    candidates.append((j, float(sims[j])))
                    seen.add(j)
                if len(candidates) >= remaining * 3:
                    break
        candidates.sort(key=lambda x: -x[1])
        for j, _ in candidates[:remaining]:
            docked[j] = oracle_fn(j)

    scores = sorted(docked.values())
    return np.mean(scores[:100]), np.mean(scores[:10]), scores[0]


def variant_b(budget, seed, oracle_fn, zinc_smiles, zinc_fps):
    """Fewer seeds (8), more neighbors."""
    n_seeds = 8
    seed_indices = maxmin_diverse_pick(zinc_fps, n_seeds, seed)

    docked = {}
    for i in seed_indices:
        if passes_all(zinc_smiles[i]):
            docked[i] = oracle_fn(i)

    remaining = budget - len(docked)
    if remaining > 0 and docked:
        best = sorted(docked.items(), key=lambda x: x[1])[:5]
        seen = set(docked.keys())
        candidates = []
        for idx, _ in best:
            sims = bulk_tanimoto(zinc_fps[idx], zinc_fps)
            for j in np.argsort(sims)[::-1]:
                if j not in seen and passes_all(zinc_smiles[j]):
                    candidates.append((j, float(sims[j])))
                    seen.add(j)
                if len(candidates) >= remaining * 3:
                    break
        candidates.sort(key=lambda x: -x[1])
        for j, _ in candidates[:remaining]:
            docked[j] = oracle_fn(j)

    scores = sorted(docked.values())
    return np.mean(scores[:100]), np.mean(scores[:10]), scores[0]


def variant_c(budget, seed, oracle_fn, zinc_smiles, zinc_fps):
    """Multi-round: 3 rounds of expand-from-best."""
    n_seeds = 10
    seed_indices = maxmin_diverse_pick(zinc_fps, n_seeds, seed)

    docked = {}
    for i in seed_indices:
        if passes_all(zinc_smiles[i]):
            docked[i] = oracle_fn(i)

    remaining = budget - len(docked)
    n_rounds = 3
    per_round = remaining // n_rounds

    for round_i in range(n_rounds):
        if not docked:
            break
        budget_this_round = per_round if round_i < n_rounds - 1 else remaining
        best = sorted(docked.items(), key=lambda x: x[1])[:3]
        seen = set(docked.keys())
        candidates = []
        for idx, _ in best:
            sims = bulk_tanimoto(zinc_fps[idx], zinc_fps)
            for j in np.argsort(sims)[::-1]:
                if j not in seen and passes_all(zinc_smiles[j]):
                    candidates.append((j, float(sims[j])))
                    seen.add(j)
                if len(candidates) >= budget_this_round * 3:
                    break
        candidates.sort(key=lambda x: -x[1])
        for j, _ in candidates[:budget_this_round]:
            docked[j] = oracle_fn(j)
            remaining -= 1

    scores = sorted(docked.values())
    return np.mean(scores[:100]), np.mean(scores[:10]), scores[0]


def variant_d(budget, seed, oracle_fn, zinc_smiles, zinc_fps):
    """Weighted allocation: budget proportional to seed quality."""
    n_seeds = 12
    seed_indices = maxmin_diverse_pick(zinc_fps, n_seeds, seed)

    docked = {}
    for i in seed_indices:
        if passes_all(zinc_smiles[i]):
            docked[i] = oracle_fn(i)

    remaining = budget - len(docked)
    if remaining > 0 and docked:
        best = sorted(docked.items(), key=lambda x: x[1])[:5]
        best_scores = np.array([s for _, s in best])
        weights = np.exp(-best_scores)
        weights /= weights.sum()
        allocations = (weights * remaining).astype(int)
        allocations[-1] = remaining - allocations[:-1].sum()

        seen = set(docked.keys())
        for (idx, _), alloc in zip(best, allocations):
            if alloc <= 0:
                continue
            sims = bulk_tanimoto(zinc_fps[idx], zinc_fps)
            candidates = []
            for j in np.argsort(sims)[::-1]:
                if j not in seen and passes_all(zinc_smiles[j]):
                    candidates.append(j)
                    seen.add(j)
                if len(candidates) >= alloc:
                    break
            for j in candidates:
                docked[j] = oracle_fn(j)

    scores = sorted(docked.values())
    return np.mean(scores[:100]), np.mean(scores[:10]), scores[0]


def main():
    index_path = "data/zinc_fp_index.pkl"
    if os.path.exists(index_path):
        print("Loading index...")
        zinc_smiles, zinc_fps = load_index(index_path)
    else:
        print("ERROR: Run spec_e_baseline.py --synthetic first to build index")
        return

    budget = 100
    n_trials = 5
    variants = {
        "A (current: 15 seeds)": variant_a,
        "B (fewer: 8 seeds)": variant_b,
        "C (multi-round: 3×)": variant_c,
        "D (weighted alloc)": variant_d,
    }

    print(f"\nComparing {len(variants)} variants | budget={budget} | "
          f"{n_trials} trials each")
    print(f"{'='*70}")

    results = {}
    for name, fn in variants.items():
        top100s, top10s, top1s = [], [], []
        for trial in range(n_trials):
            oracle_seed = 1000 + trial
            run_seed = 20260707 + trial
            oracle_fn, _ = make_structured_oracle(
                zinc_fps, n_binders=20, rng_seed=oracle_seed)
            t100, t10, t1 = fn(budget, run_seed, oracle_fn,
                               zinc_smiles, zinc_fps)
            top100s.append(t100)
            top10s.append(t10)
            top1s.append(t1)

        results[name] = {
            "top100_mean": np.mean(top100s),
            "top100_std": np.std(top100s),
            "top10_mean": np.mean(top10s),
            "top1_mean": np.mean(top1s),
        }
        print(f"  {name:30s} | top100: {np.mean(top100s):.3f} ± {np.std(top100s):.3f} "
              f"| top10: {np.mean(top10s):.3f} | top1: {np.mean(top1s):.3f}")

    print(f"\n{'='*70}")
    best = min(results.items(), key=lambda x: x[1]["top100_mean"])
    print(f"  BEST: {best[0]} (top100: {best[1]['top100_mean']:.3f})")

    out_path = "results/method_comparison.json"
    os.makedirs("results", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved to {out_path}")


if __name__ == "__main__":
    main()
