"""
Parallel DOCKSTRING sweep: run remaining (target, budget, seed, method) jobs
across multiple processes. Skips any result files that already exist on disk.

Uses multiprocessing with shared data loaded once per worker (not per job).
"""

import argparse
import json
import math
import os
import time
from multiprocessing import Pool, current_process

import numpy as np
from tqdm import tqdm

from experiments.dockstring_sweep import load_dockstring_dataset, make_lookup_oracle
from experiments.spec_e_baseline import maxmin_diverse_pick, run_spec_e, _maxmin_cache
from experiments.spec_e_plus import run_spec_e_plus
from index.build_index import load_index


_worker_data = {}


def _init_worker(tsv_path: str, index_path: str):
    dataset = load_dockstring_dataset(tsv_path)
    smiles_list, fps = load_index(index_path)

    seeds = [20260707, 20260708, 20260709]
    budgets_k = [
        (1000, 60), (1000, 40),
        (5000, 150), (5000, 100),
    ]
    print(f"[{current_process().name}] Pre-warming MaxMin cache...")
    for seed in seeds:
        for _, k in budgets_k:
            maxmin_diverse_pick(fps, k, seed)
    print(f"[{current_process().name}] Cache warm: {len(_maxmin_cache)} entries")

    _worker_data["dataset"] = dataset
    _worker_data["smiles_list"] = smiles_list
    _worker_data["fps"] = fps


def _run_job(job: dict) -> dict:
    target = job["target"]
    budget = job["budget"]
    seed = job["seed"]
    method = job["method"]
    results_dir = job["results_dir"]

    dataset = _worker_data["dataset"]
    smiles_list = _worker_data["smiles_list"]
    fps = _worker_data["fps"]

    scores = dataset[target]
    oracle = make_lookup_oracle(scores)
    out_dir = os.path.join(results_dir, target)

    if method == "spec_e":
        run_spec_e(budget, seed, oracle, smiles_list, fps, out_dir)
    else:
        run_spec_e_plus(budget, seed, oracle, smiles_list, fps, out_dir)

    fname = f"{method}_budget{budget}_seed{seed}.json"
    with open(os.path.join(out_dir, fname)) as f:
        summary = json.load(f)["summary"]

    return {
        "target": target, "method": method, "budget": budget,
        "seed": seed, "top100_mean": summary["top100_mean"],
    }


def find_missing_jobs(results_dir: str, targets: list[str],
                      budgets: list[int], seeds: list[int]) -> list[dict]:
    jobs = []
    for target in targets:
        for budget in budgets:
            for seed in seeds:
                for method in ["spec_e", "spec_e_plus"]:
                    fname = f"{method}_budget{budget}_seed{seed}.json"
                    fpath = os.path.join(results_dir, target, fname)
                    if not os.path.exists(fpath):
                        jobs.append({
                            "target": target, "budget": budget,
                            "seed": seed, "method": method,
                            "results_dir": results_dir,
                        })
    return jobs


def main():
    parser = argparse.ArgumentParser(
        description="Parallel DOCKSTRING sweep (skips existing results)")
    parser.add_argument("--tsv", default="data/dockstring-dataset.tsv")
    parser.add_argument("--index-path", default="data/dockstring_fp_index.pkl")
    parser.add_argument("--budgets", type=int, nargs="+", default=[1000, 5000])
    parser.add_argument("--seeds", type=int, nargs="+",
                        default=[20260707, 20260708, 20260709])
    parser.add_argument("--results-dir", default="results/dockstring_sweep")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    print("Loading dataset to enumerate targets...")
    dataset = load_dockstring_dataset(args.tsv)
    all_targets = sorted(dataset.keys())
    print(f"  {len(all_targets)} targets")

    jobs = find_missing_jobs(
        args.results_dir, all_targets, args.budgets, args.seeds)
    print(f"\n{len(jobs)} jobs remaining (skipped existing results)")

    if not jobs:
        print("Nothing to do!")
        return

    by_budget = {}
    for j in jobs:
        by_budget.setdefault(j["budget"], 0)
        by_budget[j["budget"]] += 1
    for b, n in sorted(by_budget.items()):
        print(f"  Budget {b}: {n} jobs")

    print(f"\nLaunching {args.workers} workers...")
    t0 = time.time()

    with Pool(
        processes=args.workers,
        initializer=_init_worker,
        initargs=(args.tsv, args.index_path),
    ) as pool:
        results = []
        for result in pool.imap_unordered(_run_job, jobs):
            results.append(result)
            elapsed = time.time() - t0
            done = len(results)
            rate = done / elapsed * 60
            remaining = (len(jobs) - done) / (done / elapsed) if done else 0
            print(f"  [{done}/{len(jobs)}] {result['target']:12s} | "
                  f"{result['method']:12s} | B={result['budget']:5d} | "
                  f"top100={result['top100_mean']:.3f} | "
                  f"{rate:.1f} jobs/min | ~{remaining/60:.1f}h left")

    elapsed = time.time() - t0
    print(f"\nDone! {len(results)} jobs in {elapsed/60:.1f} minutes")


if __name__ == "__main__":
    main()
