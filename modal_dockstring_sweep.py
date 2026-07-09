"""
Modal wrapper: DOCKSTRING 10-seed sweep with intermediate budgets.

CPU-only — all scores are precomputed lookups, no docking needed.
Fan out across targets: each container handles one target across all
seeds × budgets × methods. Results saved to Modal volume.

58 targets × 10 seeds × 6 budgets × 3 methods = 10,440 runs.
Existing results (3 seeds × 4 budgets) are skipped automatically.
"""

import modal

app = modal.App("dockstring-10seed-sweep")

ALL_SEEDS = [
    20260701, 20260702, 20260703, 20260704, 20260705,
    20260706, 20260707, 20260708, 20260709, 20260710,
]
ALL_BUDGETS = [100, 200, 300, 500, 1000, 5000]
METHODS = ["retrieval_only", "spec_e", "spec_e_plus"]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "tqdm", "rdkit", "matplotlib")
    .add_local_dir(".", remote_path="/workspace")
)

vol = modal.Volume.from_name("dockstring-sweep-results", create_if_missing=True)


@app.function(
    image=image,
    volumes={"/results": vol},
    timeout=86400,
    cpu=4,
    memory=4096,
)
def run_target_sweep(target: str):
    import sys
    sys.path.insert(0, "/workspace")

    import json
    import math
    import os
    import time

    import numpy as np

    from experiments.dockstring_sweep import load_dockstring_dataset, make_lookup_oracle
    from experiments.spec_e_baseline import maxmin_diverse_pick, run_spec_e
    from experiments.spec_e_plus import run_spec_e_plus
    from experiments.retrieval_only import run_retrieval_only
    from index.build_index import load_index

    t_start = time.time()
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] Starting target: {target}")

    dataset = load_dockstring_dataset("/workspace/data/dockstring-dataset.tsv")
    smiles_list, fps = load_index("/workspace/data/dockstring_fp_index.pkl")

    scores = dataset[target]
    oracle = make_lookup_oracle(scores)
    results_dir = f"/results/dockstring_sweep/{target}"

    total = len(ALL_SEEDS) * len(ALL_BUDGETS) * len(METHODS)
    done = 0
    skipped = 0

    for seed in ALL_SEEDS:
        for budget in ALL_BUDGETS:
            for method in METHODS:
                fname = f"{method}_budget{budget}_seed{seed}.json"
                fpath = os.path.join(results_dir, fname)
                if os.path.exists(fpath):
                    skipped += 1
                    done += 1
                    continue

                if method == "retrieval_only":
                    run_retrieval_only(budget, seed, oracle, smiles_list, fps, results_dir)
                elif method == "spec_e":
                    run_spec_e(budget, seed, oracle, smiles_list, fps, results_dir)
                elif method == "spec_e_plus":
                    run_spec_e_plus(budget, seed, oracle, smiles_list, fps, results_dir)

                done += 1
                if done % 10 == 0:
                    ts = time.strftime("%H:%M:%S")
                    elapsed = time.time() - t_start
                    print(f"[{ts}] {target}: {done}/{total} done "
                          f"({skipped} skipped, {elapsed:.0f}s elapsed)")

    vol.commit()

    elapsed = time.time() - t_start
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] DONE {target}: {total} runs ({skipped} skipped) in {elapsed:.0f}s")
    return {"target": target, "total": total, "skipped": skipped, "elapsed": elapsed}


STANDARD_TARGETS = [
    "ABL1", "ACHE", "ADAM17", "ADORA2A", "ADRB1", "ADRB2", "AKT1", "AKT2",
    "AR", "BACE1", "CA2", "CASP3", "CDK2", "CSF1R", "CYP2C9", "CYP3A4",
    "DHFR", "DPP4", "DRD2", "DRD3", "EGFR", "ESR1", "ESR2", "F10", "F2",
    "FGFR1", "GBA", "HMGCR", "HSD11B1", "HSP90AA1", "IGF1R", "JAK2", "KDR",
    "KIT", "LCK", "MAOB", "MAP2K1", "MAPK1", "MAPK14", "MAPKAPK2", "MET",
    "MMP13", "NOS1", "NR3C1", "PARP1", "PDE5A", "PGR", "PLK1", "PPARA",
    "PPARG", "PTGS2", "PTK2", "PTPN1", "REN", "ROCK1", "SRC", "THRB",
]


@app.local_entrypoint()
def main():
    import json
    import os

    targets = STANDARD_TARGETS

    print(f"Launching {len(targets)} targets × {len(ALL_SEEDS)} seeds × "
          f"{len(ALL_BUDGETS)} budgets × {len(METHODS)} methods")
    print(f"= {len(targets) * len(ALL_SEEDS) * len(ALL_BUDGETS) * len(METHODS)} "
          f"total runs (existing results will be skipped)\n")

    results = []
    for result in run_target_sweep.map(targets):
        results.append(result)
        print(f"  {result['target']:15s} | {result['total']} runs | "
              f"{result['skipped']} skipped | {result['elapsed']:.0f}s")

    print(f"\nAll {len(results)} targets complete.")

    os.makedirs("results", exist_ok=True)
    with open("results/modal_10seed_sweep_summary.json", "w") as f:
        json.dump(results, f, indent=2)
