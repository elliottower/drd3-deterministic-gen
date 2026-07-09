"""
Multi-objective experiment: F2 docking + QED.

DOCKSTRING benchmark task: find molecules that dock well to Factor II (thrombin,
coagulation factor F2) while maintaining high drug-likeness (QED score).

Oracle: docking_score(F2) - lambda * QED
Lower is better for docking, higher is better for QED, so we use:
  score = docking_score - qed_weight * QED

This tests whether fingerprint retrieval can handle multi-objective optimization.
"""

import json
import math
import os
import sys

import numpy as np
from rdkit import Chem
from rdkit.Chem import QED as QEDModule

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.dockstring_sweep import load_dockstring_dataset, make_lookup_oracle
from experiments.spec_e_baseline import run_spec_e
from experiments.spec_e_plus import run_spec_e_plus
from filters.medchem_gate import passes_all
from index.build_index import build_fp_index, save_index, load_index


BUDGET = 100
SEEDS = [20260707, 20260708, 20260709]
QED_WEIGHT = 2.0


def compute_qed(smiles: str) -> float:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0.0
    return QEDModule.qed(mol)


def make_f2_qed_oracle(
    f2_scores: dict[str, float],
    qed_weight: float = QED_WEIGHT,
) -> callable:
    qed_cache = {}

    def oracle(smiles: str) -> float:
        f2 = f2_scores.get(smiles, math.nan)
        if math.isnan(f2):
            return np.inf
        if smiles not in qed_cache:
            qed_cache[smiles] = compute_qed(smiles)
        qed = qed_cache[smiles]
        return f2 - qed_weight * qed
    return oracle


def run_random_baseline(
    oracle_fn, smiles_list: list[str], budget: int, seeds: list[int],
) -> list[float]:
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


def main():
    tsv_path = "data/dockstring-dataset.tsv"
    index_path = "data/dockstring_fp_index.pkl"
    results_dir = "results/dockstring_sweep/multiobjective_F2_QED"

    print("Loading DOCKSTRING dataset...")
    dataset = load_dockstring_dataset(tsv_path)

    if "F2" not in dataset:
        print("ERROR: F2 target not found in DOCKSTRING dataset")
        print(f"Available targets: {sorted(dataset.keys())}")
        return

    f2_scores = dataset["F2"]
    print(f"  F2: {len(f2_scores)} molecules with scores")

    all_smiles = sorted(f2_scores.keys())
    print(f"  {len(all_smiles)} molecules total")

    if os.path.exists(index_path):
        print(f"Loading FP index from {index_path}...")
        smiles_list, fps = load_index(index_path)
    else:
        print("Building FP index...")
        smiles_list, fps = build_fp_index(all_smiles)
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        save_index(smiles_list, fps, index_path)
        print(f"  Saved to {index_path}")

    oracle_fn = make_f2_qed_oracle(f2_scores, QED_WEIGHT)
    os.makedirs(results_dir, exist_ok=True)

    print(f"\nRunning F2+QED multi-objective (QED weight={QED_WEIGHT})")
    print(f"  Oracle: docking_score(F2) - {QED_WEIGHT} * QED")
    print(f"  Budget={BUDGET}, {len(SEEDS)} seeds\n")

    all_results = []
    for seed in SEEDS:
        for method_name, method_fn in [("spec_e", run_spec_e),
                                       ("spec_e_plus", run_spec_e_plus)]:
            method_fn(BUDGET, seed, oracle_fn, smiles_list, fps, results_dir)
            fname = f"{method_name}_budget{BUDGET}_seed{seed}.json"
            fpath = os.path.join(results_dir, fname)
            with open(fpath) as f:
                summary = json.load(f)["summary"]
            all_results.append({
                "experiment": "F2_QED",
                "method": method_name,
                "seed": seed,
                "qed_weight": QED_WEIGHT,
                **summary,
            })

    random_scores = run_random_baseline(oracle_fn, smiles_list, BUDGET, SEEDS)
    all_results.append({
        "experiment": "F2_QED",
        "method": "random",
        "seed": "all",
        "qed_weight": QED_WEIGHT,
        "top100_mean": float(np.mean(random_scores)) if random_scores else 0.0,
        "top100_std": float(np.std(random_scores)) if random_scores else 0.0,
    })

    out_path = os.path.join(results_dir, "f2_qed_summary.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print("F2 + QED MULTI-OBJECTIVE RESULTS")
    print(f"{'='*60}")
    for method in ["spec_e", "spec_e_plus", "random"]:
        matching = [r for r in all_results if r["method"] == method]
        if not matching:
            continue
        if method == "random":
            r = matching[0]
            print(f"  {method:12s} | combined={r['top100_mean']:.3f} "
                  f"+/- {r.get('top100_std', 0):.3f}")
        else:
            scores = [r["top100_mean"] for r in matching]
            mean = np.mean(scores)
            std = np.std(scores)
            print(f"  {method:12s} | combined={mean:.3f} +/- {std:.3f}")

    print(f"\nAll results saved to {out_path}")


if __name__ == "__main__":
    main()
