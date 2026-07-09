"""
Compare ExCAPE-DB (DOCKSTRING) vs ZINC 250K (TDC) results on DRD3.

Question: do precomputed scores on one library give the same qualitative
signal as live docking on a different library? If DRD3 is "library-solvable"
on both, solvability classification is library-independent.
"""

import json
import math
import os
import sys

sys.path.insert(0, ".")


def load_dockstring_drd3_results():
    results = {"spec_e": [], "spec_e_plus": []}
    base = "results/dockstring_sweep/DRD3"
    for seed in [20260707, 20260708, 20260709]:
        for method in ["spec_e", "spec_e_plus"]:
            path = os.path.join(base, f"{method}_budget100_seed{seed}.json")
            if os.path.exists(path):
                with open(path) as f:
                    data = json.load(f)
                results[method].append(data["summary"])
    return results


def load_tdc_drd3_results():
    results = {"spec_e": []}
    real_path = "results/drd3_100/spec_e_budget100_seed20260707_REAL.json"
    if os.path.exists(real_path):
        with open(real_path) as f:
            data = json.load(f)
        results["spec_e"].append(data["summary"])
    synth_path = "results/drd3_100/spec_e_budget100_seed20260707.json"
    if os.path.exists(synth_path):
        with open(synth_path) as f:
            data = json.load(f)
        results["spec_e_synth"] = [data["summary"]]
    return results


def check_smiles_overlap():
    print("Checking SMILES overlap between ExCAPE-DB and ZINC 250K...")

    # Load DOCKSTRING SMILES from TSV header
    ds_smiles = set()
    with open("data/dockstring-dataset.tsv") as f:
        header = f.readline().strip().split("\t")
        smiles_col = header.index("smiles")
        for line in f:
            tokens = line.strip("\n").split("\t")
            ds_smiles.add(tokens[smiles_col])

    # Load ZINC SMILES from result files (top100 molecules)
    zinc_smiles_from_results = set()
    synth_path = "results/drd3_100/spec_e_budget100_seed20260707.json"
    if os.path.exists(synth_path):
        with open(synth_path) as f:
            data = json.load(f)
        if "top100" in data:
            zinc_smiles_from_results = set(data["top100"].keys())

    # Load DOCKSTRING top100 SMILES from results
    ds_top100_smiles = set()
    for seed in [20260707, 20260708, 20260709]:
        path = f"results/dockstring_sweep/DRD3/spec_e_budget100_seed{seed}.json"
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            if "top100" in data:
                ds_top100_smiles.update(data["top100"].keys())

    return {
        "excape_db_total": len(ds_smiles),
        "zinc_top100_count": len(zinc_smiles_from_results),
        "dockstring_top100_count": len(ds_top100_smiles),
        "top100_overlap": len(zinc_smiles_from_results & ds_top100_smiles),
        "zinc_in_excape": len(zinc_smiles_from_results & ds_smiles),
        "ds_top100_in_zinc_results": len(ds_top100_smiles & zinc_smiles_from_results),
    }


def mean(lst):
    return sum(lst) / len(lst) if lst else 0.0


def main():
    ds_results = load_dockstring_drd3_results()
    tdc_results = load_tdc_drd3_results()

    print("=" * 70)
    print("DRD3 LIBRARY COMPARISON: ExCAPE-DB vs ZINC 250K")
    print("=" * 70)

    # Summary table
    print(f"\n{'':30s} | {'top100':>8s} | {'top10':>8s} | {'top1':>8s}")
    print("-" * 65)

    # DOCKSTRING SPEC-E (3 seeds)
    ds_e = ds_results["spec_e"]
    ds_e_t100 = mean([r["top100_mean"] for r in ds_e])
    ds_e_t10 = mean([r["top10_mean"] for r in ds_e])
    ds_e_t1 = mean([r["top1"] for r in ds_e])
    print(f"{'ExCAPE-DB SPEC-E (3 seeds)':30s} | {ds_e_t100:8.3f} | {ds_e_t10:8.3f} | {ds_e_t1:8.3f}")

    # DOCKSTRING SPEC-E+ (3 seeds)
    ds_ep = ds_results["spec_e_plus"]
    ds_ep_t100 = mean([r["top100_mean"] for r in ds_ep])
    ds_ep_t10 = mean([r["top10_mean"] for r in ds_ep])
    ds_ep_t1 = mean([r["top1"] for r in ds_ep])
    print(f"{'ExCAPE-DB SPEC-E+ (3 seeds)':30s} | {ds_ep_t100:8.3f} | {ds_ep_t10:8.3f} | {ds_ep_t1:8.3f}")

    # TDC SPEC-E (real Vina)
    if tdc_results["spec_e"]:
        tdc_e = tdc_results["spec_e"][0]
        print(f"{'ZINC-250K SPEC-E (real Vina)':30s} | {tdc_e['top100_mean']:8.3f} | {tdc_e['top10_mean']:8.3f} | {tdc_e['top1']:8.3f}")

    # TDC SPEC-E synthetic (for comparison)
    if "spec_e_synth" in tdc_results:
        tdc_s = tdc_results["spec_e_synth"][0]
        print(f"{'ZINC-250K SPEC-E (synth pre)':30s} | {tdc_s['top100_mean']:8.3f} | {tdc_s['top10_mean']:8.3f} | {tdc_s['top1']:8.3f}")

    # Deltas
    print("\n--- Deltas ---")
    if tdc_results["spec_e"]:
        tdc_e = tdc_results["spec_e"][0]
        delta_t100 = ds_e_t100 - tdc_e["top100_mean"]
        delta_t10 = ds_e_t10 - tdc_e["top10_mean"]
        delta_t1 = ds_e_t1 - tdc_e["top1"]
        print(f"ExCAPE-DB vs ZINC (SPEC-E):    top100 delta={delta_t100:+.3f}, top10 delta={delta_t10:+.3f}, top1 delta={delta_t1:+.3f}")
        print(f"  => ExCAPE-DB is {'stronger' if delta_t100 < 0 else 'weaker'} by {abs(delta_t100):.3f} kcal/mol (top100)")

    # Overlap analysis
    print("\n--- Library Overlap ---")
    overlap = check_smiles_overlap()
    print(f"  ExCAPE-DB total molecules: {overlap['excape_db_total']:,}")
    print(f"  ZINC top-100 molecules:    {overlap['zinc_top100_count']}")
    print(f"  DS top-100 molecules:      {overlap['dockstring_top100_count']}")
    print(f"  Top-100 SMILES overlap:    {overlap['top100_overlap']}")
    print(f"  ZINC top-100 in ExCAPE-DB: {overlap['zinc_in_excape']}")

    # Qualitative assessment
    print("\n--- Qualitative Assessment ---")
    if tdc_results["spec_e"]:
        tdc_e = tdc_results["spec_e"][0]
        if abs(ds_e_t100 - tdc_e["top100_mean"]) < 1.0:
            print("  CONSISTENT: Both libraries show DRD3 is library-solvable at budget=100")
            print(f"  Score gap ({abs(ds_e_t100 - tdc_e['top100_mean']):.3f} kcal/mol) is within library-difference noise")
        else:
            print("  DIVERGENT: Libraries give qualitatively different results")
            print(f"  Score gap ({abs(ds_e_t100 - tdc_e['top100_mean']):.3f} kcal/mol) exceeds noise threshold")

    # Save
    output = {
        "excape_db": {
            "spec_e": {"top100": ds_e_t100, "top10": ds_e_t10, "top1": ds_e_t1, "n_seeds": len(ds_e)},
            "spec_e_plus": {"top100": ds_ep_t100, "top10": ds_ep_t10, "top1": ds_ep_t1, "n_seeds": len(ds_ep)},
        },
        "zinc_250k": {},
        "overlap": overlap,
    }
    if tdc_results["spec_e"]:
        tdc_e = tdc_results["spec_e"][0]
        output["zinc_250k"]["spec_e_real"] = {
            "top100": tdc_e["top100_mean"], "top10": tdc_e["top10_mean"], "top1": tdc_e["top1"]
        }
    if "spec_e_synth" in tdc_results:
        tdc_s = tdc_results["spec_e_synth"][0]
        output["zinc_250k"]["spec_e_synth"] = {
            "top100": tdc_s["top100_mean"], "top10": tdc_s["top10_mean"], "top1": tdc_s["top1"]
        }

    os.makedirs("results", exist_ok=True)
    with open("results/library_comparison.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to results/library_comparison.json")


if __name__ == "__main__":
    main()
