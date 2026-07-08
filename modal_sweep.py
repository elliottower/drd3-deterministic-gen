"""
Multi-target sweep: SPEC-E and SPEC-E+ across all 9 TDC docking targets.

Budget=100, 3 seeds each, both methods = 9 × 3 × 2 = 54 runs.
All parallelized on Modal.
"""

import modal

app = modal.App("drd3-sweep")

TARGETS = {
    "3pbl": {"dataverse_id": 5257195, "center": [9, 22.5, 26], "size": [15, 15, 15]},
    "1iep": {"dataverse_id": 5137914, "center": [15.614, 53.380, 15.455], "size": [15, 15, 15]},
    "2rgp": {"dataverse_id": 5137916, "center": [16.292, 34.871, 92.035], "size": [15, 15, 15]},
    "3eml": {"dataverse_id": 5137919, "center": [-9.064, -7.145, 55.863], "size": [15, 15, 15]},
    "3ny8": {"dataverse_id": 5137915, "center": [2.249, 4.685, 51.398], "size": [15, 15, 15]},
    "4rlu": {"dataverse_id": 5137918, "center": [-0.736, 22.755, -31.237], "size": [15, 15, 15]},
    "4unn": {"dataverse_id": 5137917, "center": [5.684, 18.192, -7.372], "size": [15, 15, 15]},
    "5mo4": {"dataverse_id": 5137920, "center": [-44.902, 20.490, 8.483], "size": [15, 15, 15]},
    "7l11": {"dataverse_id": 5137921, "center": [-21.815, -4.216, -27.984], "size": [15, 15, 15]},
}

SEEDS = [20260707, 20260708, 20260709]
BUDGET = 100

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl")
    .pip_install(
        "numpy", "pandas", "scipy", "tqdm",
        "rdkit", "vina", "meeko", "gemmi",
        "matplotlib",
    )
    .run_commands("curl -sS -L -o /tmp/zinc250k.csv "
                  "https://raw.githubusercontent.com/aspuru-guzik-group/chemical_vae"
                  "/master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv")
    .add_local_dir(".", remote_path="/workspace")
)

vol = modal.Volume.from_name("drd3-results", create_if_missing=True)


@app.function(
    image=image,
    volumes={"/results": vol},
    timeout=86400,
    cpu=4,
)
def run_single(target: str, method: str, seed: int):
    import sys
    sys.path.insert(0, "/workspace")

    import json
    import os
    import subprocess
    import time

    import pandas as pd

    from index.build_index import build_fp_index, save_index, load_index
    from oracle.vina_oracle import VinaOracle

    info = TARGETS[target]
    print(f"[{time.strftime('%H:%M:%S')}] {method} | target={target} | seed={seed}")

    index_path = "/results/zinc_fp_index.pkl"
    if os.path.exists(index_path):
        zinc_smiles, zinc_fps = load_index(index_path)
    else:
        df = pd.read_csv("/tmp/zinc250k.csv")
        zinc_smiles, zinc_fps = build_fp_index(df["smiles"].tolist())
        save_index(zinc_smiles, zinc_fps, index_path)
        vol.commit()

    receptor_path = f"/tmp/{target}.pdbqt"
    if not os.path.exists(receptor_path):
        url = f"https://dataverse.harvard.edu/api/access/datafile/{info['dataverse_id']}"
        subprocess.run(["curl", "-sS", "-L", "-o", receptor_path, url],
                       check=True, timeout=120)

    oracle = VinaOracle(receptor_path, center=tuple(info["center"]),
                        box_size=tuple(info["size"]))

    results_dir = f"/results/sweep/{target}"

    if method == "spec_e":
        from experiments.spec_e_baseline import run_spec_e
        run_spec_e(BUDGET, seed, oracle, zinc_smiles, zinc_fps, results_dir)
    elif method == "spec_e_plus":
        from experiments.spec_e_plus import run_spec_e_plus
        run_spec_e_plus(BUDGET, seed, oracle, zinc_smiles, zinc_fps, results_dir)

    vol.commit()

    fname = f"{method}_budget{BUDGET}_seed{seed}.json"
    result_path = os.path.join(results_dir, fname)
    with open(result_path) as f:
        summary = json.load(f)["summary"]

    print(f"DONE | {method} | {target} | seed={seed} | "
          f"top100={summary['top100_mean']:.3f}")
    return {"target": target, "method": method, "seed": seed, **summary}


@app.local_entrypoint()
def main():
    import json

    jobs = []
    for target in TARGETS:
        for seed in SEEDS:
            for method in ["spec_e", "spec_e_plus"]:
                jobs.append((target, method, seed))

    print(f"Launching {len(jobs)} runs ({len(TARGETS)} targets × "
          f"{len(SEEDS)} seeds × 2 methods)")

    results = []
    for result in run_single.starmap(jobs):
        results.append(result)
        print(f"  {result['method']:12s} | {result['target']} | "
              f"seed={result['seed']} | top100={result['top100_mean']:.3f}")

    out_path = "results/sweep_summary.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nAll {len(results)} runs complete. Saved to {out_path}")
