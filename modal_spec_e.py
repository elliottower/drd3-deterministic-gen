"""
Modal wrapper for SPEC-E docking experiment.

Thin wrapper — all logic lives in experiments/spec_e_baseline.py.
"""

import modal

app = modal.App("drd3-spec-e")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl")
    .pip_install(
        "numpy", "pandas", "scipy", "tqdm",
        "rdkit", "vina", "meeko", "gemmi",
        "matplotlib",
    )
    .run_commands("curl -sS -L -o /tmp/3pbl.pdbqt "
                  "https://dataverse.harvard.edu/api/access/datafile/5257195")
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
def run_spec_e(budget: int = 100, seed: int = 20260707):
    import sys
    sys.path.insert(0, "/workspace")

    import json
    import os
    import shutil
    import time

    import numpy as np
    import pandas as pd

    from index.build_index import build_fp_index, save_index, load_index
    from oracle.vina_oracle import VinaOracle
    from experiments.spec_e_baseline import run_spec_e as _run_spec_e

    print(f"[{time.strftime('%H:%M:%S')}] Starting SPEC-E | budget={budget} | seed={seed}")

    receptor_path = "/tmp/3pbl.pdbqt"
    zinc_csv = "/tmp/zinc250k.csv"
    index_path = "/results/zinc_fp_index.pkl"

    if os.path.exists(index_path):
        print("Loading cached fingerprint index from volume...")
        zinc_smiles, zinc_fps = load_index(index_path)
    else:
        print("Building fingerprint index...")
        df = pd.read_csv(zinc_csv)
        smiles_list = df["smiles"].tolist()
        zinc_smiles, zinc_fps = build_fp_index(smiles_list)
        save_index(zinc_smiles, zinc_fps, index_path)
        vol.commit()
        print(f"Index cached ({len(zinc_smiles)} molecules)")

    print("Initializing Vina oracle...")
    oracle = VinaOracle(receptor_path)

    results_dir = f"/results/drd3_{budget}"
    top100 = _run_spec_e(budget, seed, oracle, zinc_smiles, zinc_fps, results_dir)

    vol.commit()

    result_file = os.path.join(results_dir, f"spec_e_budget{budget}_seed{seed}.json")
    with open(result_file) as f:
        summary = json.load(f)["summary"]

    print(f"\n{'='*60}")
    print(f"SPEC-E COMPLETE | budget={budget} | seed={seed}")
    print(f"  top100 mean: {summary['top100_mean']:.3f}")
    print(f"  top10 mean:  {summary['top10_mean']:.3f}")
    print(f"  top1:        {summary['top1']:.3f}")
    print(f"  total docked: {summary['total_docked']}")
    print(f"{'='*60}")

    return summary


@app.local_entrypoint()
def main(budget: int = 100, seed: int = 20260707):
    result = run_spec_e.remote(budget=budget, seed=seed)
    print(f"\nReturned summary: {result}")
