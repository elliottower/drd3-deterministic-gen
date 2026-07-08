"""
Build a brute-force Tanimoto nearest-neighbor index over ZINC 250K.

Stores precomputed Morgan fingerprints (RDKit ExplicitBitVect) for fast
bulk Tanimoto queries. No FAISS/Vespa needed at 250K scale.
"""

import pickle
import sys
import time

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
from tqdm import tqdm


def build_fp_index(smiles_list: list[str], radius: int = 2, n_bits: int = 2048):
    fps = []
    valid_smiles = []
    for s in tqdm(smiles_list, desc="Fingerprinting ZINC"):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        fps.append(fp)
        valid_smiles.append(s)
    return valid_smiles, fps


def save_index(smiles: list[str], fps: list, path: str):
    with open(path, "wb") as f:
        pickle.dump({"smiles": smiles, "fps": fps}, f)
    print(f"Saved index with {len(smiles)} molecules to {path}")


def load_index(path: str):
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["smiles"], data["fps"]


def query_nearest(query_smiles: str, db_smiles: list[str],
                  db_fps: list[DataStructs.ExplicitBitVect],
                  k: int = 100, radius: int = 2, n_bits: int = 2048) -> list[tuple[str, float]]:
    mol = Chem.MolFromSmiles(query_smiles)
    if mol is None:
        return []
    query_fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    sims = np.array(DataStructs.BulkTanimotoSimilarity(query_fp, db_fps),
                     dtype=np.float64)
    top_idx = np.argsort(-sims, kind="stable")[:k]
    return [(db_smiles[i], float(sims[i])) for i in top_idx]


if __name__ == "__main__":
    from tdc.benchmark_group import docking_group

    out_path = sys.argv[1] if len(sys.argv) > 1 else "data/zinc_fp_index.pkl"

    print("Loading ZINC 250K via TDC...")
    t0 = time.time()
    group = docking_group(path="data/")
    benchmark = group.get("DRD3", num_max_call=100)
    data = benchmark["data"]
    smiles_list = data["smiles"].tolist()
    print(f"  {len(smiles_list)} molecules loaded in {time.time() - t0:.1f}s")

    smiles, fps = build_fp_index(smiles_list)
    save_index(smiles, fps, out_path)
