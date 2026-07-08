"""
Download ZINC250K SMILES and 3PBL receptor PDBQT.

Data sources:
  ZINC250K: aspuru-guzik-group/chemical_vae (GitHub)
  3PBL receptor: Harvard Dataverse (TDC's receptor files)
"""

import os
import urllib.request

ZINC250K_URL = (
    "https://raw.githubusercontent.com/aspuru-guzik-group/chemical_vae"
    "/master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv"
)
RECEPTOR_PDBQT_URL = "https://dataverse.harvard.edu/api/access/datafile/5617666"


def download_zinc250k(dest_dir: str = "data") -> str:
    os.makedirs(dest_dir, exist_ok=True)
    path = os.path.join(dest_dir, "zinc250k.csv")
    if os.path.exists(path):
        print(f"  ZINC250K already at {path}")
        return path
    print(f"  Downloading ZINC250K to {path}...")
    urllib.request.urlretrieve(ZINC250K_URL, path)
    print(f"  Done ({os.path.getsize(path) / 1e6:.1f} MB)")
    return path


def download_receptor(dest_dir: str = "data") -> str:
    os.makedirs(dest_dir, exist_ok=True)
    path = os.path.join(dest_dir, "3pbl.pdbqt")
    if os.path.exists(path):
        print(f"  3PBL receptor already at {path}")
        return path
    print(f"  Downloading 3PBL receptor PDBQT to {path}...")
    import subprocess
    result = subprocess.run(
        ["curl", "-sS", "-L", "-o", path, RECEPTOR_PDBQT_URL],
        capture_output=True, timeout=120,
    )
    if result.returncode != 0 or not os.path.exists(path):
        raise RuntimeError(f"Failed to download receptor: {result.stderr.decode()}")
    print(f"  Done ({os.path.getsize(path)} bytes)")
    return path


def load_zinc_smiles(csv_path: str) -> list[str]:
    import pandas as pd
    df = pd.read_csv(csv_path)
    col = "smiles" if "smiles" in df.columns else df.columns[0]
    return df[col].tolist()


if __name__ == "__main__":
    csv_path = download_zinc250k()
    receptor_path = download_receptor()
    smiles = load_zinc_smiles(csv_path)
    print(f"  Loaded {len(smiles)} SMILES from ZINC250K")
    print(f"  Receptor: {receptor_path}")
