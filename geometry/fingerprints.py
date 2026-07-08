"""
Deterministic molecular fingerprinting: Morgan (ECFP4), 2048 bits.
All operations are fixed-hash, no learned parameters.
"""

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs


def morgan_fp(smiles: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros(n_bits, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def morgan_fp_rdkit(smiles: str, radius: int = 2, n_bits: int = 2048) -> DataStructs.ExplicitBitVect | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)


def tanimoto(fp1: np.ndarray, fp2: np.ndarray) -> float:
    """Tanimoto on binary bit vectors only. Raises on non-binary input."""
    assert set(np.unique(fp1)).issubset({0.0, 1.0}), "fp1 must be binary"
    assert set(np.unique(fp2)).issubset({0.0, 1.0}), "fp2 must be binary"
    intersection = np.sum(np.minimum(fp1, fp2))
    union = np.sum(np.maximum(fp1, fp2))
    if union == 0:
        return 0.0
    return float(intersection / union)


def tanimoto_rdkit(fp1: DataStructs.ExplicitBitVect, fp2: DataStructs.ExplicitBitVect) -> float:
    return DataStructs.TanimotoSimilarity(fp1, fp2)


def bulk_tanimoto(query_fp: DataStructs.ExplicitBitVect,
                  db_fps: list[DataStructs.ExplicitBitVect]) -> np.ndarray:
    return np.array(DataStructs.BulkTanimotoSimilarity(query_fp, db_fps), dtype=np.float32)
