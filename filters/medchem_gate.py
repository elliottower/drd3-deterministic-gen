"""
Med-chem filter gate: PAINS, Lipinski, SA score, RDKit sanitization.

Every molecule must pass this gate before consuming an oracle call.
Deterministic, no learned parameters.
"""

import os
import sys

from rdkit import Chem
from rdkit.Chem import Descriptors, FilterCatalog, RDConfig, rdMolDescriptors
from rdkit.Chem.FilterCatalog import FilterCatalogParams

_SA_MODULE_PATH = os.path.join(RDConfig.RDContribDir, "SA_Score")
if _SA_MODULE_PATH not in sys.path:
    sys.path.insert(0, _SA_MODULE_PATH)
import sascorer  # noqa: E402

_PAINS_CATALOG = None


def _get_pains_catalog() -> FilterCatalog.FilterCatalog:
    global _PAINS_CATALOG
    if _PAINS_CATALOG is None:
        params = FilterCatalogParams()
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
        _PAINS_CATALOG = FilterCatalog.FilterCatalog(params)
    return _PAINS_CATALOG


def passes_pains(mol: Chem.Mol) -> bool:
    return not _get_pains_catalog().HasMatch(mol)


def passes_lipinski(mol: Chem.Mol) -> bool:
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = rdMolDescriptors.CalcNumHBD(mol)
    hba = rdMolDescriptors.CalcNumHBA(mol)
    violations = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
    return violations <= 1


def passes_ghose(mol: Chem.Mol) -> bool:
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    mr = Descriptors.MolMR(mol)
    n_atoms = mol.GetNumHeavyAtoms()
    return (160 <= mw <= 480
            and -0.4 <= logp <= 5.6
            and 40 <= mr <= 130
            and 20 <= n_atoms <= 70)


def sa_score(mol: Chem.Mol) -> float:
    return sascorer.calculateScore(mol)


def passes_sa(mol: Chem.Mol, threshold: float = 6.0) -> bool:
    return sa_score(mol) <= threshold


def passes_all(smiles: str) -> bool:
    if not smiles:
        return False
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return False
    if mol.GetNumHeavyAtoms() < 2:
        return False
    return (passes_pains(mol)
            and passes_lipinski(mol)
            and passes_sa(mol))


def filter_batch(smiles_list: list[str]) -> list[str]:
    return [s for s in smiles_list if passes_all(s)]


def filter_stats(smiles_list: list[str]) -> dict:
    stats = {"total": len(smiles_list), "sanitize_fail": 0,
             "pains_fail": 0, "lipinski_fail": 0,
             "sa_fail": 0, "pass": 0}
    for s in smiles_list:
        if not s:
            stats["sanitize_fail"] += 1
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            stats["sanitize_fail"] += 1
            continue
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            stats["sanitize_fail"] += 1
            continue
        if mol.GetNumHeavyAtoms() < 2:
            stats["sanitize_fail"] += 1
            continue
        if not passes_pains(mol):
            stats["pains_fail"] += 1
            continue
        if not passes_lipinski(mol):
            stats["lipinski_fail"] += 1
            continue
        if not passes_sa(mol):
            stats["sa_fail"] += 1
            continue
        stats["pass"] += 1
    return stats
