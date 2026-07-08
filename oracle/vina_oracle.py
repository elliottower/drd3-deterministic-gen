"""
Standalone Vina docking oracle for DRD3 (3PBL receptor).

Replicates TDC's Vina_smiles oracle exactly:
  SMILES -> RDKit 3D conformer -> meeko PDBQT -> Vina dock -> energy score

No PyTDC dependency needed.
"""

import os
import subprocess
import tempfile

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem


DRD3_CENTER = (9, 22.5, 26)
DRD3_BOX_SIZE = (15, 15, 15)


class VinaOracle:

    def __init__(self, receptor_pdbqt: str,
                 center: tuple[float, ...] = DRD3_CENTER,
                 box_size: tuple[float, ...] = DRD3_BOX_SIZE):
        from vina import Vina
        self.v = Vina(sf_name="vina")
        self.v.set_receptor(rigid_pdbqt_filename=receptor_pdbqt)
        self.v.compute_vina_maps(center=list(center), box_size=list(box_size))

    def __call__(self, smiles: str, exhaustiveness: int = 8,
                 n_poses: int = 10) -> float:
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return np.inf
            mol = Chem.AddHs(mol)
            status = AllChem.EmbedMolecule(mol)
            if status == -1:
                return np.inf
            AllChem.MMFFOptimizeMolecule(mol)

            with tempfile.TemporaryDirectory() as td:
                mol_path = os.path.join(td, "lig.mol")
                pdbqt_path = os.path.join(td, "lig.pdbqt")

                with open(mol_path, "w") as f:
                    f.write(Chem.MolToMolBlock(mol))

                result = subprocess.run(
                    ["mk_prepare_ligand.py", "-i", mol_path, "-o", pdbqt_path],
                    capture_output=True, timeout=60,
                )
                if result.returncode != 0 or not os.path.exists(pdbqt_path):
                    return np.inf

                self.v.set_ligand_from_file(pdbqt_path)
                self.v.dock(exhaustiveness=exhaustiveness, n_poses=n_poses)
                energy = self.v.score()[0]

            return float(energy)
        except Exception:
            return np.inf
