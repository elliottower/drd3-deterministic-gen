import os

import pytest

from oracle.download_data import load_zinc_smiles


class TestLoadZincSmiles:
    def test_loads_from_csv(self, tmp_path):
        csv = tmp_path / "zinc.csv"
        csv.write_text("smiles,logP,qed,SAS\nCCO,0.5,0.3,1.2\nc1ccccc1,1.6,0.4,1.0\n")
        smiles = load_zinc_smiles(str(csv))
        assert smiles == ["CCO", "c1ccccc1"]

    def test_fallback_to_first_column(self, tmp_path):
        csv = tmp_path / "data.csv"
        csv.write_text("SMILES,prop\nCC,1.0\nCCC,2.0\n")
        smiles = load_zinc_smiles(str(csv))
        assert smiles == ["CC", "CCC"]


class TestVinaOracleImport:
    def test_importable(self):
        from oracle.vina_oracle import DRD3_CENTER, DRD3_BOX_SIZE
        assert DRD3_CENTER == (9, 22.5, 26)
        assert DRD3_BOX_SIZE == (15, 15, 15)
