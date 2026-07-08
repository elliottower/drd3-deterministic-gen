import os
import pytest

from index.build_index import build_fp_index, save_index, load_index, query_nearest


SAMPLE_SMILES = [
    "c1ccccc1",
    "CCO",
    "CC(=O)O",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "c1ccc2ccccc2c1",
    "C1CCCCC1",
    "CC(=O)Nc1ccc(O)cc1",
]


class TestBuildIndex:
    def test_builds_from_smiles(self):
        smiles, fps = build_fp_index(SAMPLE_SMILES)
        assert len(smiles) == len(SAMPLE_SMILES)
        assert len(fps) == len(SAMPLE_SMILES)

    def test_skips_invalid(self):
        smiles_with_invalid = SAMPLE_SMILES + ["not_valid", "xxx"]
        smiles, fps = build_fp_index(smiles_with_invalid)
        assert len(smiles) == len(SAMPLE_SMILES)

    def test_deterministic(self):
        s1, f1 = build_fp_index(SAMPLE_SMILES)
        s2, f2 = build_fp_index(SAMPLE_SMILES)
        assert s1 == s2


class TestSaveLoad:
    def test_roundtrip(self, tmp_path):
        path = str(tmp_path / "test_index.pkl")
        smiles, fps = build_fp_index(SAMPLE_SMILES)
        save_index(smiles, fps, path)
        loaded_smiles, loaded_fps = load_index(path)
        assert loaded_smiles == smiles
        assert len(loaded_fps) == len(fps)


class TestQueryNearest:
    def test_self_is_top(self):
        smiles, fps = build_fp_index(SAMPLE_SMILES)
        results = query_nearest("c1ccccc1", smiles, fps, k=3)
        assert len(results) == 3
        assert results[0][0] == "c1ccccc1"
        assert results[0][1] == pytest.approx(1.0)

    def test_k_respected(self):
        smiles, fps = build_fp_index(SAMPLE_SMILES)
        results = query_nearest("CCO", smiles, fps, k=2)
        assert len(results) == 2

    def test_invalid_query_returns_empty(self):
        smiles, fps = build_fp_index(SAMPLE_SMILES)
        results = query_nearest("not_valid", smiles, fps, k=3)
        assert results == []
