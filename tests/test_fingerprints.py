import numpy as np
import pytest

from geometry.fingerprints import (
    morgan_fp,
    morgan_fp_rdkit,
    tanimoto,
    tanimoto_rdkit,
    bulk_tanimoto,
)


class TestMorganFP:
    def test_returns_array(self):
        fp = morgan_fp("c1ccccc1")
        assert fp is not None
        assert fp.shape == (2048,)
        assert fp.dtype == np.float32

    def test_invalid_returns_none(self):
        assert morgan_fp("not_a_molecule") is None

    def test_deterministic(self):
        fp1 = morgan_fp("c1ccccc1")
        fp2 = morgan_fp("c1ccccc1")
        np.testing.assert_array_equal(fp1, fp2)

    def test_different_molecules_differ(self):
        fp1 = morgan_fp("c1ccccc1")
        fp2 = morgan_fp("CCO")
        assert not np.array_equal(fp1, fp2)

    def test_binary_values(self):
        fp = morgan_fp("c1ccccc1")
        assert set(np.unique(fp)).issubset({0.0, 1.0})


class TestTanimoto:
    def test_identical_is_one(self):
        fp = morgan_fp("c1ccccc1")
        assert tanimoto(fp, fp) == pytest.approx(1.0)

    def test_symmetric(self):
        fp1 = morgan_fp("c1ccccc1")
        fp2 = morgan_fp("CCO")
        assert tanimoto(fp1, fp2) == pytest.approx(tanimoto(fp2, fp1))

    def test_range_zero_to_one(self):
        fp1 = morgan_fp("c1ccccc1")
        fp2 = morgan_fp("CCO")
        sim = tanimoto(fp1, fp2)
        assert 0.0 <= sim <= 1.0


class TestTanimotoRDKit:
    def test_matches_numpy(self):
        fp1_np = morgan_fp("c1ccccc1")
        fp2_np = morgan_fp("CCO")
        fp1_rdk = morgan_fp_rdkit("c1ccccc1")
        fp2_rdk = morgan_fp_rdkit("CCO")
        np_sim = tanimoto(fp1_np, fp2_np)
        rdk_sim = tanimoto_rdkit(fp1_rdk, fp2_rdk)
        assert np_sim == pytest.approx(rdk_sim, abs=1e-6)


class TestBulkTanimoto:
    def test_returns_correct_shape(self):
        query = morgan_fp_rdkit("c1ccccc1")
        db = [morgan_fp_rdkit("CCO"), morgan_fp_rdkit("CC(=O)O"), morgan_fp_rdkit("c1ccccc1")]
        sims = bulk_tanimoto(query, db)
        assert sims.shape == (3,)

    def test_self_is_max(self):
        query = morgan_fp_rdkit("c1ccccc1")
        db = [morgan_fp_rdkit("CCO"), morgan_fp_rdkit("CC(=O)O"), morgan_fp_rdkit("c1ccccc1")]
        sims = bulk_tanimoto(query, db)
        assert int(np.argmax(sims)) == 2
        assert sims[2] == pytest.approx(1.0)
