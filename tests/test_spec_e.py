import numpy as np
import pytest

from experiments.spec_e_baseline import maxmin_diverse_pick, run_spec_e
from index.build_index import build_fp_index


SAMPLE_SMILES = [
    "c1ccccc1",
    "CCO",
    "CC(=O)O",
    "CC(=O)Oc1ccc(O)cc1C(=O)O",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "c1ccc2ccccc2c1",
    "C1CCCCC1",
    "CC(=O)Nc1ccc(O)cc1",
    "c1ccncc1",
    "CC(=O)OC1=CC=CC=C1C(O)=O",
]


class TestMaxMinDiversePick:
    def test_picks_correct_count(self):
        _, fps = build_fp_index(SAMPLE_SMILES)
        picked = maxmin_diverse_pick(fps, k=5, seed=42)
        assert len(picked) == 5
        assert len(set(picked)) == 5

    def test_deterministic(self):
        _, fps = build_fp_index(SAMPLE_SMILES)
        p1 = maxmin_diverse_pick(fps, k=5, seed=42)
        p2 = maxmin_diverse_pick(fps, k=5, seed=42)
        assert p1 == p2

    def test_different_seeds_differ(self):
        _, fps = build_fp_index(SAMPLE_SMILES)
        p1 = maxmin_diverse_pick(fps, k=5, seed=1)
        p2 = maxmin_diverse_pick(fps, k=5, seed=2)
        assert p1 != p2

    def test_k_geq_n_returns_all(self):
        _, fps = build_fp_index(SAMPLE_SMILES)
        picked = maxmin_diverse_pick(fps, k=100, seed=42)
        assert len(picked) == len(fps)


class TestRunSpecE:
    def test_synthetic_run(self, tmp_path):
        zinc_smiles, zinc_fps = build_fp_index(SAMPLE_SMILES)
        rng = np.random.default_rng(42)
        scores = {}

        def fake_oracle(smiles: str) -> float:
            if smiles not in scores:
                scores[smiles] = float(rng.normal(-8.0, 2.0))
            return scores[smiles]

        result = run_spec_e(
            budget=10,
            seed=42,
            oracle_fn=fake_oracle,
            zinc_smiles=zinc_smiles,
            zinc_fps=zinc_fps,
            results_dir=str(tmp_path),
        )
        assert isinstance(result, dict)
        assert len(result) <= 100
        assert all(isinstance(v, float) for v in result.values())

    def test_results_file_written(self, tmp_path):
        zinc_smiles, zinc_fps = build_fp_index(SAMPLE_SMILES)
        rng = np.random.default_rng(99)
        scores = {}

        def fake_oracle(smiles: str) -> float:
            if smiles not in scores:
                scores[smiles] = float(rng.normal(-8.0, 2.0))
            return scores[smiles]

        run_spec_e(
            budget=10,
            seed=99,
            oracle_fn=fake_oracle,
            zinc_smiles=zinc_smiles,
            zinc_fps=zinc_fps,
            results_dir=str(tmp_path),
        )
        import json
        result_file = tmp_path / "spec_e_budget10_seed99.json"
        assert result_file.exists()
        data = json.loads(result_file.read_text())
        assert "summary" in data
        assert "top100" in data
        assert data["summary"]["spec"] == "E"
        assert data["summary"]["budget"] == 10
