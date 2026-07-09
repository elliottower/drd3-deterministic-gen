"""
Preflight checks: verify that the results directory structure matches
what analysis scripts expect before any analysis runs.
"""
import json
import os

import pytest


RESULTS_DIR = "results/dockstring_sweep"
EXCLUDE = {"multiobjective_F2_QED", "selectivity", "PPARD"}
ALL_SEEDS = [
    20260701, 20260702, 20260703, 20260704, 20260705,
    20260706, 20260707, 20260708, 20260709, 20260710,
]
BUDGETS = [100, 200, 300, 500, 1000, 5000]
METHODS = ["retrieval_only", "spec_e", "spec_e_plus"]


def get_standard_targets():
    dirs = [
        d for d in os.listdir(RESULTS_DIR)
        if os.path.isdir(os.path.join(RESULTS_DIR, d)) and d not in EXCLUDE
    ]
    return sorted(dirs)


@pytest.fixture(scope="module")
def standard_targets():
    return get_standard_targets()


@pytest.mark.skipif(
    not os.path.isdir(RESULTS_DIR),
    reason="results directory not present",
)
class TestResultsIntegrity:

    def test_57_standard_target_dirs(self, standard_targets):
        assert len(standard_targets) == 57

    def test_method_files_exist_at_all_budgets(self, standard_targets):
        missing = []
        for target in standard_targets:
            for method in METHODS:
                for budget in BUDGETS:
                    for seed in ALL_SEEDS:
                        fname = f"{method}_budget{budget}_seed{seed}.json"
                        fpath = os.path.join(RESULTS_DIR, target, fname)
                        if not os.path.exists(fpath):
                            missing.append(fpath)
        assert not missing, f"{len(missing)} method result files missing, first 5: {missing[:5]}"

    def test_random_files_exist(self, standard_targets):
        missing = []
        for target in standard_targets:
            for seed in ALL_SEEDS:
                for budget in BUDGETS:
                    fname = f"random_budget{budget}_seed{seed}.json"
                    fpath = os.path.join(RESULTS_DIR, target, fname)
                    if not os.path.exists(fpath):
                        missing.append(fpath)
        assert not missing, f"{len(missing)} random result files missing, first 5: {missing[:5]}"

    def test_result_json_has_summary_top1(self, standard_targets):
        target = standard_targets[0]
        for method in METHODS + ["random"]:
            fname = f"{method}_budget100_seed{ALL_SEEDS[0]}.json"
            fpath = os.path.join(RESULTS_DIR, target, fname)
            with open(fpath) as f:
                data = json.load(f)
            assert "summary" in data, f"{fpath} missing 'summary' key"
            assert "top1" in data["summary"], f"{fpath} missing 'summary.top1'"
            assert isinstance(data["summary"]["top1"], (int, float))

    def test_seeds_are_dates_not_integers(self, standard_targets):
        target = standard_targets[0]
        files = os.listdir(os.path.join(RESULTS_DIR, target))
        seed_strs = set()
        for f in files:
            if "seed" in f:
                seed_str = f.split("seed")[1].replace(".json", "")
                seed_strs.add(seed_str)
        for s in seed_strs:
            assert int(s) > 20000000, f"Seed {s} looks like a small integer, expected date-based"

    def test_no_flat_results_in_root(self):
        root_jsons = [
            f for f in os.listdir(RESULTS_DIR)
            if f.endswith(".json") and "budget" in f and "seed" in f
        ]
        assert not root_jsons, (
            f"Found {len(root_jsons)} result files in root dir "
            f"(should be in target subdirs): {root_jsons[:3]}"
        )
