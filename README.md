# generation-vs-retrieval-docking

Zero-parameter fingerprint retrieval baselines that match or beat learned molecular generators at low oracle budgets on docking benchmarks.

## What this does

Molecular optimization benchmarks measure how many oracle calls (docking simulations) a method needs to find high-affinity ligands. Leaderboard entries use reinforcement learning, genetic algorithms, diffusion models, or LLM agents. Each introduces learned parameters whose cost must be justified against simpler alternatives.

This repo constructs the **nonparametric floor**: the best docking performance achievable with zero learned parameters, using only Morgan fingerprints and Tanimoto similarity. Three methods instantiate successive steps of the case-based reasoning (CBR) cycle:

- **Retrieval** — MaxMin diverse seed selection from the library
- **Expansion** — Retrieve neighbors of top-scoring seeds (Retrieve + Reuse)
- **Iterative** — Multi-round expansion with score carry-over (Retrieve + Reuse + Retain)

The result is a **budget-crossover atlas** across 67 docking targets (58 DOCKSTRING + 9 TDC) mapping where retrieval stops winning and generation begins to earn its cost.

## Results

| Finding | Detail |
|---|---|
| DRD3 at 100 calls | Expansion places first ($-8.00$ kcal/mol vs SMILES-LSTM $-7.59$) |
| Crossover pattern | Iterative wins 79% of targets at B=100, expansion at B=500, iterative regains at B=5000 |
| Random baseline | Uniform random sampling nearly matches targeted retrieval (AUC $-11.66$ vs $-11.85$) |
| Gap decomposition | 52% of the oracle-ranker gap is budget exhaustion (retrieval finds good molecules but can't evaluate them all) |

## Usage

```bash
# Setup
uv sync

# Run the full DOCKSTRING sweep (58 targets, 10 seeds, 4 budgets)
uv run python experiments/dockstring_sweep.py --all-targets

# Run DRD3 only
uv run python experiments/dockstring_sweep.py --targets DRD3

# Gap decomposition across 57 targets
uv run python experiments/gap_decomposition_57.py

# Generate crossover atlas figure
uv run python experiments/plot_crossover_atlas.py

# Run preflight integrity tests
uv run python -m pytest tests/test_results_integrity.py -v
```

## Pre-registration

All parameters (fingerprint type, seed allocations, filter thresholds, RNG seeds) were committed under SHA `94989e0` (expansion) and `bacc0ff` (iterative) before any real docking calls. The pre-registration documents, deviation log, and frozen code are in the repository.

Two pre-registered predictions were falsified and reported honestly in the paper:
1. Library ceiling vs retrieval gap correlation is positive, not negative (Spearman r=+0.50)
2. Crossover regression OLS R²=0.006 (predicted >0.3)

## Repository structure

```
experiments/          # All experiment scripts
  dockstring_sweep.py       # Main sweep across targets
  gap_decomposition_57.py   # Oracle-ranker gap analysis
  plot_crossover_atlas.py   # Figure generation
  spec_e_baseline.py        # Core retrieval methods
results/              # Pre-computed results (JSON per target/method/budget/seed)
figures/              # Generated figures (PDF + PNG)
docs/                 # Paper drafts (writeup_v1-v10.tex)
tests/                # Preflight integrity checks
filters/              # Med-chem gate (PAINS + Lipinski + SA)
geometry/             # Fingerprint utilities
index/                # FP index builder
```

## Data

DOCKSTRING scores are from [Garcia-Ortegon et al. (2022)](https://github.com/dockstring/dockstring). TDC data are from [Huang et al. (2021)](https://tdcommons.ai/). Download the DOCKSTRING dataset TSV to `data/dockstring-dataset.tsv` before running experiments.

## Citation

If you use this work, please cite:

```bibtex
@article{tower2026generation,
  title={Generation vs. Retrieval in Molecular Docking: Zero-Parameter Baselines Match Learned Generators Across 67 Targets},
  author={Tower, Elliot},
  year={2026}
}
```

## License

MIT
