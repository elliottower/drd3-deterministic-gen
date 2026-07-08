# Multi-Target Retrieval Baseline Sweep

## Thesis

Fingerprint retrieval baselines expose a phase transition in molecular
generation benchmarks: below a target-dependent oracle budget, library
search outperforms learned generators.

## Targets (9 total)

All from TDC docking oracle, same ZINC 250K library.

| PDB  | Dataverse PDBQT ID | Center                | Box   |
|------|-------------------|-----------------------|-------|
| 3pbl | 5257195           | (9, 22.5, 26)         | 15^3  |
| 1iep | 5137914           | (15.6, 53.4, 15.5)    | 15^3  |
| 2rgp | 5137916           | (16.3, 34.9, 92.0)    | 15^3  |
| 3eml | 5137919           | (-9.1, -7.1, 55.9)    | 15^3  |
| 3ny8 | 5137915           | (2.2, 4.7, 51.4)      | 15^3  |
| 4rlu | 5137918           | (-0.7, 22.8, -31.2)   | 15^3  |
| 4unn | 5137917           | (5.7, 18.2, -7.4)     | 15^3  |
| 5mo4 | 5137920           | (-44.9, 20.5, 8.5)    | 15^3  |
| 7l11 | 5137921           | (-21.8, -4.2, -28.0)  | 15^3  |

## Experiment Matrix

9 targets × 4 budgets = 36 runs.

Budgets: 100, 500, 1000, 5000.
Seeds: 20260707 (pre-registered), 20260708, 20260709 (3 replicates each).

Total: 36 × 3 = 108 runs.

## Compute Estimate

- Per dock: ~8 seconds on Modal (cpu=4)
- Budget 100: ~13 min → budget 5000: ~11 hours
- Total per target: ~13 hours across all 4 budgets
- Total across 9 targets × 3 seeds: ~350 hours of Modal CPU
- Cost estimate: ~$15-25 on Modal (CPU-only, no GPU needed)

## Parallelization

Each (target, budget, seed) triple is independent.
Launch all 108 as separate Modal functions with modal.starmap or similar.
Fingerprint index is shared (build once, cache on Modal volume).
Each target needs its own receptor PDBQT and Vina maps (download in image build).

## What to Measure

Per run:
- Top-100 mean docking score
- Top-10 mean
- Top-1
- Filter gate rejection rate (seeds, neighbors)
- Tanimoto diversity of top-100

Aggregated:
- Mean ± std across 3 seeds per (target, budget)
- Crossover budget: where does Graph-GA / SMILES-LSTM beat retrieval?
- Correlation between library coverage and retrieval performance

## What Makes This a Paper

1. Systematic: 9 targets, not 1
2. The crossover curve: retrieval wins low, loses high — WHERE is the transition?
3. Diagnostic: which targets are "easy" (retrieval-solvable) vs "hard"?
4. Constructive: recommendation for benchmark design (require structural novelty)

## Implementation Plan

1. Generalize VinaOracle to accept any target (center, box_size, receptor_path)
2. Generalize download_data.py to download any receptor by PDB ID
3. Write modal_sweep.py that launches all 108 runs
4. Results aggregate script that builds the comparison table + crossover plot

## Pre-registration

Freeze all parameters BEFORE running any target beyond 3pbl.
New freeze SHA covers: target list, budget/seed matrix, SPEC-E algorithm (unchanged).

## Venue

- Journal of Cheminformatics (first choice — fast review, open access, loves this)
- JCIM (higher impact, slower)
- arXiv note (fastest, no review)
