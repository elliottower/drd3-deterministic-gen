# Pre-Registration: DRD3 Deterministic Molecule Generation

**Author:** Elliot Tower
**Date:** 2026-07-07
**Target:** TDC Docking Molecule Generation Benchmark, DRD3
**Freeze SHA:** `94989e0` — scorer, filters, SPEC-E baseline, and all tests frozen before any real docking

## Frozen Parameters

### SPEC-E Baseline (fingerprint retrieval)

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Fingerprint | Morgan radius=2, 2048 bits | Standard ECFP4 |
| Diversity pick | MaxMin on Tanimoto distance | Deterministic given seed |
| Seed allocation | Per budget table below | Balance exploration/exploitation |
| Neighbor retrieval | k=100 per seed, top-5 seeds | Sufficient coverage |
| Filter gate | PAINS + Lipinski + SA score <= 6.0 | Standard med-chem filters |

### Oracle Budget Allocation (all specs)

| Budget | Seeds docked | Search iters | Cands/iter docked | Reserve |
|--------|-------------|-------------|-------------------|---------|
| 100    | 15          | 3           | 20                | remainder |
| 500    | 40          | 6           | 60                | remainder |
| 1000   | 60          | 8           | 100               | remainder |
| 5000   | 150         | 15          | 300               | remainder |

### RNG Seeds for 3 Required Runs

| Run | Seed |
|-----|------|
| 1   | 20260707 |
| 2   | 20260708 |
| 3   | 20260709 |

### Filter Gate Thresholds

| Filter | Threshold | Source |
|--------|-----------|--------|
| PAINS | RDKit FilterCatalog PAINS set | Standard |
| Lipinski | MW<=500, LogP<=5, HBD<=5, HBA<=10, <=1 violation | Lipinski 1997 |
| SA score | <= 6.0 | Ertl & Schuffenhauer 2009 |
| RDKit sanitize | Must pass | Basic validity |

### Rules

1. Never dock a molecule that fails the filter gate.
2. Never dock a molecule whose surrogate rank is below the batch cutoff (when surrogate available).
3. All results saved as JSON with full metric dict.
4. 3 independent runs per budget, differing only by declared seed.
5. Deviations recorded in DEVIATION_LOG.md with rationale.

## Success Criteria

### Primary (what counts as "winning")

- **%pass**: > 0.78 (best-in-data reference) at all budgets
- **top1_%pass**: competitive with best-in-data at 100-call budget
- **top100**: within 2.0 of Graph-GA at 100-call budget

### Secondary

- **diversity**: > 0.5 (meaningful structural variety)
- **novelty**: > 0.3 (some molecules not in ZINC)

### Honest Nulls We Will Report

- If deterministic search adds nothing over retrieval alone (SPEC-E vs SPEC-A gap < 0.5 in top100)
- If surrogate adds nothing over random acquisition (SPEC-D vs random control gap < 0.5 in top100)
- If %pass drops below best-in-data despite the filter gate
