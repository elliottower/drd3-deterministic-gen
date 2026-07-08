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

---

## SPEC-E+ (Multi-Round Retrieval) — Added 2026-07-08

**Method selection:** Variant C (multi-round) selected from 4 candidates
(A: current, B: fewer seeds, C: multi-round, D: weighted allocation)
on structured synthetic oracle. No real docking scores used during
selection. See `results/method_comparison.json` for synthetic results.

**Synthetic oracle results (budget=100, 5 trials):**

| Variant | Top-100 mean | Top-10 mean | Top-1 |
|---------|-------------|------------|-------|
| A (current: 15 seeds) | -4.90 ± 0.09 | -5.66 | -6.16 |
| B (fewer: 8 seeds) | -4.95 ± 0.10 | -5.65 | -5.88 |
| **C (multi-round: 3×)** | **-5.21 ± 0.26** | **-6.54** | **-8.24** |
| D (weighted alloc) | -4.66 ± 0.09 | -5.49 | -5.97 |

### SPEC-E+ Frozen Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Seed count | 10 | Balanced for multi-round |
| Rounds | 3 | Diminishing returns beyond 3 on synthetic |
| Seeds expanded per round | top-3 by score | Focus on best regions |
| Budget split | equal across rounds | Simple, no tuning needed |
| Neighbor retrieval | by Tanimoto, filtered | Same as SPEC-E |
| All other params | Same as SPEC-E | Fingerprint, filters, RNG seeds |

### Multi-Target Sweep (9 targets at budget=100)

| PDB ID | Receptor Dataverse ID |
|--------|----------------------|
| 3pbl | 5257195 |
| 1iep | 5137914 |
| 2rgp | 5137916 |
| 3eml | 5137919 |
| 3ny8 | 5137915 |
| 4rlu | 5137918 |
| 4unn | 5137917 |
| 5mo4 | 5137920 |
| 7l11 | 5137921 |

Both SPEC-E and SPEC-E+ will be run on all 9 targets at budget=100
with seeds 20260707, 20260708, 20260709 (3 replicates).

**Freeze SHA:** `[TO BE RECORDED AFTER COMMIT]`

### Honest Nulls We Will Report

- If SPEC-E+ does not improve over SPEC-E on real data despite synthetic advantage
- If retrieval loses to all learned methods on some targets (library coverage insufficient)
- If deterministic search adds nothing over retrieval alone (SPEC-E vs SPEC-A gap < 0.5 in top100)
- If surrogate adds nothing over random acquisition (SPEC-D vs random control gap < 0.5 in top100)
- If %pass drops below best-in-data despite the filter gate
