# Pre-registration: Gap Decomposition for All 57 DOCKSTRING Targets

**Date:** 2026-07-08
**Status:** PREDICTIONS ONLY — awaiting audit before execution

## What we're computing

Extend the oracle-ranker gap decomposition (currently 10 targets, 1 seed,
Table 4 in the paper) to all 57 standard DOCKSTRING targets, 10 seeds,
at budget 100. This uses only existing precomputed DOCKSTRING scores —
no new docking.

For each (target, method, seed):
1. Re-run retrieval logic WITHOUT budget truncation to get FULL candidate pool
2. Look up all candidates' precomputed scores
3. Decompose total gap into retrieval gap and budget gap

## Predictions (pre-registered before running)

### Prediction 1: Budget gap dominates for expansion
For expansion at B=100, the budget gap will account for 50-65% of the
total gap across the 57-target mean, because expansion retrieves ~9000
candidates from neighbor search but can only dock ~85 within budget.

Basis: The 10-target pilot showed 53% budget-limited. Expanding to 57
targets should be similar because the neighbor expansion mechanism is
target-independent (same fingerprint radius, same top-5 expansion).

### Prediction 2: Iterative has smaller budget gap
For iterative at B=100, the budget gap will be 40-55% of total gap —
smaller than expansion's — because iterative's multi-round strategy
concentrates budget on the most productive neighborhoods, reducing waste
on unpromising candidates.

Basis: The 10-target pilot showed iterative budget gap at 47% vs
expansion's 53%.

### Sanity check 3: Retrieval-only is pure retrieval gap
For retrieval-only at B=100, budget gap will be <2% of total gap
(effectively zero) because all ~9 filtered seeds are docked — no
budget truncation occurs. This is a mechanistic guarantee (pool size
< budget), not a prediction — it serves as a sanity check that the
decomposition code is correct. If this fails, the pipeline has a bug.

Basis: The 10-target pilot showed exactly 0% budget gap for
retrieval-only. Any deviation from zero would indicate a code error.

### Prediction 4: Pool sizes are target-independent (but pool location varies)
Expansion and iterative will retrieve 8000-11000 candidates per target
regardless of target identity, because the candidate pool comes from
fingerprint similarity (target-independent) before scores are looked up.

However, the LOCATION in chemical space of these pools varies by target
because MaxMin seeds land in different fingerprint neighborhoods, and the
top-5 expansion pivots depend on which seeds score best on each target.
Two targets can have identical pool sizes but very different retrieval
gaps if one target's high-affinity molecules happen to cluster near the
expansion pivots while another's do not.

This reconciles predictions 4 and 5: pool size is target-independent
(fingerprint geometry), but pool quality (overlap with high-affinity
molecules) is target-dependent (score landscape).

Basis: The 10-target pilot showed 9205 +/- low variance for expansion
and 9256 +/- low variance for iterative. Both are driven by
top-5 x 2000 neighbor lookups minus filter failures.

### Prediction 5: Retrieval gap correlates with library coverage
Targets where the library contains many strong binders (deep pockets:
ACHE, PDE5A, ABL1) will have small retrieval gaps (<1.5 kcal/mol).
Targets with poor library coverage (BACE1, CASP3, AR) will have large
retrieval gaps (>2.5 kcal/mol).

Basis: These targets showed the highest/lowest absolute scores in the
crossover atlas; low scores = rich library = small retrieval gap.

## Falsification threshold

These predictions are falsified if ANY of the following hold:

- Prediction 1: Expansion budget fraction falls outside 40-75%
  (wider than the 50-65% point estimate to give a hard boundary)
- Prediction 2: Iterative budget fraction >= expansion's budget fraction
  (this would mean multi-round refinement makes budget allocation WORSE)
- Sanity check 3: Retrieval-only budget gap > 0.01 kcal/mol on any target
  (pipeline bug)
- Prediction 4: Pool size std across targets > 3000 for either method
  (would mean pool size IS target-dependent)
- Prediction 5: Spearman correlation between library ceiling and retrieval
  gap is positive (would mean better libraries have LARGER retrieval gaps,
  opposite of the prediction)

If falsified, we report the actual numbers without spin and discuss
why the prediction failed. No post-hoc adjustment of thresholds.

## New figure: Figure 3

Stacked horizontal bar chart. Each of 57 targets is a row. The bar is
split into retrieval gap (blue) and budget gap (orange) for expansion.
Additionally, a marker (diamond or vertical tick) shows where the random
baseline's top-1 falls relative to the library ceiling, so the reader
can see per-target whether random sampling reaches the same region as
targeted retrieval. Targets sorted by fraction of gap that is
budget-limited (most budget-limited at top). This makes the actionable
insight visual: targets at top need a surrogate ranker, targets at
bottom need generation.

## Additional analysis: crossover regression

While running the gap decomposition, also compute per-target:
- The budget at which expansion first beats iterative (crossover budget)
- Library ceiling (best score in full 260K)
- Pool coverage (fraction of top-100 library molecules in the retrieved pool)
- Filter pass rate for that target

Then run an OLS regression: crossover_budget ~ ceiling + pool_coverage
+ filter_pass_rate. This addresses the pending question "what predicts
crossover budget?" without requiring a separate experiment.

Prediction: pool coverage will be the strongest predictor (R^2 > 0.3).
Targets where the retrieved pool covers more of the top-100 will have
higher crossover budgets (retrieval stays competitive longer).

Falsification: R^2 < 0.05 for all predictors combined (no linear
relationship exists).

## What changes in the paper

- Table 4 expands from 10 to 57 targets (report mean +/- std)
- Figure 3 added (gap decomposition bar chart with random baseline) in main text
- Gap analysis section updated to reference all 57 targets
- Discussion updated to cite specific targets from the figure
- Crossover regression results added to Discussion (if significant)

## Commit SHA for this prediction

TO BE FILLED after git commit of this file.
