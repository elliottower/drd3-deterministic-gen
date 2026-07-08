# DRD3 Docking Molecule Generation — Deterministic Strategy Spec

**Target competition:** TDC Docking Molecule Generation Benchmark Group, `TDC.DRD3`
**Author:** Elliot Tower
**Date:** 2026-07-07
**Constraint (hard):** No trained ML models. Strictly deterministic / combinatorial / geometric methods, in the same spirit as the bracket-norm and direction-instability papers. RAG/Vespa-style retrieval and GNN-style *structural* graph operations are allowed **only where they are deterministic** (fixed index, fixed graph kernel, no learned weights).
**Disease relevance:** DRD3 (dopamine receptor D3) — tremor, schizophrenia.

---

## 0. TL;DR — Can you win?

Yes, with a scoped definition of "win." You are almost certainly **not** going to beat Graph-GA on raw `Top100` at 5000 calls (it hits -14.8, past the -12.1 best-in-data reference). But the leaderboard is **per-budget and per-metric**, and the incumbents collapse on two axes that a deterministic pipeline can dominate:

1. **The 100-call regime** — the whole board degrades sharply; GCPN goes *positive* (+3.86 Top100). A disciplined retrieval + deterministic-optimization approach that spends its tiny budget wisely is competitive here.
2. **`%pass` and `top1_%pass`** — the med-chem filter pass rate. The top docking model (Graph-GA) passes only 39% at 5000 calls; MolDQN passes 2%. Best-in-data is 78%. A deterministic pipeline that *only ever proposes filter-legal molecules* wins this axis structurally.

So the realistic, defensible, citable claim is: **"leading `%pass` / `top1_%pass` and competitive `Top100` in the 100- and 500-call regimes, using a fully deterministic, reproducible pipeline with zero trained parameters."** That is a genuine methods contribution, not a vanity ranking.

---

## Table of Contents

1. Problem statement & exact scoring
2. The current leaderboard, read adversarially
3. Design constraints from your research identity
4. The five candidate strategies (SPEC-A through SPEC-E)
5. SPEC-A: Retrieval + deterministic local search (RECOMMENDED)
6. SPEC-B: Deterministic graph-genetic search (Graph-GA without the randomness knobs)
7. SPEC-C: Fragment-assembly over a BRICS/RECAP lattice
8. SPEC-D: Geometric surrogate + acquisition (bracket-norm transplant)
9. SPEC-E: Pure RAG/Vespa nearest-neighbor screen
10. Oracle-budget allocation policy
11. Evaluation harness & submission format
12. Environment setup — download & start tonight
13. Reproducibility / pre-registration discipline
14. Risk register
15. Milestones & 3-week plan
16. Appendix: metric definitions, file layout, commands

---

## 1. Problem statement & exact scoring

Generate SMILES strings that dock well (low AutoDock Vina score) against the DRD3 receptor, training/seeding from ZINC 250K, under a hard cap on the number of docking-oracle calls. Four separate leaderboards: **100 / 500 / 1000 / 5000** max calls. Lower call budget = harder.

The submission is the **top-100 generated SMILES**, as a dict keyed by budget, each SMILES mapped to its docking score. TDC recomputes everything in `group.evaluate`. You must submit **≥3 independent runs** for mean±std.

**Metrics (all auto-computed except m1):**

| Metric | Definition | Direction | Your lever |
|---|---|---|---|
| `top100` | mean Vina of top-100 | lower better | medium |
| `top10` | mean Vina of top-10 | lower better | medium |
| `top1` | best single Vina | lower better | low (RL/GA grind wins) |
| `diversity` | mean pairwise Tanimoto dist (Morgan) of top-100 | higher better | **high** |
| `novelty` | fraction not in ZINC train | higher better | medium |
| `%pass` | fraction passing med-chem filters | higher better | **very high** |
| `top1_%pass` | best Vina among filter-passers | lower better | **very high** |
| `m1` | Molecule.one synthesizability (optional API) | context | high (deterministic filters help) |

**Ranking is officially by `top100`.** But you should optimize a *portfolio*: strong `%pass`/`top1_%pass`, high `diversity`, competitive `top100` in low-budget regimes.

---

## 2. The current leaderboard, read adversarially

Read the incumbents as a set of exploitable weaknesses, not as a wall.

- **Graph-GA** is the model to beat on `top100` at every budget (rank 1 at 5000/1000/500). It is a **genetic algorithm** — crossover + mutation over molecular graphs with **zero learned parameters** (#Params = 0). This matters enormously: *the current SOTA is already essentially deterministic-adjacent.* You are not fighting a deep net; you are fighting a well-tuned GA. You can build a fully deterministic variant.
- **Graph-GA's Achilles heel is `%pass`:** 0.393 at 5000 calls, and its `top100` at 100 calls is only -7.22 (worse than SMILES-LSTM's -7.59). It over-optimizes docking into unrealistic chemistry.
- **MolDQN** (a real trained RL net, 2.7M params) is *terrible* — bottom of every board and 2% `%pass`. Trained ML is not winning here.
- **Best-in-data** (the reference: best molecules already in ZINC) sits at -12.08 `top100`, 0.78 `%pass`. Any pure retrieval floor is anchored here.

**Strategic reading:** the winning region of the board is occupied by a parameter-free GA, and the honesty metrics are wide open. Both facts favor you.

---

## 3. Design constraints from your research identity

You explicitly want:

- **No trained ML models.** No fine-tuning, no gradient descent on a generator, no learned embeddings that require training. This rules out SPEC involving VAEs/LSTMs/RL/diffusion.
- **Deterministic first**, in the style of bracket-norm / direction-instability: fixed scoring functions, pre-registered thresholds, reproducible from a seed.
- **RAG/Vespa is welcome** — but as a *deterministic nearest-neighbor index* over ZINC/known actives, not as a learned retriever.
- **GNNs allowed only structurally** — e.g., deterministic Weisfeiler-Lehman graph kernels, Morgan fingerprints (which are a fixed hashing GNN-like operation), graph edit distance. **No trained message-passing weights.**
- **A friend can help with ML** — keep them as an optional escape hatch (a learned surrogate could later replace the deterministic surrogate in SPEC-D), but the core submission must stand without them.

Everything below respects these. Where a method has a stochastic knob (GA mutation), the spec pins the RNG seed and treats the seed as a pre-registered parameter, so the pipeline is *reproducible*, which is the property you actually care about.

---

## 4. The five candidate strategies

| Spec | One-liner | Trained ML? | Fit to you | Expected strength |
|---|---|---|---|---|
| **A** | Retrieval-seeded deterministic local search | No | ★★★★★ | Best all-round; wins low-budget + %pass |
| **B** | Deterministic Graph-GA (seeded, parameter-free) | No | ★★★★ | Best raw `top100` ceiling |
| **C** | Fragment-assembly over BRICS lattice | No | ★★★★ | Best `%pass`/synthesizability |
| **D** | Geometric surrogate + acquisition (bracket-norm) | No (optional ML later) | ★★★★★ | Best *oracle efficiency* — your signature |
| **E** | Pure RAG/Vespa NN screen | No | ★★★ | Cheap baseline, caps at best-in-data |

**Recommended build order:** E (baseline, 1 day) → A (core, week 1) → D (efficiency layer, week 2) → B/C as ablations. This gives you a working submission almost immediately and a novel methods story by week 2.

---

## 5. SPEC-A — Retrieval + deterministic local search (RECOMMENDED CORE)

### 5.1 Thesis
Most of the docking signal is already in ZINC. Retrieve the best-docking neighborhood, then improve it with a **deterministic, oracle-frugal local search** that only proposes filter-legal edits. No learning anywhere.

### 5.2 Pipeline
1. **Offline index (0 oracle calls).** Build a Vespa (or FAISS/`chem` index if you want zero infra) over ZINC 250K using **Morgan fingerprints (radius 2, 2048 bits)** — a fixed, deterministic featurization. This is your RAG store.
2. **Seed selection (spends calls).** Dock a deterministically chosen *diverse* seed set (MaxMin diversity pick over fingerprints, fixed seed) to calibrate. E.g. 20 seeds in the 100-budget, 100 in the 5000-budget.
3. **Neighborhood retrieval (0 calls).** For the best-docking seeds, retrieve k nearest ZINC neighbors by Tanimoto. Retrieval is deterministic given the index.
4. **Deterministic local edits (spends calls).** Apply a *fixed, ordered* library of chemically-sound transformations (matched molecular pair transforms, deterministic BRICS regrafts) to the current best molecules. Enumerate edits in a canonical order; dock the top candidates ranked by the SPEC-D surrogate (so you don't waste oracle calls).
5. **Filter gate (0 calls).** Every proposed molecule must pass the med-chem filters (PAINS, Lipinski-ish, the TDC `%pass` rules via RDKit) *before* it is allowed to consume an oracle call. This is the trick that makes `%pass` structurally high.
6. **Selection (0 calls).** Keep top-100 by docking score among filter-passers.

### 5.3 Why it fits you
It is exactly your bracket-norm philosophy transplanted: a **fixed scoring ladder** (retrieval similarity → deterministic surrogate → filter gate → real oracle), pre-registered, reproducible, no trained weights.

### 5.4 Determinism ledger
- Fingerprint hashing: deterministic.
- MaxMin seed pick: deterministic given RNG seed (pin it, log it, treat as pre-registered).
- Retrieval: deterministic given index.
- Edit enumeration: canonical SMILES ordering.
- The only randomness is the seed pick; log it in a DEVIATION_LOG.md exactly like your other repos.

---

## 6. SPEC-B — Deterministic Graph-GA

### 6.1 Thesis
The #1 model is a parameter-free GA. Reimplement it, remove/pin every stochastic knob, and beat it on reproducibility while matching `top100`.

### 6.2 Pipeline
- Population = retrieved ZINC actives (from SPEC-A index).
- Crossover = deterministic fragment swap at BRICS bonds, enumerated in canonical order rather than sampled.
- Mutation = fixed transformation library, applied in priority order.
- Selection = truncation selection on `surrogate score, then real docking`.
- RNG seed pinned; 3 runs differ only by seed (as TDC requires ≥3 runs).

### 6.3 Trade-off
Highest `top100` ceiling of the deterministic options, but risks the same `%pass` collapse Graph-GA suffers unless the filter gate (5.5) is enforced every generation. **Always keep the gate on.**

---

## 7. SPEC-C — Fragment-assembly over a BRICS/RECAP lattice

### 7.1 Thesis
Decompose ZINC actives into BRICS fragments, then **deterministically enumerate** recombinations that satisfy attachment-point chemistry. Every molecule assembled this way is synthesizable-by-construction, maximizing `%pass` and `m1`.

### 7.2 Pipeline
- BRICS-decompose the top-docking ZINC neighborhood (0 calls, RDKit).
- Build a fragment compatibility graph (attachment-point types = edges). This is a legitimate deterministic *graph* structure — GNN-adjacent without any learning.
- Enumerate assemblies in a canonical BFS order, gated by the surrogate + filters.
- Dock only the surrogate-top assemblies.

### 7.3 Strength
Probably the single best `%pass`/`top1_%pass` strategy. Weaker on raw `top1` because it can't explore exotic high-affinity chemistry.

---

## 8. SPEC-D — Geometric surrogate + acquisition (bracket-norm transplant)

### 8.1 Thesis
This is your *signature contribution* and the reason to enter at all. Docking is expensive; the budget is the whole game. Build a **deterministic geometric surrogate** for docking affinity so that real oracle calls are spent only on candidates the surrogate ranks highly. Directly reuses the drug-perturbation-geometry machinery.

### 8.2 The surrogate (no training)
- Represent each molecule as a point/vector via fixed featurization (Morgan bits, pharmacophore counts, or a deterministic WL graph-kernel embedding).
- Maintain the set of already-docked molecules with known scores (the "anchors").
- Predict a new molecule's score by a **deterministic kernel-weighted estimate** over anchors — e.g. Nadaraya-Watson with a Tanimoto kernel. This is closed-form, no gradients, no fitting.
- Add a **stability/curvature term** in the spirit of transport-stability: penalize candidates whose predicted score is unstable under small structural perturbations (local geometric roughness), because those are the ones docking will surprise you on. This is a *direct* transplant of the direction-instability idea onto chemical space.

### 8.3 Acquisition (no training)
- Deterministic acquisition: rank unlabeled candidates by `predicted_score - lambda * local_instability`, dock the top-b, update anchors, repeat. `lambda` is pre-registered.
- This is a deterministic active-learning loop *without a learned model* — the surrogate is a fixed kernel estimator.

### 8.4 Why this is the paper
You get a clean methods claim: **"a parameter-free geometric surrogate improves docking-oracle efficiency, especially in the 100/500-call regimes,"** measured as `top100` at fixed budget vs. random/greedy acquisition. That is publishable independent of the leaderboard rank, and it re-uses your existing code.

---

## 9. SPEC-E — Pure RAG/Vespa nearest-neighbor screen (baseline)

### 9.1 Thesis
Simplest possible: index ZINC, retrieve the k molecules most similar to known DRD3 actives, dock them, submit top-100. Zero optimization.

### 9.2 Use
- This is your **day-1 baseline and sanity check** for the harness.
- It caps around best-in-data (`top100` ≈ -12). Use it to prove the pipeline end-to-end before adding search.
- It's also the honest control in the paper: "how much does the deterministic search add over retrieval alone?"

### 9.3 Vespa note
Vespa is overkill for 250K molecules (FAISS or even brute-force Tanimoto in RDKit is fine), but if you *want* the Vespa muscle memory, a Vespa app with a tensor field of Morgan bits and a Tanimoto/Jaccard rank-profile is a clean, deterministic fit. Keep it optional.

---

## 10. Oracle-budget allocation policy

Pre-register this per budget (treat as frozen parameters):

| Budget | Seeds docked | Search iters | Cands/iter docked | Reserve for final top-100 verify |
|---|---|---|---|---|
| 100 | 15 | 3 | 20 | remainder |
| 500 | 40 | 6 | 60 | remainder |
| 1000 | 60 | 8 | 100 | remainder |
| 5000 | 150 | 15 | 300 | remainder |

Rule: **never dock a molecule that fails the filter gate**, and **never dock a molecule whose surrogate rank is below the batch cutoff.** The budget is spent on verification, not exploration.

---

## 11. Evaluation harness & submission format

### 11.1 Loading
```python
from tdc.benchmark_group import docking_group
group = docking_group(path='data/', file_format='oracle', pyscreener_path='PATH_TO_PyScreener')
benchmark = group.get('DRD3', num_max_call=5000)
oracle_fct, data, name = benchmark['oracle'], benchmark['data'], benchmark['name']
```

### 11.2 Prediction dict (top-100 per budget)
```python
predictions = {name: { 5000: { smiles: score, ... } }}   # 100 entries
```

### 11.3 Three runs (required)
```python
out = group.evaluate_many([run1, run2, run3], save_file_name='result', m1_api='XXXXX')
# -> result.pkl (this is what you upload via the Google Form)
```
`m1_api` optional; submit without it first, add synthesizability later.

### 11.4 What you upload
The auto-generated `result.pkl` + the TDC submission Google Form. No leaderboard PR; it's form-based.

---

## 12. Environment setup — download & start tonight

**Short answer: yes, you can start tonight, but budget ~1 evening for the docking backend.** The data (ZINC 250K + DRD3 receptor) downloads automatically through TDC; the friction is PyScreener + AutoDock Vina.

### 12.1 Fastest path (Docker — recommended for tonight)
PyScreener ships a Dockerfile that installs Vina and all deps. This avoids the ADFR-Suite PATH pain.
```bash
git clone https://github.com/coleygroup/pyscreener
cd pyscreener
docker build -t pyscreener:vina --target vina .
```

### 12.2 Native path (if you prefer conda)
```bash
# 1. pyscreener + deps
conda env create -f environment.yml   # from the pyscreener repo
conda activate pyscreener
pip install pyscreener

# 2. AutoDock Vina 1.1.2  (NOT 1.2 — pyscreener is incompatible with 1.2)
#    plus ADFR Suite for prepare_receptor
#    verify:
which prepare_receptor      # must resolve
which vina                  # must resolve

# 3. TDC
pip install pytdc
```

### 12.3 Smoke test (do this before anything else)
```bash
pyscreener --smoke-test --screen-type vina --metadata-template '{"software":"vina"}'
```
If that passes, dock benzene as the library check:
```python
import ray; ray.init()
import pyscreener as ps
md = ps.build_metadata("vina")
vs = ps.virtual_screen("vina", ["5WIU.pdb"], (-18.2,14.4,-16.1), (15.4,13.9,14.5), md, ncpu=8)
print(vs("c1ccccc1"))   # ~ -4.4
```

### 12.4 Then pull the benchmark (auto-downloads ZINC + DRD3)
```python
from tdc.benchmark_group import docking_group
group = docking_group(path='data/', file_format='oracle', pyscreener_path='PATH_TO_PyScreener')
benchmark = group.get('DRD3', num_max_call=100)   # start with the cheapest budget
```

### 12.5 Gotchas (from the docs)
- **Vina 1.1.2 only.** Vina 1.2 silently breaks pyscreener.
- **`prepare_receptor` must be on PATH** (ADFR Suite). This is the #1 install failure.
- **Ray** is the parallel backend; `ncpu=2..8` locally. Run `ray start --head --num-cpus N` if you want to cap cores.
- **Temp files:** pyscreener writes many intermediates to `tempfile.gettempdir()`; make sure that path is writable.
- **macOS caveat:** Vina/ADFR native builds are happiest on Linux. On your Mac, **use the Docker path** or a Linux box/VM to avoid a night lost to compilation.

---

## 13. Reproducibility / pre-registration discipline

Mirror your bracket-norm workflow exactly:
- Freeze the scoring ladder (retrieval sim → surrogate → filter → oracle) and all thresholds in a `PREREGISTRATION.md` before docking anything real.
- Log every analytic knob (k, lambda, seed, budget split, filter set) in `DEVIATION_LOG.md`.
- Pin RNG seeds; the 3 required runs differ only by declared seeds.
- Separate `--synthetic` (tiny fake receptor / cached scores) from `--real` runs, same as your experiment scripts.
- Emit a results JSON per budget with the full metric dict, so the numbers are auditable (this is exactly the artifact that was missing from the bracket-norm run earlier).

---

## 14. Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| PyScreener/Vina install eats a day | High | Med | Use Docker image; dock benzene smoke test first |
| macOS native Vina fails | High | Med | Docker or Linux VM |
| Can't beat Graph-GA on `top100` | High | Low | Compete on `%pass`/low-budget; that's the real claim |
| Filter gate too strict → few candidates | Med | Med | Tier filters; log pass rate at each tier |
| Surrogate adds no efficiency | Med | Med | Pre-register vs. random-acquisition control; report honestly |
| Docking is slow, 5000 calls take too long | Med | Med | Start with 100-budget board; parallelize via ray ncpu |
| m1 API terms / access | Low | Low | Submit without m1 first |

---

## 15. Milestones & 3-week plan

**Week 1 — Harness + baseline.**
- Day 1-2: PyScreener/Vina via Docker; smoke test; benzene dock.
- Day 3: TDC `docking_group` loads DRD3; dock 15 seeds at 100-budget.
- Day 4-5: SPEC-E retrieval baseline end-to-end; first `result.pkl`; submit to the 100-call board. **You are on the leaderboard by end of week 1.**

**Week 2 — Core deterministic search + surrogate.**
- SPEC-A local search with filter gate.
- SPEC-D geometric surrogate + acquisition; ablate vs. random acquisition (the paper figure).
- Fill all four budget boards.

**Week 3 — Polish + honesty metrics.**
- Add BRICS assembly (SPEC-C) for `%pass`.
- Add m1 synthesizability.
- 3 seeded runs per budget; final `evaluate_many`; write-up.

---

## 16. Appendix

### 16.1 Suggested repo layout
```
drd3-deterministic-gen/
  PREREGISTRATION.md
  DEVIATION_LOG.md
  geometry/            # reuse from drug-perturbation-geometry
    surrogate.py       # deterministic kernel surrogate + instability term
    fingerprints.py
  index/               # RAG store (FAISS or Vespa)
    build_index.py
  search/
    local_search.py     # SPEC-A
    graph_ga.py         # SPEC-B
    fragment_assembly.py # SPEC-C
  filters/
    medchem_gate.py     # PAINS + Lipinski + TDC %pass rules
  experiments/
    run_budget.py       # --budget {100,500,1000,5000} --seed N --synthetic|--real
  results/
    drd3_100/ drd3_500/ drd3_1000/ drd3_5000/
```

### 16.2 Filter gate contents (deterministic, RDKit)
- PAINS substructure filters
- Lipinski / Ghose ranges
- Synthetic-accessibility (SA score) cutoff
- Valence / RDKit sanitize (kills the garbage SMILES the RL models emit)

### 16.3 Key commands
```bash
# baseline, cheapest board
python experiments/run_budget.py --budget 100 --seed 20260707 --real
# full sweep
for b in 100 500 1000 5000; do for s in 1 2 3; do \
  python experiments/run_budget.py --budget $b --seed $s --real; done; done
```

### 16.4 The one decision you still owe yourself
Pure generator (SPEC-B/C produce molecules outright) vs. acquisition layer (SPEC-D wraps A/C to spend oracle calls wisely). **Recommendation: build A+D together.** A produces candidates; D decides which ones to actually dock. That single combined system is your whole submission *and* your whole paper, with no trained ML anywhere.

---

*End of spec.*
