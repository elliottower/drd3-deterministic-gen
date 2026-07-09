# Part 2: CBR-SUBG for Molecular Docking — GNN Extension

**Status:** Planning / brainstorm
**Depends on:** Part 1 deterministic baseline (SPEC.md) being complete
**Goal:** Extend the deterministic retrieval pipeline with GNN-based subgraph reasoning, directly adapting CBR-SUBG (Das et al., ICML 2022) from knowledge base QA to molecular docking.

---

## 0. The paper story (Option C from brainstorm)

Run both pipelines on identical benchmarks:
1. **Deterministic CBR** — the existing Part 1 pipeline (retrieval + kernel surrogate + filter gate, zero learned parameters)
2. **CBR-SUBG** — same retrieval step, but replace the kernel surrogate with GNN reasoning over retrieved molecular subgraphs

The paper becomes: "Do you actually need the GNN?" If deterministic is competitive, that's the result. If the GNN helps, that's also a result. Either way, it's an honest comparison grounded in your own published method.

---

## 1. How CBR-SUBG adapts

### Original (KBQA, ICML 2022)

| Step | KBQA | Paper |
|------|------|-------|
| Query | Natural language question | Das et al. 2022 |
| Case store | Knowledge graph (Freebase) | |
| Retrieval | Find similar questions by embedding | |
| Subgraph extraction | Pull k-hop neighborhood around answer entities | |
| Reasoning | GNN message-passing over retrieved subgraph | |
| Answer | Score candidate entities | |

**Paper:** [Knowledge Base Question Answering by Case-based Reasoning over Subgraphs](https://proceedings.mlr.press/v162/das22a.html) (ICML 2022)

**Code:** [https://github.com/rajarshd/CBR-SUBG](https://github.com/rajarshd/CBR-SUBG)

### Adapted (Molecular Docking)

| Step | Molecular docking | Notes |
|------|-------------------|-------|
| Query | Target protein + desired properties (affinity, selectivity, %pass) | |
| Case store | ChEMBL as molecular knowledge graph (molecules → targets → assays → scaffolds) | OR ZINC 250K with molecular similarity graph |
| Retrieval | Find molecules with known activity against similar targets (by fingerprint, pharmacophore, or binding site similarity) | Deterministic, same as Part 1 |
| Subgraph extraction | Pull molecular neighborhood: scaffold, R-groups, SAR patterns, matched molecular pairs from similar ligand-target pairs | The novel piece |
| Reasoning | GNN message-passing over the SAR subgraph to score/rank candidates | Replaces the kernel surrogate |
| Answer | Top-k molecules ranked by predicted docking score | |

---

## 2. What the GNN sees

The subgraph for GNN reasoning is NOT just a single molecule graph. It's a **SAR (structure-activity relationship) neighborhood graph**:

- **Nodes:** molecules in the retrieved neighborhood (each represented by Morgan fingerprint or learned atom-level features)
- **Edges:** matched molecular pair transformations (single R-group substitutions connecting structurally similar molecules)
- **Node features:** known docking scores (for already-docked molecules), fingerprint bits, pharmacophore descriptors
- **Edge features:** the specific structural transformation (which fragment was swapped)
- **Target:** predict docking score for un-docked nodes in the subgraph

This is the key insight: the GNN doesn't just encode one molecule — it reasons over the *local SAR landscape* to predict which structural modifications improve binding.

---

## 3. Benchmarks

### Primary: TDC Docking Leaderboard (same as Part 1)

9 targets, 4 budgets each. Direct comparison with Part 1 deterministic baseline.

| PDB | Target | Disease relevance |
|-----|--------|-------------------|
| 3pbl | DRD3 | Schizophrenia, tremor |
| 1iep | ABL1 | CML (imatinib target) |
| 2rgp | ERK2 | Cancer signaling |
| 3eml | USP7 | Cancer (deubiquitinase) |
| 3ny8 | AKT2 | Diabetes, cancer |
| 4rlu | CLK2 | Splicing modulation |
| 4unn | HDAC2 | Epigenetic cancer |
| 5mo4 | ESR1-ant | Breast cancer |
| 7l11 | SARS-CoV-2 Mpro | COVID-19 |

### New benchmarks to add (not in Part 1)

#### PLINDER — Protein-Ligand INteractions Dataset
- **What:** ~450K protein-ligand systems with proper similarity-based splits (avoids PDBbind data leakage)
- **Why:** The new standard for structure-based drug discovery. Proper train/val/test splits based on protein similarity, ligand similarity, and interaction similarity.
- **URL:** [https://plinder.sh/](https://plinder.sh/)
- **Paper:** [https://arxiv.org/abs/2407.11597](https://arxiv.org/abs/2407.11597)
- **Install:** `pip install plinder`
- **Use:** Evaluate whether CBR retrieval over PLINDER's annotated complexes improves docking prediction vs retrieval over raw ZINC

#### PoseBusters — Physical Validity Benchmark
- **What:** Tests whether predicted docking poses are chemically valid (no steric clashes, correct bond lengths, proper stereochemistry)
- **Why:** Most SOTA docking methods produce physically impossible poses. This is the quality bar.
- **URL:** [https://github.com/maabuu/posebusters](https://github.com/maabuu/posebusters)
- **Paper:** [https://doi.org/10.1039/D3SC04185A](https://doi.org/10.1039/D3SC04185A)
- **Install:** `pip install posebusters`
- **Use:** Validate that our generated molecules produce physically valid poses, not just low docking scores

#### Polaris Benchmarks — Realistic Drug Discovery Scenarios
- **What:** Curated molecular property prediction benchmarks with scaffold splits, activity cliffs, temporal splits
- **Why:** More realistic than random splits. Tests whether methods generalize to novel scaffolds.
- **URL:** [https://polarishub.io/](https://polarishub.io/)
- **Install:** `pip install polaris-lib`
- **Use:** Test the CBR retrieval component — does retrieving from similar scaffolds actually help?

#### Dockstring — Multi-Objective Docking
- **What:** Fast docking surrogate for 58 targets with QED/SA scores
- **Why:** Already partially used in Part 1 (`experiments/dockstring_sweep.py`). Extend to full multi-objective evaluation.
- **URL:** [https://github.com/dockstring/dockstring](https://github.com/dockstring/dockstring)
- **Paper:** [https://doi.org/10.1021/acs.jcim.1c01334](https://doi.org/10.1021/acs.jcim.1c01334)
- **Use:** Fast iteration during GNN development (no Vina overhead)

#### CACHE Challenge — Prospective Wet-Lab Validation
- **What:** Predict hits, organizers test them experimentally. The gold standard.
- **Why:** No computational benchmark replaces experimental validation. A CACHE submission with CBR-SUBG would be genuinely novel.
- **URL:** [https://cache-challenge.org/](https://cache-challenge.org/)
- **Use:** Submit top predictions from the best-performing method (deterministic or GNN) for experimental testing. Check for open rounds.

#### Enamine REAL — Ultra-Large Synthesizable Library
- **What:** 37B+ make-on-demand molecules. All synthesizable by construction.
- **Why:** Changes the problem from "generate novel molecules" to "search efficiently in a massive existing space" — more CBR-friendly. Every retrieved molecule is purchasable.
- **URL:** [https://enamine.net/compound-collections/real-compounds](https://enamine.net/compound-collections/real-compounds)
- **Use:** Replace or augment ZINC 250K as the retrieval library. Much larger case store = better CBR performance.

---

## 4. Related work to read

### Retrieval-augmented molecular generation

| Paper | Year | Key idea | Relevance |
|-------|------|----------|-----------|
| RetMol (Wang et al.) | ICLR 2023 | Retrieval + transformer editing | Retrieves but no graph reasoning |
| FREED (Yang et al.) | 2023 | Fragment retrieval for pocket-based design | Retrieves fragments, not cases |
| DrugCLIP | 2024 | Contrastive molecule-protein matching | Enables retrieval by binding site similarity |
| MoleculeSTM | 2023 | Structure-text multimodal for molecules | Could power retrieval by text description |

### Case-based reasoning in chemistry

| Paper | Year | Key idea | Relevance |
|-------|------|----------|-----------|
| CBR for reaction prediction (multiple groups) | 2024-25 | Retrieve similar reactions, adapt | CBR proven in chemistry, but not docking |
| Similarity-based virtual screening (classical) | 2000s-present | Fingerprint retrieval | What Part 1 already does |

### GNNs for molecular property prediction

| Paper | Year | Key idea | Relevance |
|-------|------|----------|-----------|
| SchNet / DimeNet / GemNet | 2017-2021 | 3D-aware message passing | Could replace Morgan fingerprints in subgraph |
| Uni-Mol | 2023 | Pretrained 3D molecular transformer | Alternative to GNN for scoring |

### The CBR-SUBG paper itself

- **Title:** Knowledge Base Question Answering by Case-based Reasoning over Subgraphs
- **Authors:** Rajarshi Das, Ameya Godbole, Ankita Naik, Elliot Tower, Manzil Zaheer, Hannaneh Hajishirzi, Robin Jia, Andrew McCallum
- **Venue:** ICML 2022
- **Proceedings:** [https://proceedings.mlr.press/v162/das22a.html](https://proceedings.mlr.press/v162/das22a.html)
- **PDF:** [https://proceedings.mlr.press/v162/das22a/das22a.pdf](https://proceedings.mlr.press/v162/das22a/das22a.pdf)
- **Code:** [https://github.com/rajarshd/CBR-SUBG](https://github.com/rajarshd/CBR-SUBG)
- **Supplementary:** [https://proceedings.mlr.press/v162/das22a/das22a-supp.pdf](https://proceedings.mlr.press/v162/das22a/das22a-supp.pdf)

---

## 5. Experiment plan

### Phase 1: Establish baselines (already done in Part 1)
- SPEC-E (pure retrieval) results across 9 targets
- SPEC-A (retrieval + local search) results
- SPEC-D (geometric surrogate) results
- All deterministic, pre-registered

### Phase 2: Build CBR-SUBG molecular pipeline
1. Construct molecular SAR graph from ZINC 250K (nodes = molecules, edges = matched molecular pairs via RDKit MMP)
2. Implement subgraph extraction: given a query target, retrieve seed molecules, pull k-hop SAR neighborhood
3. Train lightweight GNN (3-layer GCN or GAT) on the subgraph to predict docking scores
4. Compare: GNN-predicted ranking vs kernel-surrogate ranking for oracle call allocation

### Phase 3: Head-to-head comparison
- Same 9 targets × 4 budgets × 3 seeds = 108 runs per method
- Metrics: top100, top10, top1, diversity, novelty, %pass, top1_%pass
- Statistical test: paired Wilcoxon signed-rank across the 36 target-budget combinations

### Phase 4: Ablations
- Retrieval method: fingerprint vs learned embedding vs binding-site similarity
- Subgraph size: k=1,2,3 hop neighborhoods
- GNN architecture: GCN vs GAT vs MPNN
- Case store: ZINC 250K vs ChEMBL subset vs Enamine REAL subset

### Phase 5: New benchmarks
- PLINDER evaluation (proper splits)
- PoseBusters physical validity check on top predictions
- Polaris scaffold-split generalization
- CACHE submission (if an open round exists)

---

## 6. Compute estimate

- GNN training: lightweight, CPU or single GPU, minutes per target
- Docking calls: same budget as Part 1 (the whole point is oracle efficiency)
- Total new compute: ~50 GPU-hours for GNN training/evaluation + same Modal CPU cost as Part 1 for docking
- Dockstring for fast iteration: free (precomputed scores)

---

## 7. The paper title options

1. "Case-Based Reasoning over Molecular Subgraphs for Oracle-Efficient Docking"
2. "Do You Need a GNN? Retrieval vs Learned Reasoning for Budget-Constrained Molecular Docking"
3. "From Knowledge Graphs to Molecular Graphs: CBR-SUBG for Drug Discovery"
4. "Retrieval-Augmented Molecular Generation via Structure-Activity Subgraph Reasoning"
