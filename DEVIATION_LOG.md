# Deviation Log

All deviations from the pre-registered parameters in PREREGISTRATION.md are recorded here.

---

## Entry 1 — Ghose filter excluded from gate (2026-07-07, pre-freeze)

**What:** `passes_ghose()` is implemented in `filters/medchem_gate.py` but excluded
from `passes_all()`. The filter gate uses PAINS + Lipinski + SA only.

**Why:** Ghose's atom-count floor (>=20 heavy atoms) rejects valid drug-like
molecules including benzene (6 atoms) and ibuprofen (15 atoms). Since the gate's
purpose is to block unrealistic chemistry (PAINS alerts, Lipinski violations,
unsynthesizable molecules), the Ghose filter is too restrictive as a mandatory
AND condition. Lipinski already covers molecular weight/lipophilicity.

**Impact:** More molecules pass the gate. This is conservative — it means more
oracle calls are spent on borderline molecules rather than fewer. The `passes_ghose()`
function remains available for optional post-hoc analysis.
