# ADR-005: Hybrid Python/CUDA C++

Transcribed on 2026-12-18 from `docs/SYSTEM.md` section 6 (archived as
`docs/archive/SYSTEM_2026-12-18.md`, prompt 119); that row was this decision's only record. The
decision and its key rationale below are the row's, word for word.

**Decision date:** 2026-04-14, the date of the row: `docs/SYSTEM.md`'s initial version, which
held it (its document history). Amended 2026-04-15 (the document history's row of that date).

## Decision

Hybrid Python/CUDA C++

## Key rationale

Python orchestration with pure NumPy reference solver for validation, CUDA C++ kernels via pybind11 for accelerated production runs. NumPy solver is the primary implementation through Phase 3 validation. CUDA acceleration is a separate deliverable after solver physics are validated. *Superseded in its implementation by ADR-017 (accepted 2026-11-16): the whole step in a C++ core through nanobind, then CUDA; the NumPy reference stays.*
