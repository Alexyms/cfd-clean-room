<!-- GENERATED from System-model/*.sysml (model hash a540df1ba47fa766). Do not edit by hand. -->
# Reconciliation of the model with the code

- Model: `System-model/` (00_types.sysml, 01_context.sysml, 02_interfaces.sysml, 03_architecture.sysml, 03_logical.sysml, 04_behavior.sysml, 05_requirements.sysml, 06_verification.sysml, 07_views.sysml)
- Model hash: `a540df1ba47fa766`
- Regenerate: `scripts/sysml.ps1 all` (Windows) or `bash scripts/sysml_wsl.sh all` (WSL2)

The four checks of ADR-019 D, with the model's own rules and the comparison of the register's text. This view is generated without a test run, so check 3 here is that every named test and record exists; whether the tests passed is read from a JUnit XML file by `reconcile --junit`.

## What the model holds

| Kind | Count |
|---|---|
| Parts modelled | 40 |
| Parts external | 0 |
| Interfaces | 96 |
| Dependencies | 75 |
| Item definitions | 95 |
| Port definitions | 22 |
| Requirements | 77 |
| Obligations | 129 |
| Obligations derived from a requirement the model holds | 129 |
| Obligations whose parent requirement is pending | 0 |
| Obligations resting on a decision record alone | 0 |
| Verification cases | 224 |
| Tests named | 529 |
| Modules pending migration | 0 |

## Checks

| Check | Result | Findings |
|---|---|---|
| model rules | PASS | 0 |
| 1 structure | PASS | 0 |
| 2 traceability | PASS | 0 |
| 3 verification | PASS | 0 |
| 4 drawings | PASS | 0 |

## Pending and unverified

A case pending on later work names no test and no record, and passes the checks for that reason alone: the requirements it alone verifies are **UNVERIFIED**, not settled (prompt 120).

None.

## Requirements deferred

An approved requirement that waits for a later phase, with the reason. Every case that verifies it is pending.

| Requirement | Status | Deferred to | Cases |
|---|---|---|---|
| REQ-D08 | deferred | Phase 8: comparing two rooms waits for a second room whose flow settles | VC-D08 |
