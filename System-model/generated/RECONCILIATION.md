<!-- GENERATED from System-model/*.sysml (model hash a3e608bb5040144a). Do not edit by hand. -->
# Reconciliation of the model with the code

- Model: `System-model/` (00_types.sysml, 01_context.sysml, 02_interfaces.sysml, 03_architecture.sysml, 03_logical.sysml, 04_behavior.sysml, 05_requirements.sysml, 06_verification.sysml, 07_views.sysml)
- Model hash: `a3e608bb5040144a`
- Regenerate: `scripts/sysml.ps1 all` (Windows) or `bash scripts/sysml_wsl.sh all` (WSL2)

The four checks of ADR-019 D, with the model's own rules and the comparison of the register's text. This view is generated without a test run, so check 3 here is that every named test and record exists; whether the tests passed is read from a JUnit XML file by `reconcile --junit`.

## What the model holds

| Kind | Count |
|---|---|
| Parts modelled | 36 |
| Parts external | 0 |
| Interfaces | 86 |
| Dependencies | 55 |
| Item definitions | 95 |
| Port definitions | 22 |
| Requirements | 75 |
| Obligations | 129 |
| Obligations derived from a requirement the model holds | 129 |
| Obligations whose parent requirement is pending | 0 |
| Obligations resting on a decision record alone | 0 |
| Verification cases | 214 |
| Tests named | 493 |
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

| Requirement | Status | Case | Pending on |
|---|---|---|---|
| REQ-D08 | accepted | VC-D08 | a second room (Phase 8, in 3D) |

1 requirement(s) UNVERIFIED.
