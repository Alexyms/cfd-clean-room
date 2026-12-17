<!-- GENERATED from System-model/*.sysml (model hash 4746178038747ee8). Do not edit by hand. -->
# Reconciliation of the model with the code

- Model: `System-model/` (00_types.sysml, 01_context.sysml, 02_interfaces.sysml, 03_architecture.sysml, 03_logical.sysml, 04_behavior.sysml, 05_requirements.sysml, 06_verification.sysml, 07_views.sysml)
- Model hash: `4746178038747ee8`
- Regenerate: `scripts/sysml.ps1 all` (Windows) or `bash scripts/sysml_wsl.sh all` (WSL2)

The four checks of ADR-019 D, with the model's own rules and the comparison of the register's text. This view is generated without a test run, so check 3 here is that every named test and record exists; whether the tests passed is read from a JUnit XML file by `reconcile --junit`.

## What the model holds

| Kind | Count |
|---|---|
| Parts modelled | 15 |
| Parts external | 2 |
| Interfaces | 40 |
| Dependencies | 9 |
| Item definitions | 76 |
| Port definitions | 17 |
| Requirements | 47 |
| Obligations | 64 |
| Obligations derived from a requirement the model holds | 52 |
| Obligations whose parent requirement is pending | 12 |
| Obligations resting on a decision record alone | 0 |
| Verification cases | 118 |
| Tests named | 266 |
| Modules pending migration | 12 |

## Checks

| Check | Result | Findings |
|---|---|---|
| model rules | PASS | 0 |
| 1 structure | PASS | 0 |
| 2 traceability | PASS | 0 |
| 3 verification | PASS | 0 |
| 4 drawings | PASS | 0 |
| register text | PASS | 0 |
