<!-- GENERATED from System-model/*.sysml (model hash d4c9f498b792fcc9). Do not edit by hand. -->
# Reconciliation of the model with the code

- Model: `System-model/` (00_types.sysml, 01_context.sysml, 02_interfaces.sysml, 03_architecture.sysml, 03_logical.sysml, 04_behavior.sysml, 05_requirements.sysml, 06_verification.sysml, 07_views.sysml)
- Model hash: `d4c9f498b792fcc9`
- Regenerate: `scripts/sysml.ps1 all` (Windows) or `bash scripts/sysml_wsl.sh all` (WSL2)

The four checks of ADR-019 D, with the model's own rules and the comparison of the register's text. This view is generated without a test run, so check 3 here is that every named test and record exists; whether the tests passed is read from a JUnit XML file by `reconcile --junit`.

## What the model holds

| Kind | Count |
|---|---|
| Parts modelled | 36 |
| Parts external | 0 |
| Interfaces | 85 |
| Dependencies | 55 |
| Item definitions | 94 |
| Port definitions | 22 |
| Requirements | 75 |
| Obligations | 129 |
| Obligations derived from a requirement the model holds | 129 |
| Obligations whose parent requirement is pending | 0 |
| Obligations resting on a decision record alone | 0 |
| Verification cases | 212 |
| Tests named | 469 |
| Modules pending migration | 0 |

## Checks

| Check | Result | Findings |
|---|---|---|
| model rules | PASS | 0 |
| 1 structure | PASS | 0 |
| 2 traceability | PASS | 0 |
| 3 verification | PASS | 0 |
| 4 drawings | PASS | 0 |
