# Migration slice 4: the compiled core, the product scripts, and SYSTEM.md retired (design)

Strategy chat, 2026-12-18. Alex approved the four decisions below on 2026-12-18. The design
prompt 119 builds to, under the charter as amended on 2026-12-14: the builder applies these
design elements verbatim, transcribes the contracts' detail, keeps the bookkeeping, and reports
anything here it finds wrong under "Model feedback". The rule texts in section 5 are standing
project rules Alex approved; they are applied word for word.

## 1. The compiled core: three physical parts

| Usage | Definition | Module | Role | Functions allocated |
|---|---|---|---|---|
| cpu_core | CompiledCore | core/ (the cfdcore library and its `_cfdcore` binding) | modelled | solveTheAirflow, carryTheParticles, runAScenario |
| device_core | DeviceCore | core/cuda/ | modelled | solveTheAirflow, carryTheParticles, runAScenario |
| core_backend | CoreBackend | src/core_backend.py | modelled | solveTheAirflow, carryTheParticles, runAScenario |

The core's source files mirror the Python modules and are verified module by module by the
parity tests; they are not modelled one by one. Each definition's doc says what the part does
and never does: the core receives arrays and scalars, knows nothing of the configuration, the
boundary segments' names, file I/O or logging, and reports errors as statuses (CLAUDE.md,
"Interface Contract"). The model tool accepts a module under `core/` as a part's module.

## 2. The system boundary for scripts

In the system (physical parts):

| Usage | Module | Functions allocated |
|---|---|---|
| run_scenario | scripts/run_scenario.py | runAScenario |
| release_batch_runner | scripts/run_release_batch.py | supportDecisions |
| page_data | scripts/page_data.py | supportDecisions |
| visual_frames | scripts/visual_frames.py | recordAndPresent |
| visualize | scripts/visualize.py | recordAndPresent |

Outside the system, named in `CFD_Context` as verification and build tooling, outside the
boundary on purpose: benchmark.py, compare_runs.py, preflight.py, self_convergence.py,
stopping_probe.py, val001_order.py, view_field.py, blas_thread_probe.py, gen_system_map.py,
sysml_tool.py and its wrappers, the setup and build scripts. The model tool accepts a module
under `scripts/` as a part's module.

## 3. Requirements carried (verbatim, status and dated history kept)

| ID | Kind | Satisfied by |
|---|---|---|
| REQ-S06 | designConstraint | solver_staggered, solver_transport, cpu_core, device_core |
| REQ-N03 | designConstraint | cpu_core, device_core |
| REQ-V01, V02, V03 | capability | recordAndPresent |

The device lock's obligation waiting on REQ-S06 is derived from it now. After this slice no
obligation waits on a parent, and the register holds no requirement the model does not.

## 4. Where SYSTEM.md's remaining sections go

| Section | Destination |
|---|---|
| 1, system description | `CFD_Context`'s doc: what the system is, its boundary, its users |
| 3.1 dependency graph, 3.4 components, 3.5 runtime edges, 3.6 source fingerprint | generated model views (`System-model/generated/`): the import map, a components table (part, module, lines, responsibility from the part's doc), the runtime edges, and the source fingerprint `views --check` compares |
| 3.2 cascade rows, 3.3 concerns, 4 contracts not yet carried | items, obligations and constraints, as the earlier slices did |
| 5 scope (in, out, change process) | in and out of scope: `CFD_Context`; the change process: the charter's section 5 already holds it, so the row points there |
| 6 decision index | a generated index `docs/ADR/INDEX.md` from the ADR and ECR files |
| document history | stays with the archived copy |

Then `docs/SYSTEM.md` moves whole and unchanged to `docs/archive/SYSTEM_2026-12-18.md`.
`gen_system_map.py` keeps its import-graph reading (the model tool imports it) and stops writing
into SYSTEM.md; its regions' content is the generated views above. The model tool stops reading
SYSTEM.md: known identifiers come from the model, the ADR and ECR files and the plan's
validation tables only.

## 5. The standing rules repointed (Alex, 2026-12-18), applied word for word

**CLAUDE.md, "Interface Contracts"**, replace the numbered list with:

> 1. Asking for the change in the report's "Model feedback": the strategy chat changes the
>    model's items and interfaces (charter, section 4)
> 2. Updating all calling modules once the model holds the change
> 3. Noting the change in the PR description

**CLAUDE.md, phase gate criterion 5**, replace with:

> 5. The system model validates with no error or warning, its generated views are current
>    (`views --check`), and its reconciliation with the code and the test run is green

**CLAUDE.md, the report template's deviations sentence**, replace "and whether SYSTEM.md was
updated to reflect it" with "and the model feedback it raised".

**docs/REVIEW_POLICY.md**: every reference to SYSTEM.md becomes the system model, read through
its generated views (`System-model/generated/`: REQUIREMENTS.md, RTM.md, ICD.md, DSM.md,
ALLOCATION.md and the components table). In "Architecture Compliance": "Check the diff against
the system model's interface contracts (ICD.md) and its items". In "Cascade Analysis": "Check
the diff against the model's dependency views (DSM.md) and the obligations of each modified
part". In "Requirements Traceability": "requirements from the model (REQUIREMENTS.md, RTM.md)".
In "Documentation Impact": "Does this PR need a model change? If so it is model feedback for the
strategy chat, not an edit in this PR". The two classification examples: "Interface contract in
the model does not match implementation -> Critical"; the stale-date example is removed. The
constructor-defaults paragraph reads "documented in the PR description and the model".

**.claude/commands/cfd-review.md**, item 4: "The system model's generated views for the parts
the diff touches (`System-model/generated/`)".
