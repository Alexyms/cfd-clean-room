# Migration ledger: the compiled core, the scripts and SYSTEM.md retired

ADR-019 G asks each slice of the system model for a ledger: every paragraph and table row of the
`docs/SYSTEM.md` text the slice covers, each with where it went. This is migration slice 4's, the
last (prompt 119, design `docs/model_migration/slice_core_retire.md`). It covers everything the
earlier ledgers did not: the document's header, section 1, section 2's prose and headings with
the rows of REQ-S06, REQ-V01 to REQ-V03, REQ-N02 and REQ-N03, section 3's prose, the generated
regions of sections 3.1 and 3.4 to 3.6, section 3.2's rows for the compiled core and its
backend, section 3.3's concerns as the core and the visualisation hold them, section 4's opening
and its retired modules, section 5, section 6 and the document history; then the annotations
file `docs/system_map_annotations.toml`, whose two columns 3.4 rendered; then the rows of the
earlier ledgers that named this slice, each with its destination now. The first table says which
ledger holds each part of the document, so that every paragraph and row has one.

**How to read it.** Line numbers are those of `docs/SYSTEM.md` at commit 3bc6e01, the base of
this branch. The branch changes no line of it and moves it whole to
`docs/archive/SYSTEM_2026-12-18.md` by `git mv`, so the same numbers read the archive. The
earlier ledgers give theirs at their own bases (d5b07f3, 80d225f, 5b0e827, 50dedcd); between
those bases rows were added above some sections, so their numbers can sit a few lines from
these. A row is one unit of text: a register row, a clause of a cascade row, a prose paragraph
or part of one, or one or more lines of a generated region. "Opens" quotes the words the unit
starts with.

**Destinations**, as in the earlier slices' ledgers:

- A model element is named by its qualified name. An obligation is named with its identifier and
  the verification case that pins it.
- `docstring:` names the module and the docstrings that say it. No docstring needed a contract
  added in this slice.
- `the code:` names a definition, a header of the compiled core, or a committed file.
- `generated view:` is text the tool now derives from the model and the source:
  `System-model/generated/` and, for the decision records, `docs/ADR/INDEX.md`.
- `archive only` is used for the history of where and when a thing was built, for the
  document's own metadata and history, and for nothing else.
- A standing document is named where it holds the rule: `docs/CHARTER.md`, `CLAUDE.md`,
  `docs/REVIEW_POLICY.md`.

## Where every part of SYSTEM.md is

| Section | Lines | Ledger |
|---|---|---|
| Header | 1 to 9 | this one |
| 1 System description | 11 to 21 | this one |
| 2 Requirements: prose and headings | 23 to 31, 53 to 56, 72 to 75, 81 to 84, 93 to 96, 101 to 104 | this one |
| 2.1 REQ-S01 to S05, S08 to S10, S12 to S18 | 33 to 37, 40 to 42, 44, 46 to 51 | `ledger_flow.md` |
| 2.1 REQ-S06 | 38 | this one |
| 2.1 REQ-S07, S11, S12.1 | 39, 43, 45 | `ledger_foundation.md` |
| 2.2 REQ-T01 to T14 | 57 to 70 | `ledger_transport.md` |
| 2.3 REQ-C01 to C04 | 76 to 79 | `ledger_foundation.md` |
| 2.4 REQ-A01 to A05, A07 | 85 to 89, 91 | `ledger_operate.md` |
| 2.4 REQ-A06 | 90 | `ledger_transport.md` |
| 2.5 REQ-V01 to V03 | 97 to 99 | this one |
| 2.6 REQ-N01 | 105 | `ledger_transport.md` |
| 2.6 REQ-N02, N03 | 106, 107 | this one |
| 2.6 REQ-N04 | 108 | `ledger_flow.md` |
| 3 opening, 3.1 and its generated region | 110 to 183 | this one |
| 3.2 opening and header | 185 to 190 | this one |
| 3.2 rows of config, constants, mesh, staggered, boundary_registry | 191 to 195 | `ledger_foundation.md` |
| 3.2 rows of boundary_staggered, boundary_vents, momentum, turbulence, pressure, multigrid, solver_staggered, stopping, forces | 196, 197, 199, 200, 202 to 205, 216 | `ledger_flow.md` (their mentions of `core/` and the scripts: the last section here) |
| 3.2 rows of boundary_concentration, scalar_scheme, solver_transport, particles, monitor, time_integration, io_manager | 198, 201, 206, 207, 209, 211, 215 | `ledger_transport.md` (their mentions of the core and the scripts: the last section here) |
| 3.2 rows of scenarios, device_lock, placement | 208, 213, 214 | `ledger_operate.md` (their mentions of the scripts: the last section here) |
| 3.2 rows of core/ and core_backend.py | 210, 212 | this one |
| 3.3 Cross-cutting concerns | 218 to 226 | each slice for its parts; the core and the visualisation here |
| 3.4 Components, 3.5 Runtime edges, 3.6 Source fingerprint | 228 to 296 | this one (each module's row: also its slice's ledger) |
| 4 opening | 298 to 300 | this one |
| 4 blocks of config, mesh, staggered, boundary_registry | 302 to 651 | `ledger_foundation.md` |
| 4 blocks of boundary_staggered, boundary_vents, momentum, pressure, multigrid, solver_staggered, stopping, turbulence, forces | 652 to 1202, 1343 to 1467, 2301 to 2334 | `ledger_flow.md` |
| 4 blocks of particles, boundary_concentration, scalar_scheme, solver_transport, monitor, time_integration, io_manager | 1203 to 1342, 1468 to 1774, 1966 to 2300 | `ledger_transport.md` |
| 4 blocks of placement, scenarios | 1775 to 1965 | `ledger_operate.md` |
| 4 code fences (the lines that hold a fence alone) | in each block | no text |
| 4 Retired modules | 2335 to 2350 | this one |
| 5 Scope Boundaries | 2352 to 2391 | this one |
| 6 Architecture Decision Records | 2393 to 2418 | this one |
| Document History | 2420 to 2564 | this one |

## Header

| Lines | Opens | Destination |
|---|---|---|
| 1 | # System Architecture Document | archive only (the document's title) |
| 3 | **Project:** CFD Clean Room Simulation | `CFD_Context` (its documentation: what the system is) |
| 4 | **Status:** ECR-001 closed; the staggered Navier-Stokes solver | archive only (when the solvers were built and the requests closed)<br>generated view: `docs/ADR/INDEX.md` (ECR-001 to ECR-003, ADR-010, ADR-012, ADR-013)<br>where the project stands: `docs/STATUS.md`, `docs/PROJECT_PLAN.md` |
| 5 | **Last Updated:** 2026-12-10 | archive only |
| 7 | This document is the single reference for system architecture | `docs/CHARTER.md` section 3 (structure, interfaces, requirements and their verification: the system model; the row repointed at the archive in this slice)<br>`.claude/commands/cfd-review.md` item 4 and `docs/REVIEW_POLICY.md` (the review reads the model's generated views; repointed in this slice) |
| 9, 21, 110, 296, 2350, 2391, 2418 | --- | no text (separators) |

## 1 System Description

| Lines | Opens | Destination |
|---|---|---|
| 11 | ## 1. System Description | `CFD_Context` (its documentation) |
| 13 | A from-scratch Computational Fluid Dynamics engine | `CFD_Context` (its documentation, word for word) |
| 15 | The simulation domain is a vertical cross-section | `CFD_Context` (its documentation, word for word) |
| 17 | The product's purpose is comparative | `CFD_Context` (its documentation, word for word) |
| 19 | Amended 2026-10-15 (Alex, prompt 58, before the Phase 3 gate) | `CFD_Context` (its documentation, word for word) |

`CFD_Context`'s documentation adds the system's users and boundary (`docs/CHARTER.md` section 1
and the design's section 4), which section 1 did not state.

## 2 Requirements: prose, headings and this slice's rows

| Lines | Opens | Destination |
|---|---|---|
| 23 | ## 2. Requirements | generated view: `System-model/generated/REQUIREMENTS.md` |
| 25 | Requirements are organized by subsystem. | generated view: `System-model/generated/REQUIREMENTS.md` (each requirement's identifier, statement, rationale with its dated history and Verified By text, in the register's form); `CFD_Types::ReqMeta`; the verification cases: `System-model/generated/RTM.md` |
| 27, 53, 72, 81, 93, 101 | ### 2.1 Solver Requirements, ### 2.2 Transport, ### 2.3 Configuration, ### 2.4 Alert System, ### 2.5 Visualization, ### 2.6 Numerical | generated view: `System-model/generated/REQUIREMENTS.md` (the register in identifier order, grouped by the identifier's letter) |
| 29 | Since ECR-001 step 9 (2026-09-30), "the NS solver" in this table | `ledger_flow.md` |
| 31 to 32, 55 to 56, 74 to 75, 83 to 84, 95 to 96, 103 to 104 | \| ID \| Requirement \| Rationale \| Verified By \| | generated view: `System-model/generated/REQUIREMENTS.md` (the register's header) |
| 38 | \| REQ-S06 \| | REQ-S06 `CFD_Requirements::REQ_S06`: the statement is its documentation, the rationale with its dated history the documentation named `rationale`, the Verified By cell the documentation named `verifiedBy`, the status and the kind (designConstraint) `ReqMeta`; satisfied by solver_staggered, solver_transport, cpu_core and device_core; verified by VC-S06 `CFD_Verification::VC_S06_ReferenceAndCompiled`; the device lock's obligation OBL-S06-1 (case VC-S06-1), which waited on it, derived from it now; its obligations OBL-S06-2 to OBL-S06-7, each in the core's and the backend's rows below |
| 97 | \| REQ-V01 \| | REQ-V01 `CFD_Requirements::REQ_V01`: as REQ-S06's row; capability, satisfied by recordAndPresent; verified by VC-V01 `CFD_Verification::VC_V01_Videos` (Manual review: an inspection settled at review, its record `docs/reports/phase7_visualize.md`); the pilot's OBL-V01-1 (case VC-V01-1), which waited on it, derived from it now; OBL-V01-2 `CFD_Requirements::OBL_V01_2` (case VC-V01-2)<br>`CFD_Architecture::VisualFrames`, `CFD_Architecture::Visualizer` |
| 98 | \| REQ-V02 \| | REQ-V02 `CFD_Requirements::REQ_V02`: as REQ-S06's row; capability, satisfied by recordAndPresent; verified by VC-V02 `CFD_Verification::VC_V02_ChannelAndDeposition` (the records its Verified By names); OBL-V02-1 `CFD_Requirements::OBL_V02_1` (case VC-V02-1) |
| 99 | \| REQ-V03 \| | REQ-V03 `CFD_Requirements::REQ_V03`: as REQ-S06's row; capability, satisfied by recordAndPresent; verified by VC-V03 `CFD_Verification::VC_V03_LayoutsOverlaid` (review) and VC-V03-T `CFD_Verification::VC_V03_SensorStates` (the test its Verified By names, `tests/test_visualize.py`); OBL-V03-1 `CFD_Requirements::OBL_V03_1` (case VC-V03-1) |
| 106 | \| REQ-N02 \| | REQ-N02 `CFD_Requirements::REQ_N02`: as REQ-S06's row; capability, satisfied by carryTheParticles, as `docs/model_migration/logical_layer.md` classifies it (the slice's design leaves it out; Alex, 2026-12-18: carry it with that kind); verified by VAL-008 `CFD_Verification::VAL008_GridConvergence`, the case its Verified By names, with `tests/test_grid_convergence.py`'s tests |
| 107 | \| REQ-N03 \| | REQ-N03 `CFD_Requirements::REQ_N03`: as REQ-S06's row; designConstraint, satisfied by cpu_core and device_core; verified by VC-N03 `CFD_Verification::VC_N03_ParityAtTwoLevels` (the parity modules and the end-to-end report its Verified By names); its obligations OBL-N03-1 to OBL-N03-7, each in the core's row below |

The model holds every requirement the register held, 51 rows, and 24 more that it alone holds
(`tests/test_sysml_tool.py`, `TestTheCoreSlice::test_the_model_holds_every_requirement_of_the_register`).

## 3 Module Dependency Map: prose and 3.1

| Lines | Opens | Destination |
|---|---|---|
| 112 | ## 3. Module Dependency Map | generated views: `System-model/generated/DSM.md`, `System-model/generated/COMPONENTS.md` |
| 114 | This section defines which modules depend on which. | generated view: `System-model/generated/DSM.md` (the connections, the cascade and the source's import table beside them)<br>`docs/REVIEW_POLICY.md`, "Cascade Analysis" (the model's dependency views and the obligations of each modified part; repointed in this slice) |
| 116 | ### 3.1 Dependency Graph | generated view: `System-model/generated/COMPONENTS.md`, "The package's import map" |
| 118 | Generated from the import statements in `src/` by `scripts/gen_system_map.py`. | generated view: `System-model/generated/COMPONENTS.md`, written by `scripts/sysml_tool.py views` with `scripts/gen_system_map.py`'s reading and compared by `views --check`, which CI's sysml job runs; the CI step `gen_system_map.py --check` is gone |
| 120 to 152 | the dsm region's matrix | generated view: `System-model/generated/COMPONENTS.md` (the same function, `gen_system_map.render_dsm`) |
| 153 to 179 | Rows import columns. Edges, 111 total: | generated view: `System-model/generated/COMPONENTS.md` (the edge list); per part, `System-model/generated/DSM.md` (the import table, each import with what connects it) |
| 180 | Cycles of any length: **none**. | generated view: `System-model/generated/COMPONENTS.md` (the depth-first cycle search, `gen_system_map.find_cycles`) |
| 182 | This matrix is generated from the import statements in `src/` | generated view: `System-model/generated/COMPONENTS.md` (its closing sentence now names DSM.md's cascade, generated from the model's connections, in place of the hand-kept 3.2) |
| 120, 183 | <!-- BEGIN GENERATED: dsm --> | no text (a region marker; views are whole files) |

## 3.2 Cascade rules: opening, the compiled core's row and its backend's

| Lines | Opens | Destination |
|---|---|---|
| 185 | ### 3.2 Cascade Rules | generated view: `System-model/generated/DSM.md`, "Cascade: if you change a part, check what it hands to" |
| 187 | When a PR modifies a module, the reviewer verifies impact | generated view: `System-model/generated/DSM.md` (the cascade)<br>`docs/REVIEW_POLICY.md`, "Cascade Analysis" |
| 189 to 190 | \| Modified Module \| Check These Downstream Modules \| What to Check \| | generated view: `System-model/generated/DSM.md` (the cascade's columns: changed part, the parts to check, through what) |
| 210 | \| core/ (ADR-017 A, replacing csolver/; built from Phase 6 step 1, prompt 86: CMake, the library cfdcore, GoogleTest by CTest, the nanobind module _cfdcore | `CFD_Architecture::CompiledCore` (its documentation), `CFD_Architecture::CleanRoomSimulation::cpu_core`<br>the code: `core/CMakeLists.txt`, `core/pyproject.toml`, `core/python/bindings.cpp`, `scripts/build_core.sh`; `CLAUDE.md`, "C++ Coding Standards", Files<br>archive only (when it was built, and what it replaced) |
| 210 | `reduce`, whose `pairwise_sum` is `np.sum` bit for bit on aligned, contiguous float64 arrays | OBL-N03-2 `CFD_Requirements::OBL_N03_2` (case VC-N03-2) (bit for bit)<br>OBL-N03-1 `CFD_Requirements::OBL_N03_1` (case VC-N03-1) (an unaligned array refused with a TypeError)<br>the code: `core/include/cfdcore/reduce.hpp` |
| 210 | from step 2a, prompt 87: `layout` and `grid` (templates on the direction count | OBL-N03-2 (case VC-N03-2)<br>OBL-N03-1 (case VC-N03-1) (Grid2's refusal of faces or nodes not finite and strictly increasing)<br>the code: `core/include/cfdcore/layout.hpp`, `grid.hpp`, `scalar.hpp`<br>archive only (when) |
| 210 | from step 2b, prompt 88: `scalar`'s implicit solve | OBL-N03-2 (case VC-N03-2) (Jacobi bit for bit, conjugate gradients at the reference's count, differing counts reported, not asserted)<br>OBL-N03-1 (case VC-N03-1) (the reference's refusals, an `out` that overlaps an input refused)<br>the code: `core/include/cfdcore/scalar.hpp`, `reduce.hpp` (`blocked_dot`)<br>archive only (when) |
| 210 | from step 2c, prompt 89: `lanes` | `CLAUDE.md`, "C++ Coding Standards", Kernels (the block form, `lanes.hpp`)<br>OBL-N03-2 (case VC-N03-2) (every value and its order unchanged)<br>the code: `core/include/cfdcore/lanes.hpp`<br>archive only (when) |
| 210 | round 1, prompt 89b: the core builds for `-march=x86-64-v3` | `CLAUDE.md`, "C++ Coding Standards", Style (the flags) and Kernels (the limited QUICK face value)<br>the code: `core/include/cfdcore/lanes.hpp`, `grid.hpp`<br>archive only (when) |
| 210 | from step 3a, prompt 90: `transport` (one class step | OBL-N03-2 (case VC-N03-2) (`step` equal to `solve_timestep` bit for bit)<br>OBL-N03-3 `CFD_Requirements::OBL_N03_3` (case VC-N03-3) (the budget's ten terms by name, the breach's attributes, the reference's exceptions)<br>OBL-S06-2 `CFD_Requirements::OBL_S06_2` (case VC-S06-2) (the binding imports nothing from src)<br>`CFD_Architecture::CleanRoomSimulation::backendMapsTheBudget`<br>the code: `core/include/cfdcore/transport.hpp`, `reduce.hpp` (`buffered_sum`)<br>archive only (when, and round 1's tests, prompt 90b) |
| 210 | from step 3b, prompt 91: `channels` | OBL-N03-2 (case VC-N03-2) (bit for bit the reference over whole runs)<br>OBL-N03-3 (case VC-N03-3) (the recovery state's names, the maps' shape)<br>OBL-S06-4 `CFD_Requirements::OBL_S06_4` (case VC-S06-4) (`March2`'s reading and stops)<br>the code: `core/include/cfdcore/channels.hpp`, `arrival.hpp`, `recovery.hpp`, `march.hpp`<br>archive only (when) |
| 210 | from step 4a, prompt 92: `momentum` (`predictor<D>`, written per direction | OBL-N03-2 (case VC-N03-2)<br>OBL-N03-4 `CFD_Requirements::OBL_N03_4` (case VC-N03-4) (the edges' and the keys' orders)<br>OBL-N03-1 (case VC-N03-1) (a key that is not finite, out of range or a bool refused)<br>generated view: `docs/ADR/INDEX.md` (ADR-017, decision 4)<br>the code: `core/include/cfdcore/momentum.hpp`<br>archive only (when) |
| 210 | from step 4b, prompt 93: `multigrid` | OBL-N03-2 (case VC-N03-2) (bit for bit; a V-cycle to 1e-12; the pseudo-inverse within its condition's rounding)<br>OBL-N03-3 (case VC-N03-3) (`PressureBreakdown`)<br>OBL-N03-4 (case VC-N03-4) (the outlets' and the arrays' orders)<br>the code: `core/include/cfdcore/multigrid.hpp`, `dense.hpp`, `pressure.hpp`; `core/tests/test_three_directions.cpp`<br>archive only (when) |
| 210 | from step 5a, prompt 94: `elementary` (the C library's log and pow | OBL-N03-5 `CFD_Requirements::OBL_N03_5` (case VC-N03-5) (the C library, and NumPy with its AVX-512 loops off)<br>OBL-N03-2 (case VC-N03-2) (bit for bit; ill-conditioned states reported, not asserted)<br>OBL-N03-3 (case VC-N03-3) (`PositivityFailure`, the attributes read by name)<br>the code: `core/include/cfdcore/elementary.hpp`, `positions.hpp`, `turbulence.hpp`, `walls.hpp`<br>archive only (when) |
| 210 | from step 5b, prompt 95: `elementary`'s `exp` | OBL-N03-2 (case VC-N03-2) (the rule's verdict bit for bit, the estimate to rounding)<br>OBL-N03-4 (case VC-N03-4) (the rule's tuple, `RATE_WINDOW` handed in)<br>the code: `core/include/cfdcore/stopping.hpp`, `flow.hpp`<br>archive only (when) |
| 210 | from step 7's first pass, prompt 98: `CFD_CORE_CUDA` (OFF by default and in CI) | `CFD_Architecture::DeviceCore` (its documentation), `CFD_Architecture::CleanRoomSimulation::device_core`<br>OBL-N03-6 `CFD_Requirements::OBL_N03_6` (case VC-N03-6) (the label `cuda`, its skip and `CFD_REQUIRE_CUDA=1`)<br>`CLAUDE.md`, "Testing" (the CUDA module's tests)<br>the code: `core/cuda/`<br>archive only (when) |
| 210 | from step 7's second pass, prompt 99: `_cfdcore` is built with `CFD_CORE_CUDA` | `CFD_Architecture::DeviceCore` (its documentation: `cuda_device()`)<br>OBL-S06-2 (case VC-S06-2) (refused under cuda where built without CUDA or with no device)<br>the code: `core/python/bindings.cpp`, `scripts/build_core.sh`<br>archive only (when) |
| 210 | from step 7's third pass, prompt 100: `cfdcore_cuda` adds the run object | OBL-N03-6 (case VC-N03-6) (the reduction plans the host's `reduce` bit for bit; a CUDA error a status)<br>`CLAUDE.md`, "C++ Coding Standards", Kernels (`CFDCORE_SHARED`)<br>the code: `core/cuda/include/cfdcore/cuda/run.hpp`, `reductions.hpp`, `planted.hpp`<br>archive only (when, and the counts of tests) |
| 210 | from step 7's fourth pass, prompt 101: `cfdcore_cuda` adds the class step on the device | OBL-N03-6 (case VC-N03-6) (bit for bit, `_cfdcore.DeviceError`)<br>the code: `core/cuda/include/cfdcore/cuda/transport.hpp`; `core/include/cfdcore/scalar_cells.hpp`, `transport_cells.hpp`<br>archive only (when) |
| 210 | from step 7's fifth pass, prompt 102: `cfdcore_cuda` adds the march on the device | OBL-N03-6 (case VC-N03-6)<br>OBL-S06-5 `CFD_Requirements::OBL_S06_5` (case VC-S06-5) (the device's march in a cuda run)<br>the code: `core/cuda/include/cfdcore/cuda/march.hpp`, `core/include/cfdcore/march_cells.hpp`<br>archive only (when) |
| 210 | tests/test_core_parity.py (built, step 1); tests/test_core_march.py (step 3b) | VC-N03 `CFD_Verification::VC_N03_ParityAtTwoLevels` and the obligations' cases VC-N03-1 to VC-N03-6 (the parity modules, run on the machine of record and in CI's core job)<br>archive only (the step each was built in) |
| 210 | src/core_backend.py (since prompt 96 | `CFD_Architecture::CleanRoomSimulation::backendCallsTheCpuCore`, `backendCallsTheDevice` and the backend's dependencies on the reference's parts<br>generated view: `System-model/generated/DSM.md` |
| 210 | tests/decimal_inverse.py (step 4b's round 1: the referee of the pseudo-inverses) | OBL-N03-2 (case VC-N03-2: `tests/test_core_pressure.py`, which uses the referee)<br>the code: `tests/decimal_inverse.py` |
| 210 | src/core_backend.py (step 3b: `CoreMarch`, the march stepped through the core | OBL-S06-3 `CFD_Requirements::OBL_S06_3` (case VC-S06-3)<br>`CFD_Architecture::CleanRoomSimulation::marchRunsOnTheCore`<br>docstring: `src/core_backend.py`, the module's, `CoreMarch`, `CoreSolver`, `steady_solver` |
| 210 | src/core_backend.py (planned, step 6); each module's reference as ADR-017 C maps it | OBL-N03-2 (case VC-N03-2) (a change of a copied module's arithmetic is one the core follows)<br>generated view: `docs/ADR/INDEX.md` (ADR-017, section C)<br>archive only (the step that was planned) |
| 210 | The nanobind module's arrays (dtype, shape, C order) match what core_backend hands in | OBL-N03-1 (case VC-N03-1) (the arrays, double precision)<br>OBL-N03-2 (case VC-N03-2) (the reference's order)<br>OBL-N03-7 `CFD_Requirements::OBL_N03_7` (case VC-N03-7) (level 2) |
| 210 | The names of a budget's ten terms and of the breach's four attributes | OBL-N03-3 (case VC-N03-3) |
| 210 | The fields `set_interval` reads by name from a class's `ConcentrationFaces` | OBL-N03-3 (case VC-N03-3)<br>`CFD_Architecture::CleanRoomSimulation::backendReadsConcentrationFaces`, `layoutToCoreBackend` |
| 210 | The march's: the recovery state's six names and shapes | OBL-N03-3 (case VC-N03-3) (the names and shapes)<br>OBL-S06-3 (case VC-S06-3) (`CoreRun` is `CoreMarch` mixed into `_Run`) |
| 210 | From round 1 of step 3b `March2.restore`, `interval` and `march` read the step count | OBL-S06-4 (case VC-S06-4) |
| 210 | The momentum predictor's: the three entries of an edge's tangential condition | OBL-N03-4 (case VC-N03-4) (the entries and the edges' order)<br>OBL-N03-2 (case VC-N03-2) (a change of the arithmetic is one the core follows)<br>`CFD_Architecture::CleanRoomSimulation::backendReadsVelocityBoundary` |
| 210 | The pressure correction's: the edges' order of the outlets | OBL-N03-4 (case VC-N03-4); OBL-N03-3 (case VC-N03-3) (`PressureBreakdown`); OBL-N03-2 (case VC-N03-2)<br>`CFD_Architecture::CleanRoomSimulation::backendReadsPressureCorrector`, `backendReadsMultigridConstants` |
| 210 | The turbulence model's: the attributes read by name | OBL-N03-3 (case VC-N03-3); OBL-N03-4 (case VC-N03-4); OBL-N03-5 (case VC-N03-5) (NumPy's log and power loops); OBL-N03-2 (case VC-N03-2)<br>`CFD_Architecture::CleanRoomSimulation::backendReadsTheTurbulenceModel`, `coverageToCoreBackend` (the faces that admit air) |
| 210 | The outer iteration's: `tests/core_driver.CoreSolver` subclasses `StaggeredSolver` | OBL-S06-3 (case VC-S06-3) (`CoreSolver` is the backend's since prompt 96; the row's `tests/core_driver` is the name it had before)<br>OBL-N03-4 (case VC-N03-4) (the rule's tuple, `RATE_WINDOW`); OBL-N03-2 (case VC-N03-2)<br>`CFD_Architecture::CleanRoomSimulation::backendSolvesTheFlow`, `backendReadsTheStoppingRule` |
| 210 | From step 7's sixth pass, prompt 103: the pressure correction on the device | OBL-N03-6 (case VC-N03-6)<br>generated view: `docs/ADR/INDEX.md` (ADR-018 A, F, G and J)<br>the code: `core/cuda/include/cfdcore/cuda/pressure.hpp`<br>archive only (when, and what prompt 108 removed) |
| 210 | From step 7's seventh pass, prompt 104: the C library's `log`, `exp` and `pow` on the device | OBL-N03-5 (case VC-N03-5) (this machine's C library's bit for bit); OBL-N03-6 (case VC-N03-6) (the momentum predictor on the device)<br>the code: `core/cuda/include/cfdcore/cuda/elementary.hpp`, `momentum.hpp`, `core/cuda/third_party/optimized-routines/` (the routines' files and licence)<br>archive only (when) |
| 210 | From step 7's seventh pass, second half, prompt 105: the rest of the flow solve on the device | OBL-N03-6 (case VC-N03-6) (a change of the CPU core's arithmetic is one the device's transcription follows)<br>OBL-S06-5 (case VC-S06-5) (the stage list `("march", "flow")`, the flow state copied on the device)<br>the code: `core/cuda/include/cfdcore/cuda/turbulence.hpp`, `flow.hpp`, `run.hpp`<br>archive only (when) |
| 210 | From Phase 6's gate, prompt 108: the device form of the coarsest pseudo-inverse removed | `CFD_Architecture::DeviceCore` (its documentation: the coarsest level formed on the host by the CPU core's eigensolver)<br>OBL-N03-6 (case VC-N03-6) (every result's bits unchanged)<br>generated view: `docs/ADR/INDEX.md` (ADR-018 F)<br>archive only (what was removed, and when) |
| 212 | \| core_backend.py (Phase 6 step 6a, prompt 96, ADR-017 B and E; tests/core_driver.py and tests/core_mapping.py moved into it) | `CFD_Architecture::CoreBackend` (its documentation), `CFD_Architecture::CleanRoomSimulation::core_backend`<br>archive only (when it was built, and the test helpers it took in) |
| 212 | time_integration (`_run_state` builds `CoreRun` and `_Run._solve` builds its solver through `steady_solver` | `CFD_Architecture::CleanRoomSimulation::marchRunsOnTheCore` (its documentation: imports inside the call, no cycle of a module's load)<br>generated view: `System-model/generated/DSM.md`, `System-model/generated/COMPONENTS.md` (no cycle) |
| 212 | scripts/benchmark.py (`steady_solver`) | `CFD_Context` (the documentation named `tooling`: the harness is outside the system's boundary)<br>`CFD_Architecture::CoreBackend` (its documentation: the benchmark harness's factory) |
| 212 | scripts/run_scenario.py (prompt 107: `DEVICE_LOST_ERROR`, `PLACE_ATTR`, `device_error_number` and `inject_device_fault` | `CFD_Architecture::CleanRoomSimulation::runnerRunsOnTheCore`<br>OBL-S06-6 `CFD_Requirements::OBL_S06_6` (case VC-S06-6) (the resume after error 719)<br>OBL-S06-7 `CFD_Requirements::OBL_S06_7` (case VC-S06-7) (the child's session, `GRACE_SECONDS`, `PR_SET_PDEATHSIG`) |
| 212 | the parity modules tests/test_core_*.py and the probes of prompts 90 to 96 | VC-N03 and VC-S06 and the obligations' cases<br>the probes: their reports under `docs/reports/` (records) |
| 212 | `CoreRun` subclasses `_Run` and replaces `march` alone | OBL-S06-3 (case VC-S06-3)<br>`CFD_Architecture::CleanRoomSimulation::backendFeedsTheMonitor` (the monitor on the readings unless `monitor_reads_fields`) |
| 212 | `_cfdcore` is imported inside the functions that call it | OBL-S06-2 (case VC-S06-2)<br>docstring: `src/core_backend.py`, the module's, `require_core` |
| 212 | `DEVICE_STAGES` (`("march",)` since prompt 102 | OBL-S06-5 (case VC-S06-5)<br>docstring: `src/core_backend.py`, the module's, `device_stages`, `core_march`<br>archive only (the stage lists of prompts 102 and 103; `COARSEST_ON_HOST`, which prompt 108 removed) |
| 212 | `CoreSolver.device_flow` keeps a solve's device flow solve | OBL-S06-5 (case VC-S06-5) |
| 212 | `CoreMarch` hands `flush` each step's sweep counts and cap flags | OBL-S06-3 (case VC-S06-3) (the core's run writes what the reference's writes)<br>docstring: `src/core_backend.py`, `CoreMarch` |
| 212 | since prompt 107 a march call's rows are taken on their arrays | OBL-S06-5 (case VC-S06-5) (the writes on a thread of their own, the reads a frame needs before the next call)<br>`CFD_Architecture::CleanRoomSimulation::backendWritesRunFiles`, `backendFeedsTheMonitor` |
| 212 | a `_cfdcore.DeviceError` out of the march or a flow solve carries `place` | OBL-S06-5 (case VC-S06-5) (the place); OBL-S06-6 (case VC-S06-6) (the runner's test-only fault) |
| 212 | the binding imports nothing from `src`. The module imports nothing of `time_integration` (prompt 96b) | OBL-S06-2 (case VC-S06-2)<br>`CFD_Architecture::CleanRoomSimulation::backendSharesMarchRecords`, `CFD_Architecture::MarchRecords` |
| 212 | A change to `_Run.march`'s signature, to `solve_steady`'s set-up, checkpoints or log lines, or to a binding call | OBL-S06-3 (case VC-S06-3: `tests/test_core_backend.py`, a scenario on both backends) |

## 3.3 Cross-cutting concerns

| Lines | Opens | Destination |
|---|---|---|
| 218 | ### 3.3 Cross-Cutting Concerns | `CFD_Interfaces::FieldArray` (its documentation), as in the earlier ledgers |
| 220 | These concerns span multiple modules. | `CFD_Interfaces::FieldArray` (its documentation); the core and the scripts hold no item of their own: they read the items the reference's parts hand over |
| 222 | **Array conventions:** | the compiled core's binding: OBL-N03-1 `CFD_Requirements::OBL_N03_1` (case VC-N03-1); `CFD_Interfaces::FieldArray`, as in the earlier ledgers |
| 224 | **Unit system:** | `CFD_Interfaces::FieldArray::siUnits`; the core receives SI arrays and scalars and converts none (`CFD_Architecture::CompiledCore`, its documentation: it knows nothing of the configuration) |
| 226 | **Coordinate system:** | `CFD_Interfaces::FieldArray::coordinateSystem`; the visualisation: OBL-V01-2 `CFD_Requirements::OBL_V01_2` (case VC-V01-2) (the room at its true proportion, in the domain's coordinates) |

## 3.4 to 3.6 The generated regions

| Lines | Opens | Destination |
|---|---|---|
| 228 | ### 3.4 Components | generated view: `System-model/generated/COMPONENTS.md`, "Components" |
| 230 | Generated. The responsibility and serves columns are editorial | generated view: `System-model/generated/COMPONENTS.md`: the responsibility is the part's documentation in the model, which took what the annotation said and the documentation did not (the annotations section below); what a module serves is its part's satisfy links and its functions' (`System-model/generated/REQUIREMENTS.md`, `RTM.md`, `ALLOCATION.md`); a module with no part fails the structure check, as a module with no annotation failed the generator |
| 232, 267 | <!-- BEGIN GENERATED: components --> | no text (region markers) |
| 233 to 234 | \| Module \| Lines \| Responsibility \| Declares it serves \| | generated view: `System-model/generated/COMPONENTS.md` (Part, Module, Lines, Responsibility) |
| 235 to 263 | \| `src/boundary_concentration.py` \| 433 \| | generated view: `System-model/generated/COMPONENTS.md` (each part's row; a row per part, not per module, so the compiled core, the scripts and the decision page have rows too); each module's part: its slice's ledger and this one (`src/core_backend.py`, line 241: `CFD_Architecture::CoreBackend`) |
| 264 | Total 29 Python files, 27927 lines. | generated view: `System-model/generated/COMPONENTS.md` (the parts' total; the package's empty file counted in the fingerprint) |
| 266 | `Declares it serves` is an EDITORIAL CLAIM | the satisfy links, which the traceability check holds to parts and functions of the model: `System-model/generated/REQUIREMENTS.md`, `RTM.md` |
| 269 to 271 | ### 3.5 Runtime Edges | generated view: `System-model/generated/COMPONENTS.md`, "Runtime edges" (its opening sentence, word for word) |
| 273 to 280 | the runtime-edges region | generated view: `System-model/generated/COMPONENTS.md` (the same function, `gen_system_map.render_runtime_edges`) |
| 282 | ### 3.6 Source Fingerprint | generated view: `System-model/generated/COMPONENTS.md`, "Source fingerprint" |
| 284 to 289 | \| Property \| Value \| ... \| Scope \| `src/**/*.py` \| | generated view: `System-model/generated/COMPONENTS.md` (the scope widened to every file the components table counts, the package's empty file included) |
| 291 | This is what lets the document answer whether it is current | generated view: `System-model/generated/COMPONENTS.md` (`views --check` compares it byte for byte) |
| 293 | A disagreement means the source tree moved and this document did not. | generated view: `System-model/generated/COMPONENTS.md` (a change to any counted file fails `views --check` until the view is written again) |

## 4 opening and retired modules

| Lines | Opens | Destination |
|---|---|---|
| 298 | ## 4. Interface Contracts (Summary) | generated view: `System-model/generated/ICD.md` |
| 300 | Detailed interface contracts are in the development plan. | generated view: `System-model/generated/ICD.md` (the model's items, ports and interfaces) and the obligations of `System-model/generated/REQUIREMENTS.md`<br>`docs/REVIEW_POLICY.md`, "Architecture Compliance" (repointed in this slice) |
| 2335 | ### Retired modules | archive only |
| 2337 to 2348 | The collocated SIMPLE solver `src/solver_ns.py` (ADR-008) | archive only (what was retired, when, and the tag `collocated-final`)<br>generated view: `docs/ADR/INDEX.md` (ECR-001, ADR-008, ADR-010)<br>the code: `benchmarks/results.jsonl` (the 22 `collocated-jacobi` rows), `scripts/benchmark.py` (`run_case` refuses the label)<br>`IterationState`: `ledger_flow.md` (docstring: `src/stopping.py`) |

## 5 Scope Boundaries

| Lines | Opens | Destination |
|---|---|---|
| 2352 | ## 5. Scope Boundaries | `CFD_Context` (the documentation named `inScope` and the one named `outOfScope`) |
| 2354 | ### In Scope (v1) | `CFD_Context`, `inScope` |
| 2356 to 2368 | - 2D vertical cross-section domain | `CFD_Context`, `inScope` (each item, word for word) |
| 2370 | ### Out of Scope (v1) | `CFD_Context`, `outOfScope` |
| 2372 to 2381 | - 3D simulation (the core is written per direction | `CFD_Context`, `outOfScope` (each item, word for word) |
| 2383 | ### Scope Change Process | `docs/CHARTER.md` section 5 (a change to the scope is Alex's), as the design's section 4 says; `CFD_Context`, `outOfScope` (its last sentence points there) |
| 2385 to 2389 | Any change to scope boundaries during development must be: | `docs/CHARTER.md` section 5 (the decision is Alex's) and section 6 (a pass stops and reports a change of scope); item 1, the PR description: `CLAUDE.md`, "Pull Requests"; item 2, this document: the model, which the strategy chat changes (`docs/CHARTER.md` section 4); item 3: `docs/PROJECT_PLAN.md`; item 4, the cascade: generated view `System-model/generated/DSM.md` |

## 6 Architecture Decision Records

| Lines | Opens | Destination |
|---|---|---|
| 2393 | ## 6. Architecture Decision Records | generated view: `docs/ADR/INDEX.md` |
| 2395 | ADR-008 and ADR-010 to ADR-019 are files in `docs/ADR/` | generated view: `docs/ADR/INDEX.md` (every ADR and ECR file, written by `views` and compared by `views --check`) |
| 2397 to 2398 | \| ADR \| Decision \| Key Rationale \| | generated view: `docs/ADR/INDEX.md` (Record, Title, File) |
| 2399 to 2405 | \| ADR-001 \| Finite Volume discretization ... \| ADR-007 \| Ionizer modeling deferred | the files `docs/ADR/ADR-001-finite-volume.md` to `docs/ADR/ADR-007-ionizer-deferred.md`, one each: the row's decision and key rationale word for word, transcribed on 2026-12-18, the row having been the decision's only record (Alex, 2026-12-18); indexed by `docs/ADR/INDEX.md` |
| 2406, 2407 to 2416 | \| ADR-008 \| ... \| ADR-019 \| | each record's own file under `docs/ADR/`; generated view: `docs/ADR/INDEX.md`; the row's summary: archive only (the record is the file) |

## Document History

| Lines | Opens | Destination |
|---|---|---|
| 2420 to 2564 | ## Document History, \| Date \| Change \| Author \| and every row | archive only, as the design's section 4 says: the history stays with the archived copy |

## The annotations file

`docs/system_map_annotations.toml` held the two columns of 3.4 that could not be measured. It is
moved to `docs/archive/system_map_annotations_2026-12-18.toml`.

| Lines | Opens | Destination |
|---|---|---|
| 1 to 12 | # Editorial columns of the generated component register in docs/SYSTEM.md. | archive only (how the file was read) |
| each `responsibility` | the module's sentence | the part's documentation in `CFD_Architecture`, rendered as the responsibility in `System-model/generated/COMPONENTS.md`. Where the annotation said more than the documentation, the documentation took it, as one closing paragraph: ConcentrationBoundary, BoundaryRegistry, VelocityBoundary, VentBoundary, DecisionReference, DeviceLock, ObstacleForces, RunFile, MeshBuilder, MomentumPredictor, AlertMonitor, MultigridPreconditioner, SensorPlacement, PressureCorrection, ReleaseBatch, ScalarScheme, FlowSolver, TransportSolver, StoppingRule, March, TurbulenceModel. The others said nothing the documentation did not: ConfigurationLoader, PhysicalConstants, CoreBackend (written from it in this slice), MarchRecords, ParticlePhysics, ScenarioManager, FieldLayout |
| each `serves` | the requirements the module declares it serves | the satisfy links of the model (`System-model/generated/REQUIREMENTS.md`, `RTM.md`), a capability's through the functions the part is allocated to (`System-model/generated/ALLOCATION.md`) |

## The earlier ledgers' rows this slice completes

Each row an earlier ledger gave to the compiled core's slice, to slice 4, or to the scripts as
"not parts", with its destination now. "Ledger, line" names the earlier ledger and its row's
line in that ledger's numbering of SYSTEM.md.

| Ledger, line | Opens | Destination now |
|---|---|---|
| transport, 195 | \| boundary_concentration.py \| solver_transport; | the compiled core's binding: `CFD_Architecture::CleanRoomSimulation::backendReadsConcentrationFaces`; OBL-N03-3 `CFD_Requirements::OBL_N03_3` (case VC-N03-3) (the fields `set_interval` reads by name) |
| transport, 203 | \| solver_transport.py \| io_manager (MassBudget, DEPOSIT_SURFACES); | `CFD_Architecture::CleanRoomSimulation::backendMapsTheBudget`, `runnerReadsConservationBreaches`, `framesReadTheBudgets`; the scripts that remain tooling (the harness, the run comparison): `CFD_Context`, `tooling` |
| transport, 203 | DEPOSIT_SURFACES' names and order | OBL-N03-3 (case VC-N03-3) (the budget's ten terms by name, mapped in `DEPOSIT_SURFACES`' order) |
| transport, 206 | \| monitor.py \| time_integration (the march hook | `CFD_Architecture::CleanRoomSimulation::backendFeedsTheMonitor`, `runnerReadsAlerts`, `framesReadTheChannels` |
| transport, 208 | \| time_integration.py \| nothing in src/ imports it | `CFD_Architecture::CleanRoomSimulation::marchRunsOnTheCore`, `runnerRunsTheMarch`; the harness: `CFD_Context`, `tooling` |
| transport, 208 | run_scenario.py reads RunRecord's fields | `CFD_Architecture::CleanRoomSimulation::runnerRunsTheMarch` (its documentation) |
| transport, 208 | Since Phase 6 step 3b the compiled core's march | OBL-S06-3 `CFD_Requirements::OBL_S06_3` (case VC-S06-3) |
| transport, 208 | `CoreRun` is `core_backend.CoreMarch` mixed into `_Run` | OBL-S06-3 (case VC-S06-3) |
| transport, 208 | Since prompt 107 `CoreMarch` has its own `flush` | OBL-S06-3 (case VC-S06-3); OBL-S06-5 `CFD_Requirements::OBL_S06_5` (case VC-S06-5) (the writes on a thread of their own under cuda) |
| transport, 212 | \| io_manager.py \| time_integration (built at ADR-014 step 4); monitor | `CFD_Architecture::CleanRoomSimulation::backendWritesRunFiles`, `runnerReadsRunFiles`, `framesReadRunFiles` |
| transport, 212 | Since prompt 107: /config's `device_resumes` | OBL-S06-6 `CFD_Requirements::OBL_S06_6` (case VC-S06-6) (the resume record) |
| transport, 1961 | ### time_integration.py --> | `CFD_Architecture::CleanRoomSimulation::runnerRunsTheMarch`, `marchRunsOnTheCore`; the harness and the tests: `CFD_Context`, `tooling`, and the cases |
| transport, 2029 to 2036 | smallest_stable_dt(solver, faces, n_classes) | IntervalPlan is `src/march_records.py`'s, a part since prompt 118 (`CFD_Architecture::MarchRecords`); `CFD_Architecture::CleanRoomSimulation::backendSharesMarchRecords` |
| transport, 2037 to 2038 | MarchStep: step, t, dt, interval, fields (read-only) | `CFD_Architecture::MarchRecords`, `CFD_Architecture::CleanRoomSimulation::marchKeepsItsRecords`, `backendSharesMarchRecords` |
| transport, 2104 to 2114 | write_config(mapping, *, commit: str | OBL-S06-5 (case VC-S06-5) (the device's stages recorded in the run file) |
| transport, 2115 to 2120 | write_device_resumes(resumes) -> None | OBL-S06-6 (case VC-S06-6) |
| foundation, 191 | \| config.py \| boundary_concentration, boundary_registry, | `CFD_Architecture::CleanRoomSimulation::configToCoreBackend`, `configToRunner`, `configToPageData`, `configToFrames` (scripts/visual_frames.py's reading of the run file's recorded mapping) |
| foundation, 191 | solver.backend (prompt 96, ADR-017 E): `reference`, the default | OBL-S06-2 `CFD_Requirements::OBL_S06_2` (case VC-S06-2) (a compiled run refused where the core cannot be imported); OBL-S06-5 (case VC-S06-5) (cuda) |
| foundation, 193 | \| mesh.py \| boundary_staggered, momentum, pressure, | `CFD_Architecture::CleanRoomSimulation::gridToCoreBackend`, `gridToPageData`, `gridToFrames` |
| foundation, 194 | \| staggered.py \| solver_staggered, boundary_staggered, | `CFD_Architecture::CleanRoomSimulation::layoutToCoreBackend` (the compiled core's binding reads a drift's `u` and `v`); OBL-N03-3 (case VC-N03-3) |
| foundation, 419 to 421 | channel_classes(sizes) -> tuple[tuple[int, ...], ...] | `CFD_Architecture::CleanRoomSimulation::configToFrames` (the visualisation's channel from the run's configuration); OBL-V03-1 `CFD_Requirements::OBL_V03_1` (case VC-V03-1) |
| foundation, 580 | ### staggered.py --> boundary_concentration, boundary_staggered, | `CFD_Architecture::CleanRoomSimulation::layoutToCoreBackend`; the tests named: the cases |
| flow, 199 | \| momentum.py \| pressure, solver_staggered, scalar_scheme; core/ | OBL-N03-2 `CFD_Requirements::OBL_N03_2` (case VC-N03-2), OBL-N03-4 `CFD_Requirements::OBL_N03_4` (case VC-N03-4) |
| flow, 200 | \| turbulence.py \| solver_staggered (the coupled solve, ECR-002 step 6); core/ | OBL-N03-2 (case VC-N03-2), OBL-N03-3 (case VC-N03-3), OBL-N03-4 (case VC-N03-4), OBL-N03-5 `CFD_Requirements::OBL_N03_5` (case VC-N03-5); `CFD_Architecture::CleanRoomSimulation::backendReadsTheTurbulenceModel` |
| flow, 202 | \| pressure.py \| solver_staggered; core/ (`pressure`, step 4b | OBL-N03-2 (case VC-N03-2), OBL-N03-4 (case VC-N03-4); `CFD_Architecture::CleanRoomSimulation::backendReadsPressureCorrector`; the scripts named are tooling: `CFD_Context`, `tooling` |
| flow, 203 | \| multigrid.py \| pressure (multigrid_preconditioner); core/ | OBL-N03-2 (case VC-N03-2); `CFD_Architecture::CleanRoomSimulation::backendReadsMultigridConstants` |
| flow, 204 | \| solver_staggered.py \| face_velocities is the transport solver's input | `CFD_Architecture::CleanRoomSimulation::backendSolvesTheFlow`, `runnerReadsTransientFailures`; the scripts named are tooling: `CFD_Context`, `tooling` |
| flow, 204 | The harness records pressure_cap_hits in every row. converged and stop_reason | `CFD_Context`, `tooling` (the harness is outside the system's boundary; its rows are records, `benchmarks/results.jsonl`) |
| flow, 205 | \| stopping.py \| solver_staggered, scripts/stopping_probe.py | `CFD_Architecture::CleanRoomSimulation::backendReadsTheStoppingRule`; the scripts named are tooling: `CFD_Context`, `tooling` |
| flow, 205 | IterationState's fields, which the solver hands its on_iteration callback | `CFD_Context`, `tooling` (the harness's WorkCounter is the harness's) |
| flow, 205 | Since ECR-002 step 6 the version is the rule's | OBL-N03-4 (case VC-N03-4) (the core records the rule's version as the reference does); the harness: `CFD_Context`, `tooling` |
| flow, 811 | ### pressure.py --> solver_staggered; scripts/benchmark.py and tests/test_constancy.py | `CFD_Architecture::CleanRoomSimulation::backendReadsPressureCorrector`; the scripts named are tooling: `CFD_Context`, `tooling` |
| flow, 951 | ### solver_staggered.py --> tests/test_constancy.py, tests/test_conservation.py | `CFD_Architecture::CleanRoomSimulation::backendSolvesTheFlow`, `runnerReadsTransientFailures`; the scripts named are tooling: `CFD_Context`, `tooling` |
| flow, 1099 to 1106 | TransientStep(step, t, scheme, outer, residual_history, worst_imbalance, | `CFD_Context`, `tooling` (the harness's work count) |
| flow, 1130 | ### stopping.py --> solver_staggered; scripts/benchmark.py, scripts/self_convergence.py | `CFD_Context`, `tooling` |
| operate, 208 | \| scenarios.py \| time_integration (built at ADR-014 step 4); scripts/visual_frames.py | `CFD_Architecture::CleanRoomSimulation::framesReadTheTimeline`, `backendRunsTheScenario`; OBL-V01-2 `CFD_Requirements::OBL_V01_2` (case VC-V01-2) (the flow state in force at a time) |
| operate, 213 | \| device_lock.py (prompt 107; `inherited_fd` since prompt 107b) \| scripts/run_scenario.py | `CFD_Architecture::CleanRoomSimulation::runnerHoldsTheDevice`; the validation harness: `CFD_Context`, `tooling` |
| operate, 213 | A change to the lock's file, its variables or `inherited_fd`'s rules | `CFD_Architecture::CleanRoomSimulation::runnerHoldsTheDevice` (its documentation); OBL-S06-1 `CFD_Requirements::OBL_S06_1` (case VC-S06-1), derived from REQ-S06 now |
| operate, 214 | \| placement.py \| docs/reports/probe76/tables76.py (ADR-015 step 5); scripts/visual_frames.py | `CFD_Architecture::CleanRoomSimulation::framesReadTheLatency`, `pageDataReadsTheCandidates`; the reports' scripts and the run comparison: `CFD_Context`, `tooling` |
| operate (transport, 206) | \| monitor.py \| time_integration (the march hook | `CFD_Architecture::CleanRoomSimulation::backendFeedsTheMonitor` |
| operate (transport, 208) | \| time_integration.py \| nothing in src/ imports it | `CFD_Architecture::CleanRoomSimulation::marchRunsOnTheCore` |
| operate (flow, 216) | ObstacleForces' signs (+x downstream, +y up) and the coefficients' 0.5 rho U^2 D | the harness rows: `CFD_Context`, `tooling` (`scripts/benchmark.py` is outside the system's boundary) |
