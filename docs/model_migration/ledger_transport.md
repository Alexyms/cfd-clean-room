# Migration ledger: the transport march

ADR-019 G asks each slice of the system model for a ledger: every paragraph and table row of the
`docs/SYSTEM.md` text the slice covers, each with where it went. This is the pilot slice's
(ADR-019 F, prompt 111). It covers section 2.2's rows with REQ-A06 and REQ-N01, section 3.2's rows
for the slice's seven modules, section 3.3, and section 4's blocks for those modules.

**How to read it.** Line numbers are those of `docs/SYSTEM.md` at commit d5b07f3, the first commit
of this branch; nothing in the covered text has moved since. A row is one unit of that text: a
register row, a clause of a cascade row, a prose paragraph or part of one, or one or more entries
of a contract's code block. "Opens" quotes the words the unit starts with, so a reader can find
it; a long row or paragraph appears several times, once per clause, with the same lines.

**Destinations.**

- A model element is named by its qualified name. An obligation is named with its identifier and
  the verification case that pins it.
- `docstring:` names the module and the docstrings that say it. Where this slice added the words,
  the row says so; the list is at the end.
- `the code:` names a definition (a name, a constant, a signature). ADR-019 B leaves what a
  function is called, its arguments and how it does its work in the code.
- `generated view:` is text the tool now derives from the model and the source, in place of a
  hand-kept list.
- `archive only` is used for the history of where and when a thing was built, and for nothing
  else.
- A later slice is named where the text is about a part of a module the pilot does not model
  (tier 2, the flow states, the alert rules, the compiled core). Such text has a destination
  today, a docstring or the code, and the slice named will give it its model element.

The text of the slice does not leave `docs/SYSTEM.md` in this branch: it leaves once Alex accepts
the pilot.


## 2 Requirements

| Lines | Opens | Destination |
|---|---|---|
| 57 | \| REQ-T01 \| | REQ-T01 `CFD_Requirements::REQ_T01`: the statement is its documentation, the rationale with its dated history the documentation named `rationale`, the Verified By cell the documentation named `verifiedBy`, the status `ReqMeta`; satisfied by scalar_scheme, solver_transport; verified by VAL-003, VAL-004, VC-T13 |
| 58 | \| REQ-T02 \| | REQ-T02 `CFD_Requirements::REQ_T02`: the statement is its documentation, the rationale with its dated history the documentation named `rationale`, the Verified By cell the documentation named `verifiedBy`, the status `ReqMeta`; satisfied by particles, solver_transport; verified by VC-T02 |
| 59 | \| REQ-T03 \| | REQ-T03 `CFD_Requirements::REQ_T03`: the statement is its documentation, the rationale with its dated history the documentation named `rationale`, the Verified By cell the documentation named `verifiedBy`, the status `ReqMeta`; satisfied by particles, solver_transport; verified by VAL-005, VAL-014, VC-T03-1 |
| 60 | \| REQ-T04 \| | REQ-T04 `CFD_Requirements::REQ_T04`: the statement is its documentation, the rationale with its dated history the documentation named `rationale`, the Verified By cell the documentation named `verifiedBy`, the status `ReqMeta`; satisfied by particles, solver_transport; verified by VAL-003, VAL-006 |
| 61 | \| REQ-T05 \| | REQ-T05 `CFD_Requirements::REQ_T05`: the statement is its documentation, the rationale with its dated history the documentation named `rationale`, the Verified By cell the documentation named `verifiedBy`, the status `ReqMeta`; satisfied by scalar_scheme, solver_transport, time_integration; verified by VAL-007, VC-T05 |
| 62 | \| REQ-T06 \| | REQ-T06 `CFD_Requirements::REQ_T06`: the statement is its documentation, the rationale with its dated history the documentation named `rationale`, the Verified By cell the documentation named `verifiedBy`, the status `ReqMeta`; satisfied by solver_transport; verified by VC-T06, VC-T06-I |
| 63 | \| REQ-T07 \| | REQ-T07 `CFD_Requirements::REQ_T07`: the statement is its documentation, the rationale with its dated history the documentation named `rationale`, the Verified By cell the documentation named `verifiedBy`, the status `ReqMeta`; satisfied by scalar_scheme, solver_transport; verified by VAL-003 |
| 64 | \| REQ-T08 \| | REQ-T08 `CFD_Requirements::REQ_T08`: the statement is its documentation, the rationale with its dated history the documentation named `rationale`, the Verified By cell the documentation named `verifiedBy`, the status `ReqMeta`; satisfied by scalar_scheme, solver_transport; verified by VAL-004 |
| 65 | \| REQ-T09 \| | REQ-T09 `CFD_Requirements::REQ_T09`: the statement is its documentation, the rationale with its dated history the documentation named `rationale`, the Verified By cell the documentation named `verifiedBy`, the status `ReqMeta`; satisfied by boundary_concentration, particles; verified by VAL-010 |
| 66 | \| REQ-T10 \| | REQ-T10 `CFD_Requirements::REQ_T10`: the statement is its documentation, the rationale with its dated history the documentation named `rationale`, the Verified By cell the documentation named `verifiedBy`, the status `ReqMeta`; satisfied by boundary_concentration, particles; verified by VAL-011 |
| 67 | \| REQ-T11 \| | REQ-T11 `CFD_Requirements::REQ_T11`: the statement is its documentation, the rationale with its dated history the documentation named `rationale`, the Verified By cell the documentation named `verifiedBy`, the status `ReqMeta`; satisfied by solver_transport; verified by VAL-012 |
| 68 | \| REQ-T12 \| | REQ-T12 `CFD_Requirements::REQ_T12`: the statement is its documentation, the rationale with its dated history the documentation named `rationale`, the Verified By cell the documentation named `verifiedBy`, the status `ReqMeta`; satisfied by scalar_scheme, solver_transport; verified by VAL-004, VAL-013, VAL-014, VC-T12-2 |
| 69 | \| REQ-T13 \| | REQ-T13 `CFD_Requirements::REQ_T13`: the statement is its documentation, the rationale with its dated history the documentation named `rationale`, the Verified By cell the documentation named `verifiedBy`, the status `ReqMeta`; satisfied by solver_transport; verified by VAL-007, VAL-012, VAL-013, VC-T13 |
| 70 | \| REQ-T14 \| | REQ-T14 `CFD_Requirements::REQ_T14`: the statement is its documentation, the rationale with its dated history the documentation named `rationale`, the Verified By cell the documentation named `verifiedBy`, the status `ReqMeta`; satisfied by solver_transport; verified by VAL-024, VAL-024-R |
| 90 | \| REQ-A06 \| | REQ-A06 `CFD_Requirements::REQ_A06`: the statement is its documentation, the rationale with its dated history the documentation named `rationale`, the Verified By cell the documentation named `verifiedBy`, the status `ReqMeta`; satisfied by monitor; verified by VAL-009, VC-A06-I |
| 105 | \| REQ-N01 \| | REQ-N01 `CFD_Requirements::REQ_N01`: the statement is its documentation, the rationale with its dated history the documentation named `rationale`, the Verified By cell the documentation named `verifiedBy`, the status `ReqMeta`; satisfied by solver_transport, time_integration; verified by VC-N01 |

## 3.2 Cascade rules

| Lines | Opens | Destination |
|---|---|---|
| 195 | \| boundary_concentration.py \| solver_transport; | generated view: `System-model/generated/DSM.md` (cascade and import tables), from `CFD_Architecture::CleanRoomSimulation::conditionsToTransport` and `CFD_Architecture::CleanRoomSimulation::scenariosBuildConcentrationBoundary`; the compiled core's binding: the compiled core's slice (ADR-019 G); until it lands docs/SYSTEM.md keeps the text |
| 195 | ConcentrationFaces array names, shapes and dtypes | `CFD_Interfaces::ConcentrationFaces` (its members and their array items, `CFD_Interfaces::ConcentrationFaces::readOnly`)<br>OBL-T01-5 `CFD_Requirements::OBL_T01_5` (case VC-T01-5) |
| 195 | the surface codes SURFACE_NONE 0 | `CFD_Interfaces::ConcentrationFaces::surfaceCodes`<br>OBL-T09-1 `CFD_Requirements::OBL_T09_1` (case VC-T09-1) |
| 195 | the settling_v mask (there is no settling_u | `CFD_Interfaces::ConcentrationFaces::settlingBetweenAirCells`<br>OBL-T03-2 `CFD_Requirements::OBL_T03_2` (case VC-T03-2) |
| 195 | the derivation of each condition from the registry's velocity type | OBL-S12.1-1 `CFD_Requirements::OBL_S12_1_1` (case VC-S12.1-1)<br>OBL-T10-1 `CFD_Requirements::OBL_T10_1` (case VC-T10-1)<br>OBL-T09-1 `CFD_Requirements::OBL_T09_1` (case VC-T09-1)<br>docstring: `src/boundary_concentration.py`, the module's |
| 198 | \| scalar_scheme.py \| solver_transport, turbulence; | generated view: `System-model/generated/DSM.md` (cascade and import tables), from `CFD_Architecture::CleanRoomSimulation::schemeToTransport`; turbulence is a pending module; the gate tests that plant their control on the face value: VAL-004 `CFD_Verification::VAL004_PulseAdvection`, VAL-013 `CFD_Verification::VAL013_SmithHutton` |
| 198 | The transport gate's bits: implicit_step sums the diagonal | docstring: `src/scalar_scheme.py`, `implicit_step`, `_neighbour_sum` (the fixed order of the sums)<br>docstring: `src/solver_transport.py`, `TransportSolver._implicit_step` (the caller forms the conductances)<br>its parent REQ-S16 is pending: OBL-S16-1 `CFD_Requirements::OBL_S16_1` (case VC-S16-1) |
| 198 | limited_face_values' clamp and its c_c guard | OBL-T12-1 `CFD_Requirements::OBL_T12_1` (case VC-T12-1)<br>`CFD_Interfaces::AdvectiveFlux::boundedFaceValue` |
| 198 | advective_flux's boundary nodes | OBL-T01-3 `CFD_Requirements::OBL_T01_3` (case VC-T01-3)<br>`CFD_Interfaces::AdvectiveFlux::boundaryFaceValue` |
| 198 | implicit_step's non-negative result for non-negative input | OBL-T12-2 `CFD_Requirements::OBL_T12_2` (case VC-T12-2)<br>`CFD_Interfaces::ImplicitResult::keepsTheSign` |
| 198 | its held mask (None the unheld path | OBL-S15-1 `CFD_Requirements::OBL_S15_1` (case VC-S15-1) |
| 198 | implicit_step's leftover_bound (ADR-016) | OBL-T05-4 `CFD_Requirements::OBL_T05_4` (case VC-T05-4)<br>`CFD_Interfaces::ImplicitResult::convergedMeansTheWholeStop`<br>docstring: `src/scalar_scheme.py`, `implicit_step` |
| 198 | ImplicitResult.leftover, which the transport solver books | `CFD_Interfaces::ImplicitResult::leftoverIsTheResidualSum`<br>OBL-T05-1 `CFD_Requirements::OBL_T05_1` (case VC-T05-1)<br>OBL-T05-4 `CFD_Requirements::OBL_T05_4` (case VC-T05-4) |
| 198 | The method each caller names (prompt 51) | OBL-T12-2 `CFD_Requirements::OBL_T12_2` (case VC-T12-2)<br>OBL-S15-1 `CFD_Requirements::OBL_S15_1` (case VC-S15-1)<br>docstring: `src/scalar_scheme.py`, the module's |
| 198 | ImplicitResult's field names | `CFD_Interfaces::ImplicitResult`<br>docstring: `src/scalar_scheme.py`, `ImplicitResult` |
| 203 | \| solver_transport.py \| io_manager (MassBudget, DEPOSIT_SURFACES); | generated view: `System-model/generated/DSM.md` (cascade and import tables), from `CFD_Architecture::CleanRoomSimulation::budgetToRunFile` and `CFD_Architecture::CleanRoomSimulation::transportToMarch`; scripts, tests and validation/ are not parts of the system; src/core_backend.py is a pending module |
| 203 | solve_timestep takes FaceVelocities, not cell means | `CFD_Interfaces::TransportStepPort`<br>`CFD_Interfaces::FaceVelocities`<br>`CFD_Interfaces::SourceRate`<br>`CFD_Interfaces::EddyViscosity`<br>REQ-T13 `CFD_Requirements::REQ_T13` with VC-T13 `CFD_Verification::VC_T13_TurbulentDiffusivity` (the face rule)<br>OBL-S16-1 `CFD_Requirements::OBL_S16_1` (case VC-S16-1) (None the laminar path) |
| 203 | and returns a new [ny, nx] float64 contiguous field | OBL-T01-1 `CFD_Requirements::OBL_T01_1` (case VC-T01-1)<br>`CFD_Interfaces::ClassField::zeroInSolid` |
| 203 | stable_dt's definition, the sum of the two directional rates | `CFD_Interfaces::StableStep`<br>REQ-N01 `CFD_Requirements::REQ_N01` with VC-N01 `CFD_Verification::VC_N01_StableStep` |
| 203 | v_ext a FaceVelocities-shaped per-class drift | `CFD_Interfaces::FaceDrift`<br>REQ-T06 `CFD_Requirements::REQ_T06` with VC-T06 `CFD_Verification::VC_T06_ExternalDrift` |
| 203 | MassBudget field names (initial, inflow, outflow | `CFD_Interfaces::MassBudget`<br>`CFD_Interfaces::MassBudget::writtenByTheSolverOnly`<br>OBL-T05-5 `CFD_Requirements::OBL_T05_5` (case VC-T05-5) |
| 203 | ConservationBreachError, a RuntimeError the runner maps to exit 1 | OBL-T05-3 `CFD_Requirements::OBL_T05_3` (case VC-T05-3) |
| 203 | solve_timestep step by step and restore_budgets whole from a checkpoint | OBL-T05-5 `CFD_Requirements::OBL_T05_5` (case VC-T05-5)<br>REQ-T19 `CFD_Requirements::REQ_T19` (case VC-D14-5) |
| 203 | FieldHistory's record signature and npz keys | OBL-V01-1 `CFD_Requirements::OBL_V01_1` (case VC-V01-1)<br>docstring: `src/solver_transport.py`, `FieldHistory.save` |
| 203 | The solver reads settling_velocity and diffusion_coeff of physics | OBL-T01-4 `CFD_Requirements::OBL_T01_4` (case VC-T01-4) |
| 203 | The vents (ADR-014 J, step 0b) | REQ-T15 `CFD_Requirements::REQ_T15` (case VC-D14-1) |
| 203 | DEPOSIT_SURFACES' names and order | docstring: `src/solver_transport.py`, the module's (added in this slice)<br>`CFD_Interfaces::BudgetRows`<br>the core's copy and its parity pin: the compiled core's slice (ADR-019 G); until it lands docs/SYSTEM.md keeps the text |
| 204 | \| particles.py \| boundary_concentration, scenarios, solver_transport \| | generated view: `System-model/generated/DSM.md` (cascade and import tables), from `CFD_Architecture::CleanRoomSimulation::propertiesToBoundary`, `CFD_Architecture::CleanRoomSimulation::propertiesToTransport`, `CFD_Architecture::CleanRoomSimulation::scenariosReadParticlePhysics` and `CFD_Architecture::CleanRoomSimulation::marchBuildsParticlePhysics`. The hand-kept list omits two importers the source has, time_integration and core_backend; the generated tables carry them |
| 204 | Settling velocity, diffusion coefficient and deposition velocity interface unchanged | `CFD_Interfaces::ParticleProperties`<br>`CFD_Interfaces::ParticleProperties::settlingPositiveDownward`<br>`CFD_Interfaces::ParticleProperties::depositionNonNegative`<br>OBL-T09-2 `CFD_Requirements::OBL_T09_2` (case VC-T09-2) |
| 206 | \| monitor.py \| time_integration (the march hook | generated view: `System-model/generated/DSM.md` (cascade and import tables), from `CFD_Architecture::CleanRoomSimulation::fieldsToMonitor`, `CFD_Architecture::CleanRoomSimulation::monitorToMarch` and `CFD_Architecture::CleanRoomSimulation::arrivalToRunFile`; placement, core_backend and march_records are pending modules; scripts and tests are not parts |
| 206 | Update and query interfaces unchanged: the at-or-above opening | OBL-A01-1 `CFD_Requirements::OBL_A01_1` (case VC-A01-1) |
| 206 | the state's names (distinct from the recovery tracker's | REQ-A08 `CFD_Requirements::REQ_A08` (case VC-D15-1)<br>docstring: `src/monitor.py`, `AlertMonitor.state`, `AlertMonitor.restore` |
| 206 | sensor_cells' face rule | OBL-A02-1 `CFD_Requirements::OBL_A02_1` (case VC-A02-1) |
| 206 | Since step 3: `latencies` and `ArrivalTracker` keep one rule | OBL-A04-1 `CFD_Requirements::OBL_A04_1` (case VC-A04-1) |
| 206 | `contaminating_events` is the one list | OBL-A04-2 `CFD_Requirements::OBL_A04_2` (case VC-A04-2) |
| 206 | ArrivalRecord comes from io_manager | `CFD_Architecture::CleanRoomSimulation::arrivalToRunFile`<br>`CFD_Interfaces::ArrivalRecord` |
| 206 | Since prompt 81 the alerts open and close on the channels' sums | OBL-A03-1 `CFD_Requirements::OBL_A03_1` (case VC-A03-1)<br>OBL-A03-2 `CFD_Requirements::OBL_A03_2` (case VC-A03-2)<br>docstring: `src/monitor.py`, `Alert`, `AlertMonitor` |
| 206 | Since prompt 107 `update_from_chunk` | OBL-A01-2 `CFD_Requirements::OBL_A01_2` (case VC-A01-2) |
| 208 | \| time_integration.py \| nothing in src/ imports it | generated view: `System-model/generated/DSM.md` (cascade and import tables) (no import of it appears); its use of src/core_backend.py and src/march_records.py: the compiled core's slice (ADR-019 G); until it lands docs/SYSTEM.md keeps the text<br>docstring: `src/time_integration.py`, `CoreRun`, `RunRecord` |
| 208 | Timestep sequence and output trigger logic unchanged: one step for every class | OBL-N01-1 `CFD_Requirements::OBL_N01_1` (case VC-N01-1)<br>REQ-T16 `CFD_Requirements::REQ_T16` (case VC-D14-2) |
| 208 | frames at step 0, every output_interval and the last step | REQ-T18 `CFD_Requirements::REQ_T18` (case VC-D14-4)<br>`CFD_Interfaces::TransportFrames::frameCadence`<br>`CFD_Interfaces::SensorReadings::everyStep`<br>REQ-T19 `CFD_Requirements::REQ_T19` (case VC-D14-5) |
| 208 | the recovery outputs (ADR-014 C) as RecoveryRecord defines them | REQ-T23 `CFD_Requirements::REQ_T23` (case VC-D14-9) |
| 208 | run_scenario.py reads RunRecord's fields | docstring: `src/time_integration.py`, `RunRecord`<br>scripts are not parts of the system |
| 208 | Since step 6b: run dispatches on config.transient to tier 2 | docstring: `src/time_integration.py`, the module's, `run`, `_run_transient`<br>the scenarios slice (ADR-019 G) |
| 208 | Since ADR-015 step 4: FLOW_FREE_SECTIONS includes `placement` | docstring: `src/time_integration.py`, `flow_inputs`<br>the scenarios slice (ADR-019 G) |
| 208 | Since Phase 6 step 3b the compiled core's march | docstring: `src/time_integration.py`, `_Run.march` (the order of a step's work, added in this slice)<br>the compiled core's slice (ADR-019 G); until it lands docs/SYSTEM.md keeps the text |
| 208 | `CoreRun` is `core_backend.CoreMarch` mixed into `_Run` | docstring: `src/time_integration.py`, `CoreRun`, `_Run`<br>the compiled core's slice (ADR-019 G); until it lands docs/SYSTEM.md keeps the text |
| 208 | Since prompt 107 `CoreMarch` has its own `flush` | docstring: `src/time_integration.py`, `_Run.flush`, `_Run.write_alert_table`<br>the compiled core's slice (ADR-019 G); until it lands docs/SYSTEM.md keeps the text |
| 212 | \| io_manager.py \| time_integration (built at ADR-014 step 4); monitor | generated view: `System-model/generated/DSM.md` (cascade and import tables), from `CFD_Architecture::CleanRoomSimulation::marchToRunFile`, `CFD_Architecture::CleanRoomSimulation::arrivalToRunFile` and `CFD_Architecture::CleanRoomSimulation::budgetToRunFile`; placement is a pending module; scripts and tests are not parts |
| 212 | The run file's groups and dataset names (ADR-014 D) unchanged | `CFD_Interfaces::TransportFrames`<br>`CFD_Interfaces::TransportFrames::readBackBitwise`<br>`CFD_Interfaces::SensorReadings`<br>`CFD_Interfaces::SweepCounts`<br>`CFD_Interfaces::AlertTable`<br>`CFD_Interfaces::ArrivalRecord`<br>`CFD_Interfaces::MarchCheckpoint`<br>docstring: `src/io_manager.py`, the module's |
| 212 | (three breaks: ADR-015 step 2 | REQ-A08 `CFD_Requirements::REQ_A08` (case VC-D15-1)<br>OBL-A04-3 `CFD_Requirements::OBL_A04_3` (case VC-A04-3)<br>OBL-A03-2 `CFD_Requirements::OBL_A03_2` (case VC-A03-2)<br>docstring: `src/time_integration.py`, `run` (Raises) |
| 212 | /transport/ keeps FieldHistory's keys | OBL-V01-1 `CFD_Requirements::OBL_V01_1` (case VC-V01-1) |
| 212 | the checkpoint file's /steady_checkpoint/ holds every field of SteadyCheckpoint | `CFD_Interfaces::MarchCheckpoint::restartsBitwise`<br>REQ-T19 `CFD_Requirements::REQ_T19` (case VC-D14-5)<br>the steady checkpoint: `CFD_Architecture::CleanRoomSimulation::flowToRunFile` (a dependency, runFileStoresFlowStates, until the flow solver's slice made it an interface, prompt 117)<br>docstring: `src/io_manager.py`, `RunFile.write_steady_checkpoint` |
| 212 | the checkpoint file is replaced whole by os.replace | REQ-T20 `CFD_Requirements::REQ_T20` (case VC-D14-6)<br>`CFD_Interfaces::MarchCheckpoint::replacedWhole` |
| 212 | RESTART_EXCLUDED_KEYS is the one list of keys a restart may change | REQ-T21 `CFD_Requirements::REQ_T21` (case VC-D14-7) |
| 212 | It reads MassBudget's fields by name (BUDGET_TERMS) | OBL-T05-7 `CFD_Requirements::OBL_T05_7` (case VC-T05-7)<br>`CFD_Interfaces::BudgetRows` |
| 212 | Since step 6b: /transient/ | docstring: `src/io_manager.py`, the module's, `RunFile.write_transient_frame`, `RunFile.write_step_series`, `RunFile.write_transient_checkpoint`, `RunFile.discard_after`<br>the scenarios slice (ADR-019 G) |
| 212 | Since the step 3 fix pass (prompt 74b): `real_number` | docstring: `src/io_manager.py`, `real_number`, `checked_thresholds`, `checked_onsets`<br>OBL-A04-1 `CFD_Requirements::OBL_A04_1` (case VC-A04-1) |
| 212 | Since prompt 75b: RESTART_EXCLUDED_SECTIONS | REQ-T21 `CFD_Requirements::REQ_T21` (case VC-D14-7) |
| 212 | Since prompt 107: /config's `device_resumes` | docstring: `src/io_manager.py`, `RunFile.write_device_resumes`, `RunFile.read_device_resumes`<br>the compiled core's slice (ADR-019 G); until it lands docs/SYSTEM.md keeps the text |

## 3.3 Cross-cutting concerns

| Lines | Opens | Destination |
|---|---|---|
| 217 | These concerns span multiple modules. | `CFD_Interfaces::FieldArray` (its documentation: every array item specializes it) |
| 219 | **Array conventions:** | `CFD_Interfaces::CellField` (shape [ny, nx] and float64, bound) and `CFD_Interfaces::FieldArray` (the layout, bound: the kernel refuses a specialization that states another) |
| 221 | **Unit system:** | `CFD_Interfaces::FieldArray::siUnits`, and the tool's own rule that every array item's unit is built from the SI library (`scripts/sysml_tool.py`, `check_model_rules`) |
| 223 | **Coordinate system:** | `CFD_Interfaces::FieldArray::coordinateSystem` |

## 4 particles.py

| Lines | Opens | Destination |
|---|---|---|
| 1198 | ### particles.py --> | generated view: `System-model/generated/DSM.md` (cascade and import tables), from `CFD_Architecture::CleanRoomSimulation::propertiesToBoundary`, `CFD_Architecture::CleanRoomSimulation::propertiesToTransport`, `CFD_Architecture::CleanRoomSimulation::scenariosReadParticlePhysics` and `CFD_Architecture::CleanRoomSimulation::marchBuildsParticlePhysics` |
| 1201 to 1207 | ParticlePhysics: | `CFD_Architecture::ParticlePhysics`<br>`CFD_Interfaces::ParticleProperties`<br>docstring: `src/particles.py`, `ParticlePhysics`, `ParticlePhysics.settling_velocity`, `ParticlePhysics.diffusion_coeff`, `ParticlePhysics.cunningham_correction`, `ParticlePhysics.deposition_velocity`, `ParticlePhysics.hepa_efficiency` |
| 1208 to 1209 | # every method: TypeError for a bool | docstring: `src/particles.py`, `ParticlePhysics` (added in this slice) |

## 4 boundary_concentration.py

| Lines | Opens | Destination |
|---|---|---|
| 1212 | ### boundary_concentration.py --> | generated view: `System-model/generated/DSM.md` (cascade and import tables), from `CFD_Architecture::CleanRoomSimulation::conditionsToTransport` and `CFD_Architecture::CleanRoomSimulation::scenariosBuildConcentrationBoundary` |
| 1214 to 1217 | The registry's second reader (REQ-S12.1 | OBL-S12.1-1 `CFD_Requirements::OBL_S12_1_1` (case VC-S12.1-1)<br>docstring: `src/boundary_concentration.py`, the module's |
| 1217 to 1220 | with the optional segment keys | docstring: `src/boundary_concentration.py`, the module's<br>OBL-T10-1 `CFD_Requirements::OBL_T10_1` (case VC-T10-1)<br>OBL-T09-1 `CFD_Requirements::OBL_T09_1` (case VC-T09-1) |
| 1220 to 1221 | Faces between a non-SOLID and a SOLID cell are walls | OBL-T09-1 `CFD_Requirements::OBL_T09_1` (case VC-T09-1) |
| 1221 to 1222 | Reads no concentration field and | `CFD_Architecture::ConcentrationBoundary` (its documentation)<br>`CFD_Interfaces::ConcentrationFaces` (its documentation)<br>docstring: `src/boundary_concentration.py`, the module's |
| 1225 to 1227 | SURFACE_NONE = 0 | `CFD_Interfaces::ConcentrationFaces::surfaceCodes`<br>OBL-T09-1 `CFD_Requirements::OBL_T09_1` (case VC-T09-1)<br>the code: `src/boundary_concentration.py`, `SURFACE_CODES`, `EDGE_SURFACES`, and its module docstring |
| 1228 to 1236 | ConcentrationFaces: | `CFD_Interfaces::ConcentrationFaces` (members, their array items and constraints)<br>`CFD_Interfaces::UFaceConcentration`<br>`CFD_Interfaces::VFaceConcentration`<br>`CFD_Interfaces::UFaceSpeed`<br>`CFD_Interfaces::VFaceSpeed`<br>`CFD_Interfaces::UFaceCode`<br>`CFD_Interfaces::VFaceCode`<br>`CFD_Interfaces::VFaceMask`<br>`CFD_Interfaces::UFaceMask`<br>docstring: `src/boundary_concentration.py`, `ConcentrationFaces` (frozen and compared by identity, added in this slice)<br>OBL-T01-5 `CFD_Requirements::OBL_T01_5` (case VC-T01-5)<br>OBL-T03-2 `CFD_Requirements::OBL_T03_2` (case VC-T03-2) |
| 1237 to 1239 | Recirculation: | `CFD_Interfaces::Recirculation`<br>`CFD_Interfaces::Recirculation::passedIsAFraction`<br>docstring: `src/boundary_concentration.py`, `Recirculation` (frozen and compared by identity, added in this slice)<br>REQ-T15 `CFD_Requirements::REQ_T15` (case VC-D14-1) |
| 1240 to 1242 | ConcentrationBoundary: | docstring: `src/boundary_concentration.py`, `ConcentrationBoundary` |
| 1243 to 1244 | faces_for(size_class) -> ConcentrationFaces | docstring: `src/boundary_concentration.py`, `ConcentrationBoundary.faces_for` |
| 1245 to 1248 | inlet (nonzero normal velocity) | OBL-T10-1 `CFD_Requirements::OBL_T10_1` (case VC-T10-1)<br>docstring: `src/boundary_concentration.py`, the module's |
| 1249 to 1250 | wall: deposition_velocity(k, surface) | OBL-T09-1 `CFD_Requirements::OBL_T09_1` (case VC-T09-1) |
| 1251 to 1253 | vents (from boundary_vents.vent_runs) | REQ-T15 `CFD_Requirements::REQ_T15` (case VC-D14-1)<br>docstring: `src/boundary_concentration.py`, the module's (a recirculating discharge's zero inflow, added in this slice) |

## 4 scalar_scheme.py

| Lines | Opens | Destination |
|---|---|---|
| 1256 | ### scalar_scheme.py --> | generated view: `System-model/generated/DSM.md` (cascade and import tables), from `CFD_Architecture::CleanRoomSimulation::schemeToTransport`; turbulence is a pending module |
| 1258 to 1263 | Built (prompt 35, ECR-002 step 1) | archive only (when and where it was built): ADR-012's planned-against-built table and results/builder35/; the text itself is docs/SYSTEM.md at d5b07f3 until the document is archived<br>docstring: `src/scalar_scheme.py`, the module's (why it lives here) |
| 1263 to 1266 | The implicit solve gained what turbulence needs | docstring: `src/scalar_scheme.py`, the module's, `implicit_step`<br>OBL-S15-1 `CFD_Requirements::OBL_S15_1` (case VC-S15-1) |
| 1266 to 1272 | ECR-002 step 7 (prompt 51) gave it a method | docstring: `src/scalar_scheme.py`, the module's<br>OBL-T12-2 `CFD_Requirements::OBL_T12_2` (case VC-T12-2)<br>OBL-S15-1 `CFD_Requirements::OBL_S15_1` (case VC-S15-1)<br>archive only (when and where it was built): docs/reports/turbulence_cg_solve.md; the text itself is docs/SYSTEM.md at d5b07f3 until the document is archived |
| 1272 to 1276 | ADR-016 (prompt 78) gave it the leftover | OBL-T05-4 `CFD_Requirements::OBL_T05_4` (case VC-T05-4)<br>`CFD_Interfaces::ImplicitResult::leftoverIsTheResidualSum` |
| 1279 to 1282 | Axis: | docstring: `src/scalar_scheme.py`, `Axis`, `mesh_axes` |
| 1283 to 1286 | limited_face_values(c_up, c_c, c_d, quick) | docstring: `src/scalar_scheme.py`, `limited_face_values`<br>OBL-T12-1 `CFD_Requirements::OBL_T12_1` (case VC-T12-1) |
| 1287 to 1295 | advective_flux(c, flux, inflow, axis, upwind, vents=None) | docstring: `src/scalar_scheme.py`, `advective_flux`<br>`CFD_Interfaces::AdvectiveFlux`<br>`CFD_Interfaces::SchemeInputs`<br>OBL-T01-3 `CFD_Requirements::OBL_T01_3` (case VC-T01-3)<br>REQ-T15 `CFD_Requirements::REQ_T15` (case VC-D14-1) |
| 1296 to 1297 | JACOBI = "jacobi" | docstring: `src/scalar_scheme.py`, the module's, `implicit_step`<br>the code: `src/scalar_scheme.py`, `IMPLICIT_METHODS`, and `SCALAR_BLAS_THREADS` with the comment above it |
| 1298 to 1308 | ImplicitResult: | `CFD_Interfaces::ImplicitResult`<br>`CFD_Interfaces::ImplicitResult::leftoverIsTheResidualSum`<br>`CFD_Interfaces::ImplicitResult::convergedMeansTheWholeStop`<br>docstring: `src/scalar_scheme.py`, `ImplicitResult` (converged as the whole stop, added in this slice) |
| 1309 to 1318 | implicit_step(c_star, volume, dt, g_u, g_v, diagonal | docstring: `src/scalar_scheme.py`, `implicit_step`<br>`CFD_Interfaces::ScalarSchemePort`<br>OBL-T05-4 `CFD_Requirements::OBL_T05_4` (case VC-T05-4) |
| 1319 to 1325 | dt a float or [ny, nx] | docstring: `src/scalar_scheme.py`, `implicit_step` (a step not read in a SOLID cell, and zero iterations with nothing to solve, added in this slice)<br>`CFD_Interfaces::SchemeInputs::conductanceNonNegative`<br>`CFD_Interfaces::SchemeInputs::sinkNonNegative`<br>OBL-S15-1 `CFD_Requirements::OBL_S15_1` (case VC-S15-1) |
| 1326 to 1327 | jacobi: sweeps from C* | OBL-T12-2 `CFD_Requirements::OBL_T12_2` (case VC-T12-2)<br>docstring: `src/scalar_scheme.py`, `_jacobi` |
| 1328 to 1335 | cg: from C*, SOLID and held cells not unknowns | OBL-S15-1 `CFD_Requirements::OBL_S15_1` (case VC-S15-1)<br>docstring: `src/scalar_scheme.py`, `_conjugate_gradient`, `implicit_step` |

## 4 solver_transport.py

| Lines | Opens | Destination |
|---|---|---|
| 1463 | ### solver_transport.py --> | generated view: `System-model/generated/DSM.md` (cascade and import tables), from `CFD_Architecture::CleanRoomSimulation::budgetToRunFile` and `CFD_Architecture::CleanRoomSimulation::transportToMarch`; the monitor's reading with no import: `CFD_Architecture::CleanRoomSimulation::fieldsToMonitor` |
| 1465 | Built (PR 32) from ADR-011 B, C, D and F. | archive only (when and where it was built): ADR-011's planned-against-built table; the text itself is docs/SYSTEM.md at d5b07f3 until the document is archived |
| 1465 to 1471 | Finite volume on the cell-centred | `CFD_Architecture::TransportSolver` (its documentation)<br>REQ-T01 `CFD_Requirements::REQ_T01`<br>docstring: `src/solver_transport.py`, the module's<br>`CFD_Architecture::CleanRoomSimulation::schemeToTransport` |
| 1471 to 1473 | Forward | docstring: `src/solver_transport.py`, the module's<br>REQ-N01 `CFD_Requirements::REQ_N01` |
| 1473 to 1474 | Non-negative and bounded | REQ-T12 `CFD_Requirements::REQ_T12`<br>`CFD_Interfaces::ClassField::nonNegative` |
| 1474 to 1475 | An inflow face carries the inlet value | OBL-T01-3 `CFD_Requirements::OBL_T01_3` (case VC-T01-3) |
| 1475 to 1478 | a face between a non-SOLID and | OBL-T01-2 `CFD_Requirements::OBL_T01_2` (case VC-T01-2)<br>OBL-T01-3 `CFD_Requirements::OBL_T01_3` (case VC-T01-3) |
| 1478 to 1479 | Settling is subtracted on the faces | OBL-T03-1 `CFD_Requirements::OBL_T03_1` (case VC-T03-1) |
| 1479 to 1480 | v_ext is added on the interior faces | REQ-T06 `CFD_Requirements::REQ_T06` with VC-T06 `CFD_Verification::VC_T06_ExternalDrift`<br>`CFD_Interfaces::FaceDrift` |
| 1480 to 1484 | Given an eddy viscosity field, | REQ-T13 `CFD_Requirements::REQ_T13` with VC-T13 `CFD_Verification::VC_T13_TurbulentDiffusivity`<br>`CFD_Interfaces::EddyViscosity` |
| 1484 to 1487 | Measured in | VAL-003 `CFD_Verification::VAL003_PureDiffusion`<br>VAL-004 `CFD_Verification::VAL004_PulseAdvection`<br>VAL-012 `CFD_Verification::VAL012_Constancy`<br>VAL-013 `CFD_Verification::VAL013_SmithHutton`<br>VAL-007 `CFD_Verification::VAL007_MassConservation`<br>VAL-014 `CFD_Verification::VAL014_SealedBox` |
| 1488 to 1494 | The conservation budget (ADR-016, prompt 78) | OBL-T05-1 `CFD_Requirements::OBL_T05_1` (case VC-T05-1)<br>OBL-T05-2 `CFD_Requirements::OBL_T05_2` (case VC-T05-2)<br>OBL-T05-3 `CFD_Requirements::OBL_T05_3` (case VC-T05-3)<br>VC-T05 `CFD_Verification::VC_T05_LeftoverBookedSharedRefused` |
| 1497 to 1499 | OBSTACLE = "obstacle" | `CFD_Interfaces::MassBudget` (the four deposited terms)<br>`CFD_Interfaces::BudgetRows`<br>docstring: `src/solver_transport.py`, the module's, `MassBudget` |
| 1500 to 1505 | ParticleProperties(Protocol): | OBL-T01-4 `CFD_Requirements::OBL_T01_4` (case VC-T01-4)<br>docstring: `src/solver_transport.py`, `ParticleProperties`, `ScalarConditions`<br>`CFD_Interfaces::ParticlePropertiesPort`<br>`CFD_Interfaces::ConcentrationConditionsPort` |
| 1506 to 1516 | TransportSolver: | docstring: `src/solver_transport.py`, `TransportSolver` (the negative inflow or deposition refusal and the reading at construction, added in this slice)<br>OBL-T01-5 `CFD_Requirements::OBL_T01_5` (case VC-T01-5)<br>OBL-T01-4 `CFD_Requirements::OBL_T01_4` (case VC-T01-4) |
| 1517 to 1523 | stable_dt(faces: FaceVelocities, size_class, v_ext=None) | `CFD_Interfaces::StableStep`<br>REQ-N01 `CFD_Requirements::REQ_N01` with VC-N01 `CFD_Verification::VC_N01_StableStep`<br>docstring: `src/solver_transport.py`, `TransportSolver.stable_dt` (the masked faces, added in this slice) |
| 1524 to 1531 | solve_timestep(C_k, faces, size_class, dt | `CFD_Interfaces::TransportStepPort`<br>`CFD_Interfaces::TimeStep`<br>`CFD_Interfaces::SourceRate`<br>`CFD_Interfaces::EddyViscosity`<br>OBL-T01-1 `CFD_Requirements::OBL_T01_1` (case VC-T01-1)<br>REQ-T17 `CFD_Requirements::REQ_T17` (case VC-D14-3)<br>OBL-S16-1 `CFD_Requirements::OBL_S16_1` (case VC-S16-1)<br>docstring: `src/solver_transport.py`, `TransportSolver.solve_timestep` |
| 1531 to 1540 | With it, every interior | REQ-T13 `CFD_Requirements::REQ_T13` with VC-T13 `CFD_Verification::VC_T13_TurbulentDiffusivity`<br>docstring: `src/solver_transport.py`, `TransportSolver.solve_timestep`, `TransportSolver._face_eddy_viscosity`, the module's |
| 1540 to 1550 | Values in SOLID cells are not read; | docstring: `src/solver_transport.py`, `TransportSolver.solve_timestep` (Raises)<br>OBL-T05-6 `CFD_Requirements::OBL_T05_6` (case VC-T05-6)<br>`CFD_Interfaces::EddyViscosity::nonNegativeInAir`<br>`CFD_Interfaces::TimeStep::withinTheStableStep` |
| 1551 to 1559 | returns the new field, [ny, nx], float64 | OBL-T01-1 `CFD_Requirements::OBL_T01_1` (case VC-T01-1)<br>OBL-T05-2 `CFD_Requirements::OBL_T05_2` (case VC-T05-2)<br>OBL-T05-3 `CFD_Requirements::OBL_T05_3` (case VC-T05-3)<br>docstring: `src/solver_transport.py`, `TransportSolver.solve_timestep` (the order the share is evaluated in and the refusal's clause, added in this slice) |
| 1560 to 1568 | budget: list[MassBudget] | `CFD_Interfaces::MassBudget::writtenByTheSolverOnly`<br>OBL-T05-5 `CFD_Requirements::OBL_T05_5` (case VC-T05-5)<br>docstring: `src/solver_transport.py`, `TransportSolver.restore_budgets` |
| 1569 to 1579 | last_diffusion_sweeps: int | docstring: `src/solver_transport.py`, `TransportSolver`, `TransportSolver._implicit_step`<br>docstring: `src/scalar_scheme.py`, `implicit_step` (the tolerance is relative)<br>`CFD_Interfaces::SweepCounts` |
| 1580 to 1588 | MassBudget: | `CFD_Interfaces::MassBudget`<br>docstring: `src/solver_transport.py`, `MassBudget` |
| 1589 to 1601 | in_domain(C_k, mesh) -> float | `CFD_Interfaces::MassBudget::closesToRounding`<br>`CFD_Interfaces::MassBudget::leftoverWithinTheLimit`<br>OBL-T05-1 `CFD_Requirements::OBL_T05_1` (case VC-T05-1)<br>docstring: `src/solver_transport.py`, `MassBudget.in_domain`, `MassBudget.residual`, `MassBudget.supplied`, `MassBudget.relative`, `MassBudget.leftover_relative` |
| 1602 to 1605 | ConservationBreachError(RuntimeError): | OBL-T05-3 `CFD_Requirements::OBL_T05_3` (case VC-T05-3)<br>docstring: `src/solver_transport.py`, `ConservationBreachError` |
| 1606 to 1616 | FieldHistory: | OBL-V01-1 `CFD_Requirements::OBL_V01_1` (case VC-V01-1)<br>docstring: `src/solver_transport.py`, `FieldHistory`, `FieldHistory.record`, `FieldHistory.save`. Not carried: the comment that time_integration calls its record method once per step. Nothing under src/ calls FieldHistory; the march writes its frames through the run file |

## 4 monitor.py

| Lines | Opens | Destination |
|---|---|---|
| 1619 | ### monitor.py --> | generated view: `System-model/generated/DSM.md` (cascade and import tables), from `CFD_Architecture::CleanRoomSimulation::fieldsToMonitor`, `CFD_Architecture::CleanRoomSimulation::monitorToMarch` and `CFD_Architecture::CleanRoomSimulation::arrivalToRunFile`; placement is a pending module |
| 1621 to 1622 | Built at ADR-015 step 2 (prompt 73) | archive only (when and where it was built): ADR-015's planned-against-built table; the text itself is docs/SYSTEM.md at d5b07f3 until the document is archived |
| 1621 to 1625 | It replaces the | OBL-A02-1 `CFD_Requirements::OBL_A02_1` (case VC-A02-1)<br>REQ-A08 `CFD_Requirements::REQ_A08` (case VC-D15-1)<br>docstring: `src/monitor.py`, the module's<br>archive only (when and where it was built): ADR-015 (the plan's draft it replaced); the text itself is docs/SYSTEM.md at d5b07f3 until the document is archived |
| 1625 to 1628 | It imports config, mesh and, since step | `CFD_Architecture::CleanRoomSimulation::configToMonitor`<br>`CFD_Architecture::CleanRoomSimulation::gridToMonitor`<br>`CFD_Architecture::CleanRoomSimulation::arrivalToRunFile`<br>docstring: `src/time_integration.py`, `alert_table`<br>archive only (when and where it was built): ADR-015 section H (the dependency line it predates); the text itself is docs/SYSTEM.md at d5b07f3 until the document is archived |
| 1631 to 1632 | SENSOR_FACE_RTOL | OBL-A02-1 `CFD_Requirements::OBL_A02_1` (case VC-A02-1)<br>docstring: `src/monitor.py`, `sensor_cells` |
| 1633 to 1635 | Alert: sensor (name), size_class | docstring: `src/monitor.py`, `Alert`<br>`CFD_Interfaces::AlertTable`<br>OBL-A01-1 `CFD_Requirements::OBL_A01_1` (case VC-A01-1) |
| 1636 to 1641 | AlertMonitor(config, mesh) | `CFD_Architecture::AlertMonitor`<br>docstring: `src/monitor.py`, `AlertMonitor`, `AlertMonitor.thresholds`, `AlertMonitor.channels`<br>OBL-A03-1 `CFD_Requirements::OBL_A03_1` (case VC-A03-1) |
| 1642 to 1654 | update(step, t, fields) -> tuple[Alert, ...] | OBL-A01-1 `CFD_Requirements::OBL_A01_1` (case VC-A01-1)<br>OBL-A03-1 `CFD_Requirements::OBL_A03_1` (case VC-A03-1)<br>OBL-A06-1 `CFD_Requirements::OBL_A06_1` (case VC-A06-1)<br>REQ-A06 `CFD_Requirements::REQ_A06`<br>docstring: `src/monitor.py`, `AlertMonitor.update` |
| 1655 to 1666 | update_from_readings(step, t, readings, channels) | OBL-A01-2 `CFD_Requirements::OBL_A01_2` (case VC-A01-2)<br>docstring: `src/monitor.py`, `AlertMonitor.update_from_readings` |
| 1667 to 1677 | update_from_chunk(steps, times, readings, channels) | OBL-A01-2 `CFD_Requirements::OBL_A01_2` (case VC-A01-2)<br>docstring: `src/monitor.py`, `AlertMonitor.update_from_chunk` |
| 1678 to 1682 | readings -> np.ndarray | `CFD_Interfaces::SensorReadings`<br>OBL-A01-1 `CFD_Requirements::OBL_A01_1` (case VC-A01-1)<br>docstring: `src/monitor.py`, `AlertMonitor.readings`, `AlertMonitor.channel_readings`, `AlertMonitor.alerts` |
| 1683 to 1691 | latencies(onsets) -> np.ndarray | OBL-A04-1 `CFD_Requirements::OBL_A04_1` (case VC-A04-1)<br>docstring: `src/monitor.py`, `AlertMonitor.latencies` |
| 1692 to 1704 | state() -> dict[str, ndarray] | REQ-A08 `CFD_Requirements::REQ_A08` (case VC-D15-1)<br>docstring: `src/monitor.py`, `AlertMonitor.state`, `AlertMonitor.restore` |
| 1705 to 1713 | carries_contamination(event) -> bool | OBL-A04-2 `CFD_Requirements::OBL_A04_2` (case VC-A04-2)<br>docstring: `src/monitor.py`, `carries_contamination`, `contaminating_events` |
| 1714 to 1727 | ArrivalTracker(thresholds, live, onsets, *, channels) | OBL-A04-3 `CFD_Requirements::OBL_A04_3` (case VC-A04-3)<br>OBL-A04-1 `CFD_Requirements::OBL_A04_1` (case VC-A04-1)<br>`CFD_Interfaces::ArrivalMaps`<br>docstring: `src/monitor.py`, `ArrivalTracker`, `ArrivalTracker.update`, `ArrivalTracker.first_above` |
| 1728 to 1737 | state() -> dict[str, ndarray] # ARRIVAL_STATE_NAMES | OBL-A04-3 `CFD_Requirements::OBL_A04_3` (case VC-A04-3)<br>OBL-A03-2 `CFD_Requirements::OBL_A03_2` (case VC-A03-2)<br>docstring: `src/monitor.py`, `ArrivalTracker.state`, `ArrivalTracker.restore` |
| 1738 to 1742 | record(event_names, t_final) -> ArrivalRecord | `CFD_Interfaces::ArrivalRecord`<br>`CFD_Interfaces::ArrivalRecordPort`<br>docstring: `src/monitor.py`, `ArrivalTracker.record`, `contaminating_events` |
| 1743 to 1749 | checked_channels(channels, n_classes) | OBL-A03-1 `CFD_Requirements::OBL_A03_1` (case VC-A03-1)<br>docstring: `src/monitor.py`, `checked_channels`, `channel_sums`, `channel_sum` |
| 1752 to 1754 | As built, `state()` carries every alert | REQ-A08 `CFD_Requirements::REQ_A08` (case VC-D15-1)<br>docstring: `src/monitor.py`, the module's |
| 1755 to 1756 | `latencies` is built here, a step ahead | archive only (when and where it was built): ADR-015 section H's table; the text itself is docs/SYSTEM.md at d5b07f3 until the document is archived |
| 1758 to 1764 | Step 3 (prompt 74) changed `latencies` | OBL-A04-1 `CFD_Requirements::OBL_A04_1` (case VC-A04-1)<br>docstring: `src/monitor.py`, `AlertMonitor.latencies`<br>archive only (when and where it was built): ADR-015 (what step 2 had built); the text itself is docs/SYSTEM.md at d5b07f3 until the document is archived |
| 1765 to 1768 | Section D's list of contaminating events | OBL-A04-2 `CFD_Requirements::OBL_A04_2` (case VC-A04-2)<br>docstring: `src/monitor.py`, `carries_contamination` |

## 4 time_integration.py

| Lines | Opens | Destination |
|---|---|---|
| 1961 | ### time_integration.py --> | generated view: `System-model/generated/DSM.md` (cascade and import tables) (no module imports it); scripts and tests are not parts |
| 1963 to 1964 | Tier 1 built at ADR-014 step 4 (prompt 64) | archive only (when and where it was built): ADR-014's planned-against-built table; the text itself is docs/SYSTEM.md at d5b07f3 until the document is archived |
| 1964 to 1966 | Orchestrates and | `CFD_Architecture::March` (its documentation)<br>docstring: `src/time_integration.py`, the module's |
| 1969 to 1972 | run(config, run_file=None, *, restart=None | docstring: `src/time_integration.py`, `run`<br>the scenarios slice (ADR-019 G) for tier 2 |
| 1973 to 1978 | # ValueError without a scenario or transient section | docstring: `src/time_integration.py`, `run` (Raises)<br>REQ-T21 `CFD_Requirements::REQ_T21` (case VC-D14-7)<br>docstring: `src/io_manager.py`, `RunFile.write_config` |
| 1979 to 1986 | # Flow states, in interval order, each once | docstring: `src/time_integration.py`, the module's, `FlowSolve`, `_Run.flow_states`, `FlowNotConvergedError`<br>the flow states are outside the march: the scenarios slice (ADR-019 G); the faces they hand it: `CFD_Architecture::CleanRoomSimulation::flowToMarch` |
| 1987 to 1991 | # The plan: plan_interval per interval | OBL-N01-1 `CFD_Requirements::OBL_N01_1` (case VC-N01-1)<br>REQ-T16 `CFD_Requirements::REQ_T16` (case VC-D14-2)<br>REQ-T17 `CFD_Requirements::REQ_T17` (case VC-D14-3) |
| 1991 to 1996 | Frames at step 0, every | REQ-T18 `CFD_Requirements::REQ_T18` (case VC-D14-4)<br>`CFD_Interfaces::TransportFrames::frameCadence`<br>docstring: `src/time_integration.py`, the module's (step 0, added in this slice) |
| 1996 to 2004 | A restart reads the checkpoint before any flow solve | REQ-T19 `CFD_Requirements::REQ_T19` (case VC-D14-5)<br>OBL-T05-5 `CFD_Requirements::OBL_T05_5` (case VC-T05-5)<br>REQ-T22 `CFD_Requirements::REQ_T22` (case VC-D14-8)<br>docstring: `src/time_integration.py`, `run`, `_Run.resume_point` |
| 2004 to 2007 | A scenario with an initial event | REQ-T23 `CFD_Requirements::REQ_T23` (case VC-D14-9) |
| 2008 to 2016 | # With sensors (ADR-015 C, step 2, prompt 73) | REQ-A08 `CFD_Requirements::REQ_A08` (case VC-D15-1)<br>OBL-A06-1 `CFD_Requirements::OBL_A06_1` (case VC-A06-1)<br>docstring: `src/time_integration.py`, the module's, `_Run.march` (the order of the monitor and the trackers, added in this slice) |
| 2017 to 2028 | # Every run (ADR-015 D, step 3, prompt 74) | OBL-A04-3 `CFD_Requirements::OBL_A04_3` (case VC-A04-3)<br>OBL-A03-1 `CFD_Requirements::OBL_A03_1` (case VC-A03-1)<br>OBL-A03-2 `CFD_Requirements::OBL_A03_2` (case VC-A03-2)<br>docstring: `src/time_integration.py`, `run` (Raises) |
| 2029 to 2036 | smallest_stable_dt(solver, faces, n_classes) | OBL-N01-1 `CFD_Requirements::OBL_N01_1` (case VC-N01-1)<br>docstring: `src/time_integration.py`, `smallest_stable_dt`, `plan_interval`<br>IntervalPlan is defined in src/march_records.py, a pending module: the compiled core's slice (ADR-019 G); until it lands docs/SYSTEM.md keeps the text |
| 2037 to 2038 | MarchStep: step, t, dt, interval, fields (read-only) | `CFD_Interfaces::ObservedFieldsPort`<br>OBL-A06-1 `CFD_Requirements::OBL_A06_1` (case VC-A06-1)<br>MarchStep is defined in src/march_records.py, a pending module: the compiled core's slice (ADR-019 G); until it lands docs/SYSTEM.md keeps the text |
| 2039 to 2044 | RunRecord: path, intervals, flows | docstring: `src/time_integration.py`, `RunRecord` |
| 2045 to 2047 | map_latencies(arrival, cells) | OBL-A04-1 `CFD_Requirements::OBL_A04_1` (case VC-A04-1)<br>OBL-A02-1 `CFD_Requirements::OBL_A02_1` (case VC-A02-1)<br>`CFD_Interfaces::AlertTable`<br>docstring: `src/time_integration.py`, `map_latencies`, `alert_table` |
| 2048 to 2050 | FlowSolve: fingerprint, origin | docstring: `src/time_integration.py`, `FlowSolve`, `Provenance`, `Provenance.here`<br>the scenarios slice (ADR-019 G) |
| 2051 to 2053 | FlowNotConvergedError: fingerprint, stop_reason, outer | docstring: `src/time_integration.py`, `FlowNotConvergedError`<br>OBL-T05-3 `CFD_Requirements::OBL_T05_3` (case VC-T05-3) |
| 2054 to 2061 | RecoveryTracker(thresholds, initial, cells, live, hold_time | REQ-T23 `CFD_Requirements::REQ_T23` (case VC-D14-9)<br>OBL-A03-1 `CFD_Requirements::OBL_A03_1` (case VC-A03-1)<br>docstring: `src/time_integration.py`, `RecoveryTracker`, `RecoveryTracker.update`, `RecoveryTracker.held`, `RecoveryTracker.record` |
| 2062 to 2064 | sensor_cells(config, mesh) -> tuple[(j, i), ...] # the cell containing each | OBL-A02-1 `CFD_Requirements::OBL_A02_1` (case VC-A02-1)<br>docstring: `src/monitor.py`, `sensor_cells` |
| 2065 to 2066 | air_change_rate(state, mesh) -> float | docstring: `src/time_integration.py`, `air_change_rate`, `flow_inputs`<br>the scenarios slice (ADR-019 G) |
| 2067 to 2086 | # Tier 2 (step 6b): solve_transient | docstring: `src/time_integration.py`, the module's, `_run_transient`, `TransientMarchStep`, `TransientRunRecord`<br>the scenarios slice (ADR-019 G) |

## 4 io_manager.py

| Lines | Opens | Destination |
|---|---|---|
| 2089 | ### io_manager.py --> | generated view: `System-model/generated/DSM.md` (cascade and import tables), from `CFD_Architecture::CleanRoomSimulation::marchToRunFile`, `CFD_Architecture::CleanRoomSimulation::arrivalToRunFile` and `CFD_Architecture::CleanRoomSimulation::budgetToRunFile` |
| 2091 to 2095 | ADR-014 D. Step 0 (prompt 60) built | archive only (when and where it was built): ADR-014 D and its amendment of 2026-10-17; the text itself is docs/SYSTEM.md at d5b07f3 until the document is archived |
| 2095 to 2096 | Every method opens its file | docstring: `src/io_manager.py`, `RunFile` |
| 2096 to 2097 | Arrays are stored as "<f8" | `CFD_Interfaces::TransportFrames::readBackBitwise`<br>docstring: `src/io_manager.py`, the module's |
| 2100 to 2103 | RunFile(path) | `CFD_Architecture::RunFile`<br>docstring: `src/io_manager.py`, `RunFile`<br>the code: `src/io_manager.py`, `RunFile.checkpoint_path`, `RunFile.temporary_path` |
| 2104 to 2114 | write_config(mapping, *, commit: str | docstring: `src/io_manager.py`, `RunFile.write_config`, `RunFile.read_config`, `RunConfig`<br>the configuration's slice (ADR-019 G) and the compiled core's slice (ADR-019 G); until it lands docs/SYSTEM.md keeps the text for the device stages |
| 2115 to 2120 | write_device_resumes(resumes) -> None | docstring: `src/io_manager.py`, `RunFile.write_device_resumes`, `RunFile.read_device_resumes`<br>the compiled core's slice (ADR-019 G); until it lands docs/SYSTEM.md keeps the text |
| 2121 to 2131 | check_restart(mapping, device_stages=None) -> None | REQ-T21 `CFD_Requirements::REQ_T21` (case VC-D14-7)<br>docstring: `src/io_manager.py`, `RunFile.check_restart` |
| 2132 to 2141 | write_flow_state(fingerprint, state: FlowState | `CFD_Architecture::CleanRoomSimulation::flowToRunFile` (a dependency, runFileStoresFlowStates, until the flow solver's slice made it an interface, prompt 117)<br>docstring: `src/io_manager.py`, `RunFile.write_flow_state`, `RunFile.flow_fingerprints`, `RunFile.read_flow_state`, `FlowRecord` |
| 2142 to 2153 | write_frame(step, t, fields: Mapping[int, ndarray], budgets) | `CFD_Interfaces::TransportFrames`<br>`CFD_Interfaces::FrameStack`<br>`CFD_Interfaces::StepIndex`<br>`CFD_Interfaces::TimeAxis`<br>`CFD_Interfaces::BudgetRows`<br>OBL-T05-7 `CFD_Requirements::OBL_T05_7` (case VC-T05-7)<br>OBL-V01-1 `CFD_Requirements::OBL_V01_1` (case VC-V01-1)<br>docstring: `src/io_manager.py`, `RunFile.write_frame`, `RunFile.read_frames`, `TransportFrames` |
| 2154 to 2160 | write_sensor_readings(steps, times, readings [n, classes, sensors] | `CFD_Interfaces::SensorReadings`<br>`CFD_Interfaces::SensorSeries`<br>REQ-T18 `CFD_Requirements::REQ_T18` (case VC-D14-4)<br>docstring: `src/io_manager.py`, `RunFile.write_sensor_readings`, `RunFile.read_sensor_readings`, `SensorReadings` |
| 2161 to 2173 | write_sweep_counts(steps, sweeps [n, classes], capped [n, classes]) | `CFD_Interfaces::SweepCounts`<br>`CFD_Interfaces::SweepSeries`<br>`CFD_Interfaces::CappedSeries`<br>REQ-T24 `CFD_Requirements::REQ_T24` (case VC-D18-1)<br>docstring: `src/io_manager.py`, `RunFile.write_sweep_counts`, `RunFile.read_sweep_counts`, `SweepCounts` |
| 2174 to 2179 | write_alerts(table: AlertTable) -> None | `CFD_Interfaces::AlertTable`<br>REQ-A08 `CFD_Requirements::REQ_A08` (case VC-D15-1)<br>OBL-A03-2 `CFD_Requirements::OBL_A03_2` (case VC-A03-2)<br>docstring: `src/io_manager.py`, `RunFile.write_alerts`, `RunFile.read_alerts` |
| 2180 to 2185 | discard_after(step) -> None | REQ-T22 `CFD_Requirements::REQ_T22` (case VC-D14-8)<br>docstring: `src/io_manager.py`, `RunFile.discard_after` |
| 2186 to 2192 | write_transient_frame(step, t, u, v, p) -> None | docstring: `src/io_manager.py`, `RunFile.write_transient_frame`, `RunFile.read_transient_frames`, `RunFile.write_step_series`, `RunFile.read_step_series`, `RunFile.write_transient_checkpoint`, `RunFile.read_transient_checkpoint`<br>the scenarios slice (ADR-019 G) |
| 2193 to 2195 | discard_march() -> None | REQ-T22 `CFD_Requirements::REQ_T22` (case VC-D14-8)<br>REQ-T19 `CFD_Requirements::REQ_T19` (case VC-D14-5)<br>docstring: `src/io_manager.py`, `RunFile.discard_march` |
| 2196 to 2204 | write_recovery(record: RecoveryRecord) -> None | REQ-T23 `CFD_Requirements::REQ_T23` (case VC-D14-9)<br>OBL-A03-2 `CFD_Requirements::OBL_A03_2` (case VC-A03-2)<br>docstring: `src/io_manager.py`, `RunFile.write_recovery`, `RunFile.read_recovery`, `RecoveryRecord` |
| 2205 to 2211 | write_arrival(record: ArrivalRecord) -> None | `CFD_Interfaces::ArrivalRecord`<br>OBL-A04-3 `CFD_Requirements::OBL_A04_3` (case VC-A04-3)<br>OBL-A03-2 `CFD_Requirements::OBL_A03_2` (case VC-A03-2)<br>docstring: `src/io_manager.py`, `RunFile.write_arrival`, `RunFile.read_arrival` |
| 2212 to 2222 | checkpoint(step, t, fields, budgets, fingerprint | `CFD_Interfaces::MarchCheckpoint`<br>REQ-T19 `CFD_Requirements::REQ_T19` (case VC-D14-5)<br>docstring: `src/io_manager.py`, `RunFile.checkpoint`, `RunFile.read_checkpoint`, `MarchCheckpoint` |
| 2223 to 2230 | write_steady_checkpoint(checkpoint: SteadyCheckpoint, fingerprint) | `CFD_Architecture::CleanRoomSimulation::flowToRunFile` (a dependency, runFileStoresFlowStates, until the flow solver's slice made it an interface, prompt 117)<br>docstring: `src/io_manager.py`, `RunFile.write_steady_checkpoint`, `RunFile.read_steady_checkpoint` |
| 2231 to 2235 | # Every checkpoint write builds the whole checkpoint file | REQ-T20 `CFD_Requirements::REQ_T20` (case VC-D14-6)<br>`CFD_Interfaces::MarchCheckpoint::replacedWhole`<br>docstring: `src/io_manager.py`, the module's |
| 2236 to 2246 | real_number(name, value) -> float | OBL-A03-2 `CFD_Requirements::OBL_A03_2` (case VC-A03-2)<br>OBL-A04-1 `CFD_Requirements::OBL_A04_1` (case VC-A04-1)<br>docstring: `src/io_manager.py`, `real_number`, `checked_thresholds`, `checked_counting`, `checked_onsets`<br>the code: `src/io_manager.py`, `CUMULATIVE`, `PER_CLASS`, `COUNTINGS`, `COUNTING_ATTR`, `CHANNELS`, and its module docstring |
| 2247 to 2255 | config_text(mapping) -> str | REQ-T21 `CFD_Requirements::REQ_T21` (case VC-D14-7)<br>docstring: `src/io_manager.py`, `config_text`, `restart_hash`, `checked_device_stages` |
| 2256 to 2258 | SweepCounts: steps [n] int64 | `CFD_Interfaces::SweepCounts`<br>docstring: `src/io_manager.py`, `SweepCounts`<br>the code: `src/io_manager.py`, `SWEEPS`, `SWEEP_DTYPE`, `SWEEP_CHUNK_ROWS`, `DEVICE_STAGES_ATTR` with the comment above them |
| 2259 to 2264 | RESTART_EXCLUDED_KEYS = | REQ-T21 `CFD_Requirements::REQ_T21` (case VC-D14-7)<br>the code: `src/io_manager.py`, `RESTART_EXCLUDED_KEYS`, `RESTART_EXCLUDED_SECTIONS`<br>docstring: `src/io_manager.py`, `restart_hash` |
| 2265 to 2267 | BUDGET_TERMS = | `CFD_Interfaces::BudgetRows` (the terms and their order)<br>`CFD_Interfaces::MassBudget`<br>OBL-T05-7 `CFD_Requirements::OBL_T05_7` (case VC-T05-7) |
| 2268 to 2273 | ArrivalRecord: thresholds [classes], event_names | `CFD_Interfaces::ArrivalRecord`<br>`CFD_Interfaces::ArrivalMaps`<br>docstring: `src/io_manager.py`, `ArrivalRecord` |
| 2274 to 2275 | CONFIG, FLOW, TRANSPORT, SENSORS, ALERTS | docstring: `src/io_manager.py`, the module's (the groups)<br>the code: `src/io_manager.py`, the group-name constants |
| 2276 to 2283 | AlertTable(names, step_on, step_off, size_class | `CFD_Interfaces::AlertTable`<br>docstring: `src/io_manager.py`, `AlertTable`<br>the alert monitor and placement slice (ADR-019 G) |
| 2284 to 2287 | StepSeries(step, outer, pressure_cap_hits | docstring: `src/io_manager.py`, `StepSeries`, `TransientFrames`<br>the scenarios slice (ADR-019 G) |
| 2288 to 2293 | RecoveryRecord: sensor_names, thresholds, initial | REQ-T23 `CFD_Requirements::REQ_T23` (case VC-D14-9)<br>docstring: `src/io_manager.py`, `RecoveryRecord` |

## Docstrings that gained a contract in this slice

Each is a contract `docs/SYSTEM.md` states that the module's docstring did not. No statement of
code changed: the script that made the additions compared each module's syntax tree, docstrings
removed, before and after.

| Module | Docstring | What it gained | From SYSTEM.md lines |
|---|---|---|---|
| `src/particles.py` | `ParticlePhysics` | every method refuses a bool size class with TypeError and one outside the configured classes with IndexError | 1208 to 1209 |
| `src/boundary_concentration.py` | the module's | a recirculating discharge's faces carry zero in the inflow arrays | 1251 to 1253 |
| `src/boundary_concentration.py` | `ConcentrationFaces`, `Recirculation` | frozen, and compared and hashed by identity | 1228, 1237 |
| `src/scalar_scheme.py` | `ImplicitResult` | `converged` means the whole stop held, the leftover's bound included | 1303 to 1304 |
| `src/scalar_scheme.py` | `implicit_step` | a per-cell step is not read in a SOLID cell and may be infinite there; with nothing to solve the field is `c_star` in zero iterations | 1319, 1324 to 1325 |
| `src/solver_transport.py` | the module's | `DEPOSIT_SURFACES`' order is the budget's slots, copied by the run file's `BUDGET_TERMS` and the core's `slot_names` | 203 |
| `src/solver_transport.py` | `TransportSolver` | a negative inflow or deposition velocity is refused; the properties and conditions are read at construction | 1509 to 1516 |
| `src/solver_transport.py` | `TransportSolver.stable_dt` | the velocities are masked on faces that carry no flux | 1519 to 1520 |
| `src/solver_transport.py` | `TransportSolver.solve_timestep` | the share's order of evaluation, and the refusal only when the accumulated leftover is not zero | 1554 to 1558 |
| `src/time_integration.py` | the module's | a frame is stored at step 0 | 1991 to 1992 |
| `src/time_integration.py` | `_Run.march` | the order of a step's work: read-only fields, monitor, arrival tracker, recovery tracker, frame, checkpoint, `on_step` | 208, 2008 to 2022 |
