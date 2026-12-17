# Migration ledger: the flow solve

ADR-019 G asks each slice of the system model for a ledger: every paragraph and table row of the
`docs/SYSTEM.md` text the slice covers, each with where it went. This is migration slice 2's, the
flow solve (prompt 117, design `docs/model_migration/slice_flow.md`). It covers section 2.1's
opening paragraph and the rows of REQ-S01 to REQ-S05, REQ-S08 to REQ-S10 and REQ-S12 to REQ-S18,
section 2.6's row of REQ-N04, section 3.2's rows for the nine modules, section 3.3's concerns,
section 3.4's generated rows for the nine modules, and section 4's blocks for
`boundary_staggered.py`, `boundary_vents.py`, `momentum.py`, `pressure.py`, `multigrid.py`,
`solver_staggered.py`, `stopping.py`, `turbulence.py` and `forces.py`.

**How to read it.** Line numbers are those of `docs/SYSTEM.md` at commit 5b0e827, the base of this
branch. The branch regenerates section 3's generated regions (the line counts and the digest move
with the code it adds) and changes no other line. A row is one unit of that text: a register row,
a clause of a cascade row, a prose paragraph or part of one, or one or more entries of a
contract's code block. "Opens" quotes the words the unit starts with, so a reader can find it; a
long row or paragraph appears several times, once per clause, with the same lines.

**Destinations**, as in the pilot's and the foundation's ledgers
(`docs/model_migration/ledger_transport.md`, `docs/model_migration/ledger_foundation.md`):

- A model element is named by its qualified name. An obligation is named with its identifier and
  the verification case that pins it.
- `docstring:` names the module and the docstrings that say it. No docstring of the nine modules
  needed a contract added in this slice: each statement below that points to a docstring is one
  the docstring already makes.
- `the code:` names a definition (a name, a constant, a signature) or a committed file.
- `generated view:` is text the tool now derives from the model and the source.
- `archive only` is used for the history of where and when a thing was built, and for nothing
  else.
- A later slice is named where the text is about a part of a module this slice does not model
  inside (the scenarios and the march's tier 2, the alert monitor and placement, the compiled
  core and its device). Such text has a destination today, a docstring or the code, and the slice
  named will give it its model element.

The text does not leave `docs/SYSTEM.md` in this branch: it leaves when the last slice lands.


## 2.1 and 2.6 Requirements

| Lines | Opens | Destination |
|---|---|---|
| 29 | Since ECR-001 step 9 (2026-09-30), "the NS solver" in this table | `CFD_Architecture::FlowSolver` (its documentation: the outer loop of `src/solver_staggered.py`, the part every "NS solver" of the register's rows is)<br>docstring: `src/solver_staggered.py`, the module's<br>archive only (the collocated solver's retirement, ADR-010 and the tag collocated-final): docs/SYSTEM.md section 4, Retired modules, until the document is archived |
| 33 | \| REQ-S01 \| | REQ-S01 `CFD_Requirements::REQ_S01`: the statement is its documentation, the rationale with its dated history the documentation named `rationale`, the Verified By cell the documentation named `verifiedBy`, the status and the kind `ReqMeta`; satisfied by solveTheAirflow; verified by VC-S01 `CFD_Verification::VC_S01_Converged`, VC-S01-R `CFD_Verification::VC_S01_HarnessRows`, VAL-001 `CFD_Verification::VAL001_Poiseuille`, VAL-002 `CFD_Verification::VAL002_LidDrivenCavity`<br>`CFD_Interfaces::ConvergenceRecord`, `CFD_Interfaces::FlowState::stoppedByItsRule` |
| 34 | \| REQ-S02 \| | REQ-S02 `CFD_Requirements::REQ_S02`: as REQ-S01's row; satisfied by solveTheAirflow; verified by VAL-001 `CFD_Verification::VAL001_Poiseuille` |
| 35 | \| REQ-S03 \| | REQ-S03 `CFD_Requirements::REQ_S03`: as REQ-S01's row; satisfied by solveTheAirflow; verified by VAL-002 `CFD_Verification::VAL002_LidDrivenCavity` |
| 36 | \| REQ-S04 \| | REQ-S04 `CFD_Requirements::REQ_S04`: as REQ-S01's row; satisfied by solveTheAirflow; verified by VC-S04 `CFD_Verification::VC_S04_MassConserved`, VAL-001, VAL-002 and VAL-007 `CFD_Verification::VAL007_MassConservation`<br>`CFD_Interfaces::FaceVelocities::imbalanceBounded` |
| 37 | \| REQ-S05 \| | REQ-S05 `CFD_Requirements::REQ_S05`: as REQ-S01's row; satisfied by solver_staggered; verified by VC-S05-I `CFD_Verification::VC_S05_Simple`, an architecture review<br>`CFD_Architecture::FlowSolver` (its documentation) |
| 40 | \| REQ-S08 \| | REQ-S08 `CFD_Requirements::REQ_S08`: as REQ-S01's row; satisfied by pressure and multigrid; verified by VC-S08 `CFD_Verification::VC_S08_PreconditionedCg`, VAL-001 and VAL-002 |
| 41 | \| REQ-S09 \| | REQ-S09 `CFD_Requirements::REQ_S09`: as REQ-S01's row; satisfied by momentum; verified by VAL-001 and VAL-002 |
| 42 | \| REQ-S10 \| | REQ-S10 `CFD_Requirements::REQ_S10`: as REQ-S01's row; satisfied by solver_staggered; verified by VC-S10 `CFD_Verification::VC_S10_Relaxation` (the Verified By cell says "Unit test": the case names the loader's tests of the three factors)<br>`CFD_Interfaces::FlowSolveSettings`, `CFD_Interfaces::TurbulenceSettings` |
| 44 | \| REQ-S12 \| | REQ-S12 `CFD_Requirements::REQ_S12`: as REQ-S01's row; satisfied by boundary_staggered; verified by VC-S12 `CFD_Verification::VC_S12_DirectImposition` and VAL-001<br>`CFD_Interfaces::VelocityConditions::directOnTheFaces` |
| 46 | \| REQ-S13 \| | REQ-S13 `CFD_Requirements::REQ_S13`: as REQ-S01's row; satisfied by solver_staggered; verified by VC-S13 `CFD_Verification::VC_S13_FaceVelocities` and VAL-012 `CFD_Verification::VAL012_Constancy`; the foundation's waiting obligation OBL-S13-1 `CFD_Requirements::OBL_S13_1` (case VC-S13-1) now derived from it<br>`CFD_Interfaces::FaceVelocities`, `CFD_Interfaces::FlowStatePort` |
| 47 | \| REQ-S14 \| | REQ-S14 `CFD_Requirements::REQ_S14`: as REQ-S01's row; satisfied by turbulence; verified by VC-S14 `CFD_Verification::VC_S14_KEpsilon`, VC-S14-R `CFD_Verification::VC_S14_ReportedCases` (the cases run on the machine of record) and VAL-024 `CFD_Verification::VAL024_LineSource`<br>`CFD_Interfaces::TurbulenceState` |
| 48 | \| REQ-S15 \| | REQ-S15 `CFD_Requirements::REQ_S15`: as REQ-S01's row; satisfied by turbulence; verified by VC-S15 `CFD_Verification::VC_S15_Positive`; the pilot's waiting obligation OBL-S15-1 `CFD_Requirements::OBL_S15_1` (case VC-S15-1) now derived from it<br>`CFD_Interfaces::TurbulenceState::positiveInAir` |
| 49 | \| REQ-S16 \| | REQ-S16 `CFD_Requirements::REQ_S16`: as REQ-S01's row; satisfied by solver_staggered and solver_transport; verified by VC-S16 `CFD_Verification::VC_S16_LaminarUnchanged`, VAL-001 and VAL-002; the pilot's waiting obligation OBL-S16-1 `CFD_Requirements::OBL_S16_1` (case VC-S16-1) now derived from it<br>`CFD_Interfaces::EddyViscosity` (absent for a laminar state, the laminar step bit for bit) |
| 50 | \| REQ-S17 \| | REQ-S17 `CFD_Requirements::REQ_S17`: as REQ-S01's row; satisfied by turbulence; verified by VC-S17 `CFD_Verification::VC_S17_WallFunctions`<br>`CFD_Interfaces::TurbulenceState::wallFloor` |
| 51 | \| REQ-S18 \| | REQ-S18 `CFD_Requirements::REQ_S18`: as REQ-S01's row; satisfied by solveTheAirflow; verified by VC-S18 `CFD_Verification::VC_S18_FixedFlowOutlet`, VAL-001 and VAL-002<br>`CFD_Interfaces::VelocityConditions::fixedFlowResolved` |
| 108 | \| REQ-N04 \| | REQ-N04 `CFD_Requirements::REQ_N04`: as REQ-S01's row; satisfied by solver_staggered; verified by VAL-023 `CFD_Verification::VAL023_TimeOrder`<br>`CFD_Interfaces::FlowState` (its regime: time-accurate) |

REQ-S07's row (line 39) is the foundation ledger's; this slice adds solver_staggered beside
staggered as its satisfier, as the design says.

## 3.2 Cascade rules

| Lines | Opens | Destination |
|---|---|---|
| 196 | \| boundary_staggered.py \| momentum, pressure, solver_staggered, turbulence | generated view: `System-model/generated/DSM.md` (the connections, the cascade and the import tables), from `CFD_Architecture::CleanRoomSimulation::conditionsToMomentum`, `CFD_Architecture::CleanRoomSimulation::conditionsToPressure`, `CFD_Architecture::CleanRoomSimulation::conditionsToFlowSolver` and `CFD_Architecture::CleanRoomSimulation::conditionsToTurbulence` |
| 196 | Normal imposition writes domain faces only. | OBL-S12-1 `CFD_Requirements::OBL_S12_1` (case VC-S12-1)<br>`CFD_Interfaces::VelocityConditions::directOnTheFaces` |
| 196 | Tangential data shape [n+1], outlet data shape [n], wall_distance semantics | OBL-S12-2 `CFD_Requirements::OBL_S12_2` (case VC-S12-2)<br>OBL-S12-3 `CFD_Requirements::OBL_S12_3` (case VC-S12-3) (the inward flux sign) |
| 196 | A fixed-flow outlet face is Dirichlet in both components | OBL-S18-1 `CFD_Requirements::OBL_S18_1` (case VC-S18-1)<br>`CFD_Interfaces::VelocityConditions::fixedFlowResolved` |
| 196 | wall_faces (ECR-002 step 6) marks a wall where the normal velocity is zero | OBL-S17-2 `CFD_Requirements::OBL_S17_2` (case VC-S17-2), whose case names `tests/test_wall_functions.py::TestWallFaceSelection`<br>`CFD_Interfaces::VelocityConditions::wallsAtZero`<br>docstring: `src/boundary_staggered.py`, `EdgeWalls`, `StaggeredBoundary.wall_faces` |
| 196 | The vents (ADR-014 J): apply_normal_velocity also writes interior entries | OBL-S12-4 `CFD_Requirements::OBL_S12_4` (case VC-S12-4)<br>OBL-S12-5 `CFD_Requirements::OBL_S12_5` (case VC-S12-5) (momentum keeps them)<br>OBL-S12-3 `CFD_Requirements::OBL_S12_3` (case VC-S12-3) (the sums and the scales count them)<br>`CFD_Architecture::CleanRoomSimulation::ventsToVelocityBoundary` |
| 197 | \| boundary_vents.py \| boundary_staggered, boundary_concentration, scenarios, turbulence | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::ventsToVelocityBoundary`, `CFD_Architecture::CleanRoomSimulation::ventsToConcentrationBoundary`, `CFD_Architecture::CleanRoomSimulation::ventsToTurbulence` and `CFD_Architecture::CleanRoomSimulation::scenariosCheckTheVents`<br>archive only (where it was before): boundary_staggered until ADR-014 step 2 (review 61 S2) |
| 197 | vent_runs is the one derivation of a vent's faces | OBL-S12.1-7 `CFD_Requirements::OBL_S12_1_7` (case VC-S12.1-7)<br>`CFD_Architecture::VentBoundary` (its documentation)<br>docstring: `src/boundary_vents.py`, the module's, `vent_runs`, `VentRun`, `vent_face_masks`, `VentFaces` |
| 197 | The refusals (a vent that covers no face; a recirculating pair | OBL-S12-4 `CFD_Requirements::OBL_S12_4` (case VC-S12-4)<br>`CFD_Interfaces::VelocityConditions::balancedOnTheFaces`<br>docstring: `src/boundary_vents.py`, `vent_runs` |
| 197 | A configuration without vents gets no runs and all-False masks. | OBL-S12.1-7 `CFD_Requirements::OBL_S12_1_7` (case VC-S12.1-7) |
| 199 | \| momentum.py \| pressure, solver_staggered, scalar_scheme; core/ | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::pressureReadsThePrediction`, `CFD_Architecture::CleanRoomSimulation::flowSolverPredictsMomentum` and `CFD_Architecture::CleanRoomSimulation::schemeBorrowsQuickFaceValues`<br>the core's copy of its arithmetic and its parity tests: the compiled core's slice (ADR-019 G); until it lands docs/SYSTEM.md keeps the text |
| 199 | MomentumPrediction shapes and the meaning of a_p_u and a_p_v | OBL-S09-1 `CFD_Requirements::OBL_S09_1` (case VC-S09-1)<br>OBL-S12-5 `CFD_Requirements::OBL_S12_5` (case VC-S12-5) (boundary entries never written) |
| 199 | predict's two optional arguments (ECR-002 step 4): with mu_eff and wall_mu None | OBL-S14-1 `CFD_Requirements::OBL_S14_1` (case VC-S14-1)<br>OBL-S16-2 `CFD_Requirements::OBL_S16_2` (case VC-S16-2) (solver_staggered passes mu_eff only when given a field)<br>OBL-S17-1 `CFD_Requirements::OBL_S17_1` (case VC-S17-1) (the obstacle wall stencil only beside SOLID cells) |
| 199 | The transient argument (ADR-014 step 6a): with transient None | OBL-N04-1 `CFD_Requirements::OBL_N04_1` (case VC-N04-1) |
| 199 | scalar_scheme reads quick_face_values only, for the transport solver | OBL-S09-2 `CFD_Requirements::OBL_S09_2` (case VC-S09-2)<br>`CFD_Architecture::CleanRoomSimulation::schemeBorrowsQuickFaceValues` |
| 200 | \| turbulence.py \| solver_staggered (the coupled solve, ECR-002 step 6); core/ | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::turbulenceToFlowSolver`<br>the core's copy (`turbulence` and `walls`) and tests/test_core_turbulence.py: the compiled core's slice (ADR-019 G)<br>the tests named: VC-S14 `CFD_Verification::VC_S14_KEpsilon`, VC-S15 `CFD_Verification::VC_S15_Positive`, VC-S17 `CFD_Verification::VC_S17_WallFunctions` |
| 200 | TurbulenceState's fields (k, eps and the kinematic nu_t, [ny, nx], read-only | `CFD_Interfaces::TurbulenceState`, `CFD_Interfaces::TurbulenceState::positiveInAir`<br>OBL-S15-2 `CFD_Requirements::OBL_S15_2` (case VC-S15-2)<br>OBL-S14-2 `CFD_Requirements::OBL_S14_2` (case VC-S14-2) |
| 200 | TurbulenceConditions' fields, shapes and dtypes, built by the caller every step | OBL-S14-2 `CFD_Requirements::OBL_S14_2` (case VC-S14-2)<br>OBL-S17-2 `CFD_Requirements::OBL_S17_2` (case VC-S17-2) (a wall cell's eps held and production given together)<br>docstring: `src/turbulence.py`, `TurbulenceConditions` |
| 200 | step's two kinds of dt: None the per-cell pseudo-time step | OBL-S14-2 `CFD_Requirements::OBL_S14_2` (case VC-S14-2)<br>docstring: `src/turbulence.py`, `KEpsilonModel.step`, `KEpsilonModel.pseudo_time_step` |
| 200 | VARIANTS' values are the sourced ones (results/builder35/constants.md) | OBL-S14-3 `CFD_Requirements::OBL_S14_3` (case VC-S14-3), whose case is tests/test_turbulence.py::TestConstants<br>the code: `src/turbulence.py`, `VARIANTS` with the comment above it |
| 200 | TurbulenceBoundary (step 6): wall_viscosity returns wall_mu's layout | OBL-S17-2 `CFD_Requirements::OBL_S17_2` (case VC-S17-2)<br>docstring: `src/turbulence.py`, `TurbulenceBoundary`, `TurbulenceBoundary.wall_viscosity`, `TurbulenceBoundary.conditions`, `TurbulenceBoundary.initial_values` |
| 200 | KAPPA, E_WALL and Y_STAR_FLOOR are module constants | OBL-S17-2 `CFD_Requirements::OBL_S17_2` (case VC-S17-2)<br>`CFD_Interfaces::TurbulenceState::wallFloor`<br>the code: `src/turbulence.py`, `KAPPA`, `E_WALL`, `Y_STAR_FLOOR`; tests/couette_reference.py's copy and tests/test_turbulent_channel.py's check, named by VC-S17 `CFD_Verification::VC_S17_WallFunctions` |
| 202 | \| pressure.py \| solver_staggered; core/ (`pressure`, step 4b | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::flowSolverCorrectsPressure`<br>the core's copy and tests/test_core_pressure.py: the compiled core's slice (ADR-019 G); the scripts and the tests named are not parts |
| 202 | PressureCorrection shapes, the right-hand side formed directly from face velocities | OBL-S04-1 `CFD_Requirements::OBL_S04_1` (case VC-S04-1)<br>OBL-S08-2 `CFD_Requirements::OBL_S08_2` (case VC-S08-2) (outlet faces, the closed domain's projection and pin)<br>docstring: `src/pressure.py`, `PressureCorrection`, `PressureCorrector.correct` |
| 202 | the iteration count and reached_cap reported, flux_scale formed here | OBL-S08-1 `CFD_Requirements::OBL_S08_1` (case VC-S08-1)<br>docstring: `src/pressure.py`, `PressureCorrector` |
| 202 | The stop: pressure_rtol on the relative residual, RESIDUAL_FLOOR times flux_scale | OBL-S08-1 `CFD_Requirements::OBL_S08_1` (case VC-S08-1) |
| 202 | A change to the solve that moves saved fields beyond rounding raises PRESSURE_SOLVER_VERSION | OBL-S08-3 `CFD_Requirements::OBL_S08_3` (case VC-S08-3)<br>the code: `src/pressure.py`, `PRESSURE_SOLVER_VERSION`, `STAGGERED_METHODS`, `STAGGERED_METHOD` with the comments above them |
| 203 | \| multigrid.py \| pressure (multigrid_preconditioner); core/ | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::pressurePreconditionedByMultigrid`<br>the core's copy (`multigrid` and `dense`): the compiled core's slice (ADR-019 G); docs/reports/probe53/ is a record |
| 203 | Multigrid(coefficients, apply) and cycle(r) unchanged in shape; the coarse operators | OBL-S08-4 `CFD_Requirements::OBL_S08_4` (case VC-S08-4)<br>docstring: `src/multigrid.py`, `Multigrid`, `Multigrid.cycle`, `coarsen` |
| 203 | SMOOTHING_SWEEPS, SMOOTHER_FACTOR and COARSEST_CELLS change the iteration counts | the code: `src/multigrid.py`, `SMOOTHING_SWEEPS`, `SMOOTHER_FACTOR`, `COARSEST_CELLS` with the comments above them<br>OBL-S08-5 `CFD_Requirements::OBL_S08_5` (case VC-S08-5) (under jacobi nothing here runs) |
| 204 | \| solver_staggered.py \| face_velocities is the transport solver's input | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::flowToMarch` and `CFD_Architecture::CleanRoomSimulation::flowToRunFile`<br>the tests and the scripts named are not parts |
| 204 | The public shape: cell-centered [ny, nx] float64 contiguous returns | OBL-S05-1 `CFD_Requirements::OBL_S05_1` (case VC-S05-1) |
| 204 | Under the default velocity_step rule the stop is the residual below convergence_tol | OBL-S01-1 `CFD_Requirements::OBL_S01_1` (case VC-S01-1)<br>`CFD_Interfaces::ConvergenceRecord` (the residual series keeps that definition) |
| 204 | The harness records pressure_cap_hits in every row. converged and stop_reason | OBL-S01-1 `CFD_Requirements::OBL_S01_1` (case VC-S01-1)<br>the harness's row: tests/test_benchmark.py, which no case of this slice names: scripts/benchmark.py is not a part (docs/SYSTEM.md keeps the text) |
| 204 | face_velocities is None before the first solve and set at the end of every solve | OBL-S13-2 `CFD_Requirements::OBL_S13_2` (case VC-S13-2) |
| 204 | Since ADR-014 step 0 (prompt 60): flow_state and steady_checkpoint are set beside it | OBL-S05-2 `CFD_Requirements::OBL_S05_2` (case VC-S05-2)<br>`CFD_Interfaces::FlowState`<br>the march's and the run file's reading of the two meanings: `CFD_Architecture::CleanRoomSimulation::flowToMarch`, `CFD_Architecture::CleanRoomSimulation::flowToRunFile` |
| 204 | Since ADR-014 step 6a (prompt 67): solve_transient runs its own loop | OBL-N04-2 `CFD_Requirements::OBL_N04_2` (case VC-N04-2)<br>`CFD_Interfaces::FlowState` (its regime)<br>time_integration's tier-2 route: the scenarios slice (ADR-019 G) |
| 205 | \| stopping.py \| solver_staggered, scripts/stopping_probe.py | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::flowSolverAsksTheStoppingRule`; the scripts are not parts |
| 205 | IterationState's fields, which the solver hands its on_iteration callback | OBL-S01-3 `CFD_Requirements::OBL_S01_3` (case VC-S01-3)<br>docstring: `src/stopping.py`, `IterationState`<br>scripts/benchmark.py's WorkCounter: not a part |
| 205 | update(step, imbalance) answers converged only when the estimate, the worst imbalance | OBL-S01-2 `CFD_Requirements::OBL_S01_2` (case VC-S01-2)<br>docstring: `src/stopping.py`, `ErrorEstimateRule.update`, `ImbalanceSummary` |
| 205 | RATE_WINDOW stays a module constant. | the code: `src/stopping.py`, `RATE_WINDOW` with the comment above it |
| 205 | Since ECR-002 step 6 the version is the rule's | OBL-S01-3 `CFD_Requirements::OBL_S01_3` (case VC-S01-3)<br>`CFD_Interfaces::ConvergenceRecord` (ruleVersion)<br>the code: `src/stopping.py`, `RULE_VERSION_WITHOUT_E`, `RULE_VERSION_WITH_E`; the scripts that store it are not parts |
| 205 | update's viscosity_step is given exactly when the rule has a nu_scale. | OBL-S01-2 `CFD_Requirements::OBL_S01_2` (case VC-S01-2)<br>docstring: `src/stopping.py`, `ErrorEstimateRule.update` |
| 205 | window() and restore() (ADR-014 step 0) carry the rate fits' steps | OBL-S01-3 `CFD_Requirements::OBL_S01_3` (case VC-S01-3)<br>`CFD_Interfaces::ConvergenceRecord` (velocitySteps, viscositySteps) |
| 216 | \| forces.py \| time_integration (tier 2, step 6b); tests/test_forces.py | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::forcesToMarch` |
| 216 | ForceGauge reads the pressure of the live cell beside each face and the shear | OBL-N04-3 `CFD_Requirements::OBL_N04_3` (case VC-N04-3)<br>`CFD_Interfaces::ObstacleForceSeries` |
| 216 | ObstacleForces' signs (+x downstream, +y up) and the coefficients' 0.5 rho U^2 D | OBL-N04-3 `CFD_Requirements::OBL_N04_3` (case VC-N04-3)<br>`CFD_Interfaces::ObstacleForceSeries::coefficientsOverTheDynamicHead`<br>VAL-022's rows: the scenarios slice, whose tier 2 runs them (ADR-019 G) |
| 216 | strouhal's ten periods and its refusal are VAL-022's instrument. | OBL-N04-3 `CFD_Requirements::OBL_N04_3` (case VC-N04-3)<br>the code: `src/forces.py`, `STROUHAL_PERIODS` |

## 3.3 Cross-cutting concerns

| Lines | Opens | Destination |
|---|---|---|
| 220 | These concerns span multiple modules. | `CFD_Interfaces::FieldArray` (its documentation: every array item specializes it, the flow slice's new arrays included) |
| 222 | **Array conventions:** | `CFD_Interfaces::CellField` and `CFD_Interfaces::FieldArray`, as in the foundation's ledger; the flow solve's arrays `CFD_Interfaces::CellPressure`, `CFD_Interfaces::TurbulentKineticEnergy`, `CFD_Interfaces::DissipationRate`, `CFD_Interfaces::ResidualSeries`, `CFD_Interfaces::VelocityStepSeries`, `CFD_Interfaces::ViscosityStepSeries`, `CFD_Interfaces::ForceSeries` specialize it<br>`CFD_Interfaces::FlowState::finiteCopies` |
| 224 | **Unit system:** | `CFD_Interfaces::FieldArray::siUnits` (each new array's unit from the SI library: Pa, m^2/s^2, m^2/s^3, m/s, m^2/s, N/m) |
| 226 | **Coordinate system:** | `CFD_Interfaces::FieldArray::coordinateSystem`<br>`CFD_Interfaces::ObstacleForceSeries` (drag +x downstream, lift +y up) |

## 3.4 Components (generated)

| Lines | Opens | Destination |
|---|---|---|
| 237 | \| `src/boundary_staggered.py` \| | generated view: section 3.4 of docs/SYSTEM.md, from the module's docstring by `scripts/gen_system_map.py`; `CFD_Architecture::VelocityBoundary` (its documentation) |
| 238 | \| `src/boundary_vents.py` \| | generated view, as above; `CFD_Architecture::VentBoundary` (its documentation) |
| 244 | \| `src/forces.py` \| | generated view, as above; `CFD_Architecture::ObstacleForces` (its documentation) |
| 248 | \| `src/momentum.py` \| | generated view, as above; `CFD_Architecture::MomentumPredictor` (its documentation) |
| 250 | \| `src/multigrid.py` \| | generated view, as above; `CFD_Architecture::MultigridPreconditioner` (its documentation) |
| 253 | \| `src/pressure.py` \| | generated view, as above; `CFD_Architecture::PressureCorrection` (its documentation) |
| 257 | \| `src/solver_staggered.py` \| | generated view, as above; `CFD_Architecture::FlowSolver` (its documentation) |
| 260 | \| `src/stopping.py` \| | generated view, as above; `CFD_Architecture::StoppingRule` (its documentation) |
| 262 | \| `src/turbulence.py` \| | generated view, as above; `CFD_Architecture::TurbulenceModel` (its documentation) |

## 4 boundary_staggered.py

| Lines | Opens | Destination |
|---|---|---|
| 652 | ### boundary_staggered.py --> momentum, pressure, solver_staggered, turbulence | generated view: `System-model/generated/DSM.md`, from the `conditionsTo` interfaces of `CFD_Architecture::CleanRoomSimulation`<br>`CFD_Architecture::VelocityBoundary`<br>`CFD_Interfaces::VelocityConditionsPort` |
| 654 to 658 | Direct imposition on the staggered layout (REQ-S12). | `CFD_Interfaces::VelocityConditions`, `CFD_Interfaces::VelocityConditions::directOnTheFaces`<br>REQ-S12 `CFD_Requirements::REQ_S12`<br>docstring: `src/boundary_staggered.py`, the module's, `StaggeredBoundary` |
| 658 to 661 | Which segment covers each edge cell and corner is read from the registry's coverage_along | `CFD_Architecture::CleanRoomSimulation::coverageToVelocityBoundary`, `CFD_Architecture::CleanRoomSimulation::layoutToVelocityBoundary`<br>OBL-S12-3 `CFD_Requirements::OBL_S12_3` (case VC-S12-3)<br>OBL-S12.1-4 `CFD_Requirements::OBL_S12_1_4` (case VC-S12.1-4) |
| 664 to 670 | StaggeredBoundary: __init__(mesh: Mesh, config: SimConfig) | OBL-S12-1 `CFD_Requirements::OBL_S12_1` (case VC-S12-1)<br>`CFD_Interfaces::VelocityConditions` (u, v, prescribedU, prescribedV)<br>docstring: `src/boundary_staggered.py`, `StaggeredBoundary.apply_normal_velocity` |
| 671 to 675 | tangential_conditions() -> dict[edge, TangentialCondition] | OBL-S12-2 `CFD_Requirements::OBL_S12_2` (case VC-S12-2)<br>docstring: `src/boundary_staggered.py`, `StaggeredBoundary.tangential_conditions`, `TangentialCondition` |
| 676 to 679 | pressure_outlets() -> dict[edge, PressureOutletCondition] | OBL-S12-2 `CFD_Requirements::OBL_S12_2` (case VC-S12-2)<br>OBL-S18-1 `CFD_Requirements::OBL_S18_1` (case VC-S18-1) (has_pressure_outlet False with only fixed-flow outlets)<br>docstring: `src/boundary_staggered.py`, `StaggeredBoundary.pressure_outlets`, `StaggeredBoundary.has_pressure_outlet`, `PressureOutletCondition` |
| 680 to 687 | fixed_flow_velocities() -> dict[str, float] | OBL-S18-1 `CFD_Requirements::OBL_S18_1` (case VC-S18-1)<br>`CFD_Interfaces::VelocityConditions::fixedFlowResolved`<br>docstring: `src/boundary_staggered.py`, `StaggeredBoundary.fixed_flow_velocities` |
| 688 to 690 | get_inlet_flux(name) -> float | OBL-S12-3 `CFD_Requirements::OBL_S12_3` (case VC-S12-3)<br>docstring: `src/boundary_staggered.py`, `StaggeredBoundary.get_inlet_flux`, `StaggeredBoundary.get_total_inlet_flux`, `StaggeredBoundary.get_max_boundary_velocity` |
| 691 to 697 | wall_faces() -> dict[edge, EdgeWalls] | OBL-S17-2 `CFD_Requirements::OBL_S17_2` (case VC-S17-2) (the wall functions' faces)<br>OBL-S12-1 `CFD_Requirements::OBL_S12_1` (case VC-S12-1) (a SOLID edge cell a wall on every query)<br>`CFD_Interfaces::VelocityConditions::wallsAtZero`<br>docstring: `src/boundary_staggered.py`, `StaggeredBoundary.wall_faces`, `EdgeWalls` |
| 698 to 701 | # ADR-014 J, the equipment vents (step 0b) | OBL-S12.1-7 `CFD_Requirements::OBL_S12_1_7` (case VC-S12.1-7)<br>`CFD_Architecture::CleanRoomSimulation::ventsToVelocityBoundary`<br>docstring: `src/boundary_staggered.py`, `StaggeredBoundary.vent_runs`, `StaggeredBoundary.vent_faces` |
| 702 to 708 | apply_normal_velocity also writes every vent face's normal velocity | OBL-S12-4 `CFD_Requirements::OBL_S12_4` (case VC-S12-4)<br>OBL-S12-3 `CFD_Requirements::OBL_S12_3` (case VC-S12-3) (the sums and the largest velocity count a discharge)<br>`CFD_Interfaces::VelocityConditions::balancedOnTheFaces`<br>the code: `src/config.py`, `MESH_BALANCE_TOLERANCE`, `BALANCE_TOLERANCE` with the comments above them |

## 4 boundary_vents.py

| Lines | Opens | Destination |
|---|---|---|
| 711 | ### boundary_vents.py --> boundary_staggered, boundary_concentration, scenarios, turbulence | generated view: `System-model/generated/DSM.md`, from the `ventsTo` interfaces of `CFD_Architecture::CleanRoomSimulation` and `CFD_Architecture::CleanRoomSimulation::scenariosCheckTheVents`<br>`CFD_Architecture::VentBoundary` |
| 713 to 716 | ADR-014 J's vent faces (step 0b), in their own module since step 2 | `CFD_Architecture::VentBoundary` (its documentation: it reads the mesh and the registry and no field)<br>docstring: `src/boundary_vents.py`, the module's<br>archive only (where it was before): boundary_staggered until ADR-014 step 2 (review 61 S2); the text itself is docs/SYSTEM.md at 5b0e827 until the document is archived |
| 719 to 723 | vent_runs(mesh, config, registry) -> list[VentRun] | OBL-S12.1-7 `CFD_Requirements::OBL_S12_1_7` (case VC-S12.1-7)<br>docstring: `src/boundary_vents.py`, `vent_runs`, `VentRun`, `VentRun.normal`, `VentRun.is_inlet` |
| 724 to 725 | raises ValueError when a vent covers no face of the mesh | OBL-S12-4 `CFD_Requirements::OBL_S12_4` (case VC-S12-4)<br>`CFD_Interfaces::VelocityConditions::balancedOnTheFaces` |
| 726 to 728 | vent_face_masks(mesh, runs) -> VentFaces | OBL-S12.1-7 `CFD_Requirements::OBL_S12_1_7` (case VC-S12.1-7)<br>docstring: `src/boundary_vents.py`, `vent_face_masks`, `VentFaces`, `VentFaces.any` |

## 4 momentum.py

| Lines | Opens | Destination |
|---|---|---|
| 731 | ### momentum.py --> pressure, solver_staggered, scalar_scheme (quick_face_values) | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::pressureReadsThePrediction`, `CFD_Architecture::CleanRoomSimulation::flowSolverPredictsMomentum` and `CFD_Architecture::CleanRoomSimulation::schemeBorrowsQuickFaceValues`<br>`CFD_Architecture::MomentumPredictor` |
| 733 to 738 | Momentum predictor on the staggered layout (REQ-S07, REQ-S09, REQ-S14) | `CFD_Architecture::MomentumPredictor` (its documentation)<br>OBL-S09-3 `CFD_Requirements::OBL_S09_3` (case VC-S09-3)<br>docstring: `src/momentum.py`, the module's, `MomentumPredictor` |
| 738 to 741 | Since ECR-002 step 4 (2026-10-08) it takes an optional cell viscosity field | OBL-S14-1 `CFD_Requirements::OBL_S14_1` (case VC-S14-1)<br>OBL-S17-1 `CFD_Requirements::OBL_S17_1` (case VC-S17-1) |
| 741 to 747 | Since step 0b of ADR-014 (2026-10-16) a vent face | OBL-S12-5 `CFD_Requirements::OBL_S12_5` (case VC-S12-5) |
| 750 to 752 | quick_face_values(phi, nodes, left, faces, positive) -> face values | OBL-S09-2 `CFD_Requirements::OBL_S09_2` (case VC-S09-2)<br>docstring: `src/momentum.py`, `quick_face_values` |
| 753 to 757 | MomentumPredictor: __init__(mesh: Mesh, config: SimConfig, boundary: StaggeredBoundary) | `CFD_Architecture::CleanRoomSimulation::conditionsToMomentum`<br>OBL-S09-1 `CFD_Requirements::OBL_S09_1` (case VC-S09-1)<br>docstring: `src/momentum.py`, `MomentumPredictor.momentum_coefficients`, `MomentumCoefficients` |
| 758 to 770 | predict(u, v, p, mu_eff=None, wall_mu=None, transient=None) -> MomentumPrediction | OBL-N04-1 `CFD_Requirements::OBL_N04_1` (case VC-N04-1)<br>docstring: `src/momentum.py`, `MomentumPredictor.predict`<br>the code: `src/momentum.py`, `IMPLICIT_EULER_WEIGHTS`, `BDF2_WEIGHTS`<br>archive only (the probe it reproduces): docs/reports/probe59/cylinder59.py's ImplicitEulerPredictor |
| 771 to 786 | mu_eff: dynamic effective viscosity per cell, Pa s, [ny, nx] float64 | OBL-S14-1 `CFD_Requirements::OBL_S14_1` (case VC-S14-1)<br>OBL-S14-4 `CFD_Requirements::OBL_S14_4` (case VC-S14-4) (the coupled solve passes the wall functions' viscosity)<br>docstring: `src/momentum.py`, `MomentumPredictor.predict` |
| 787 to 792 | u_star [ny, nx+1], v_star [ny+1, nx]: boundary columns and rows are | OBL-S09-1 `CFD_Requirements::OBL_S09_1` (case VC-S09-1)<br>docstring: `src/momentum.py`, `MomentumPrediction` |
| 793 to 796 | stencil_viscosity(mu_eff) -> {"u": ndarray, "v": ndarray} | OBL-S14-1 `CFD_Requirements::OBL_S14_1` (case VC-S14-1)<br>docstring: `src/momentum.py`, `MomentumPredictor.stencil_viscosity` |
| 797 to 799 | Reads tangential_conditions for the wall values and wall distances | OBL-S12-5 `CFD_Requirements::OBL_S12_5` (case VC-S12-5)<br>`CFD_Architecture::CleanRoomSimulation::conditionsToMomentum` |
| 800 to 804 | Obstacle faces: a tangential unknown whose transverse neighbour bounds a | OBL-S17-1 `CFD_Requirements::OBL_S17_1` (case VC-S17-1) |
| 805 to 808 | p is the solver's pressure. With the turbulence model on (step 6) | `CFD_Interfaces::FlowState` (p: the modified pressure with the turbulence model on)<br>docstring: `src/momentum.py`, `MomentumPredictor.predict`<br>the decision not to build a datum correction: ADR-012 (Alex, 2026-10-08) |

## 4 pressure.py

| Lines | Opens | Destination |
|---|---|---|
| 811 | ### pressure.py --> solver_staggered; scripts/benchmark.py and tests/test_constancy.py | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::flowSolverCorrectsPressure`; the scripts and the tests named are not parts<br>`CFD_Architecture::PressureCorrection` |
| 813 to 820 | Pressure correction on the staggered layout (REQ-S04; REQ-S08 as amended | `CFD_Architecture::PressureCorrection` (its documentation)<br>OBL-S04-1 `CFD_Requirements::OBL_S04_1` (case VC-S04-1)<br>OBL-S08-2 `CFD_Requirements::OBL_S08_2` (case VC-S08-2)<br>docstring: `src/pressure.py`, the module's |
| 820 to 824 | The solve is conjugate gradients, from p' = 0, to a relative residual | OBL-S08-1 `CFD_Requirements::OBL_S08_1` (case VC-S08-1)<br>OBL-S08-5 `CFD_Requirements::OBL_S08_5` (case VC-S08-5)<br>`CFD_Architecture::CleanRoomSimulation::pressurePreconditionedByMultigrid` |
| 824 to 829 | Built 2026-10-06; the departures from ADR-013 D's draft | OBL-S08-2 `CFD_Requirements::OBL_S08_2` (case VC-S08-2) (the open domain's refusal)<br>docstring: `src/pressure.py`, `apply_operator`, `conjugate_gradient`, `ConjugateGradientResult`, `PressureCorrector`<br>archive only (when it was built and how it departed from the draft): ADR-013 |
| 832 to 839 | PRESSURE_SOLVER_VERSION = 3 | OBL-S08-3 `CFD_Requirements::OBL_S08_3` (case VC-S08-3)<br>the code: `src/pressure.py`, `PRESSURE_SOLVER_VERSION`, `STAGGERED_METHODS`, `STAGGERED_METHOD` with the comments above them |
| 840 to 845 | RESIDUAL_FLOOR = 1e-13 | OBL-S08-1 `CFD_Requirements::OBL_S08_1` (case VC-S08-1)<br>the code: `src/pressure.py`, `RESIDUAL_FLOOR`, `ZERO_SCALE`, `PRESSURE_BLAS_THREADS` with the comments above them; requirements.txt (threadpoolctl) |
| 846 to 848 | apply_operator(coefficients, x) -> [ny, nx] | docstring: `src/pressure.py`, `apply_operator` |
| 849 to 855 | jacobi_preconditioner(coefficients) -> Callable | OBL-S08-5 `CFD_Requirements::OBL_S08_5` (case VC-S08-5)<br>docstring: `src/pressure.py`, `jacobi_preconditioner`, `multigrid_preconditioner` |
| 856 to 868 | conjugate_gradient(apply, precondition, f, rtol, floor, max_iter) | OBL-S08-1 `CFD_Requirements::OBL_S08_1` (case VC-S08-1)<br>docstring: `src/pressure.py`, `conjugate_gradient` |
| 869 to 872 | ConjugateGradientResult: x, iterations: int, reached_cap: bool, | docstring: `src/pressure.py`, `ConjugateGradientResult` |
| 873 to 883 | PressureCorrector: __init__(mesh: Mesh, config: SimConfig, boundary: StaggeredBoundary) | OBL-S08-2 `CFD_Requirements::OBL_S08_2` (case VC-S08-2)<br>`CFD_Architecture::CleanRoomSimulation::conditionsToPressure`, `CFD_Architecture::CleanRoomSimulation::configToPressure`<br>docstring: `src/pressure.py`, `PressureCorrector` |
| 884 | mass_imbalance(u, v) -> [ny, nx] | OBL-S04-1 `CFD_Requirements::OBL_S04_1` (case VC-S04-1)<br>docstring: `src/pressure.py`, `PressureCorrector.mass_imbalance` |
| 885 to 889 | coefficients(a_p_u, a_p_v) -> PressureCoefficients | OBL-S08-2 `CFD_Requirements::OBL_S08_2` (case VC-S08-2)<br>docstring: `src/pressure.py`, `PressureCorrector.coefficients`, `PressureCoefficients` |
| 890 to 906 | correct(prediction: MomentumPrediction, p) -> PressureCorrection | OBL-S08-1 `CFD_Requirements::OBL_S08_1` (case VC-S08-1)<br>OBL-S08-2 `CFD_Requirements::OBL_S08_2` (case VC-S08-2)<br>`CFD_Architecture::CleanRoomSimulation::pressureReadsThePrediction`<br>docstring: `src/pressure.py`, `PressureCorrector.correct`, `PressureCorrection` |
| 907 to 908 | The residual b + A p' is the corrected faces' mass imbalance cell by | OBL-S04-1 `CFD_Requirements::OBL_S04_1` (case VC-S04-1) |

## 4 multigrid.py

| Lines | Opens | Destination |
|---|---|---|
| 911 | ### multigrid.py --> pressure | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::pressurePreconditionedByMultigrid`<br>`CFD_Architecture::MultigridPreconditioner` |
| 913 to 920 | Additive-correction multigrid (Hutchinson and Raithby 1986) as the | `CFD_Architecture::MultigridPreconditioner` (its documentation)<br>OBL-S08-5 `CFD_Requirements::OBL_S08_5` (case VC-S08-5) (the key selects it)<br>docstring: `src/multigrid.py`, the module's<br>archive only (when it was built and made the default): ADR-013 decision 1 and prompts 53 and 54 |
| 923 to 928 | COARSEST_CELLS = 64 | the code: `src/multigrid.py`, `COARSEST_CELLS`, `SMOOTHING_SWEEPS`, `SMOOTHER_FACTOR`, `DOMINANCE_TOLERANCE` with the comments above them |
| 929 to 931 | FivePointCoefficients # Protocol: a_p, a_e, a_w, a_n, a_s [ny, nx] | docstring: `src/multigrid.py`, `FivePointCoefficients`, `Level` |
| 932 to 941 | Multigrid(coefficients, apply) | OBL-S08-4 `CFD_Requirements::OBL_S08_4` (case VC-S08-4)<br>docstring: `src/multigrid.py`, `Multigrid`, `Multigrid.cycle` |
| 942 to 948 | coarsen(c, active) -> (coarse c of c's type, coarse active) | OBL-S08-4 `CFD_Requirements::OBL_S08_4` (case VC-S08-4)<br>docstring: `src/multigrid.py`, `coarsen`, `restrict`, `add_prolonged` |

## 4 solver_staggered.py

| Lines | Opens | Destination |
|---|---|---|
| 951 | ### solver_staggered.py --> tests/test_constancy.py, tests/test_conservation.py | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::flowToMarch` and `CFD_Architecture::CleanRoomSimulation::flowToRunFile`; the tests and the scripts named are not parts<br>`CFD_Architecture::FlowSolver`<br>`CFD_Interfaces::FlowStatePort` |
| 953 to 960 | Steady SIMPLE on the staggered layout, the solver of record | REQ-S05 `CFD_Requirements::REQ_S05`<br>`CFD_Architecture::FlowSolver` (its documentation)<br>`CFD_Architecture::CleanRoomSimulation::flowSolverPredictsMomentum`, `CFD_Architecture::CleanRoomSimulation::flowSolverCorrectsPressure`<br>docstring: `src/solver_staggered.py`, the module's<br>archive only (the collocated solver's retirement, ADR-010): docs/SYSTEM.md section 4, Retired modules |
| 963 to 966 | FlowState(u, v, p, k=None, eps=None, nu_t=None, stop_reason=None, outer=0) | `CFD_Interfaces::FlowState`, `CFD_Interfaces::FlowState::finiteCopies`<br>docstring: `src/solver_staggered.py`, `FlowState` |
| 967 to 969 | SteadyCheckpoint(state, residual_history, velocity_steps, viscosity_steps, | OBL-S05-2 `CFD_Requirements::OBL_S05_2` (case VC-S05-2)<br>`CFD_Interfaces::ConvergenceRecord::oneResidualPerOuterIteration` (the convergence record holds the checkpoint's series)<br>docstring: `src/solver_staggered.py`, `SteadyCheckpoint` |
| 970 to 971 | CAP_STOP = "max_simple_iter" | `CFD_Interfaces::FlowState` (stopReason)<br>the code: `src/solver_staggered.py`, `CAP_STOP`, `STOP_REASONS`<br>docstring: `src/solver_staggered.py`, `rule_version` |
| 973 to 984 | StaggeredSolver: __init__(mesh: Mesh, config: SimConfig, boundary: StaggeredBoundary) | OBL-S05-1 `CFD_Requirements::OBL_S05_1` (case VC-S05-1)<br>OBL-S16-2 `CFD_Requirements::OBL_S16_2` (case VC-S16-2)<br>`CFD_Interfaces::EddyViscosity`<br>docstring: `src/solver_staggered.py`, `StaggeredSolver`, `StaggeredSolver.solve_steady` |
| 985 to 994 | With the turbulence section (ECR-002 step 6, ADR-012 D's note | OBL-S14-4 `CFD_Requirements::OBL_S14_4` (case VC-S14-4)<br>OBL-S15-2 `CFD_Requirements::OBL_S15_2` (case VC-S15-2) (the positivity error names the outer iteration)<br>`CFD_Architecture::CleanRoomSimulation::turbulenceToFlowSolver`, `CFD_Interfaces::TurbulenceState`<br>docstring: `src/solver_staggered.py`, `StaggeredSolver` |
| 995 to 1016 | Built in ADR-014 step 0 (prompt 60): | OBL-S05-2 `CFD_Requirements::OBL_S05_2` (case VC-S05-2)<br>docstring: `src/solver_staggered.py`, `StaggeredSolver.solve_steady`<br>archive only (the probe it reproduces): docs/reports/probe59/warm59.py |
| 1017 to 1027 | A solve whose fields went non-finite does not raise | OBL-S05-2 `CFD_Requirements::OBL_S05_2` (case VC-S05-2)<br>`CFD_Interfaces::FlowState::stoppedByItsRule` (no state of a diverged solve)<br>docstring: `src/solver_staggered.py`, `StaggeredSolver` (Attributes: flow_state, steady_checkpoint) |
| 1028 to 1040 | Built in ADR-014 step 3 (prompt 63): | OBL-S05-2 `CFD_Requirements::OBL_S05_2` (case VC-S05-2), whose case names tests/test_warm_start.py::TestPeriodicCheckpoint<br>docstring: `src/solver_staggered.py`, `StaggeredSolver.solve_steady`, `SteadyCheckpoint`<br>the writer the march hands it: REQ-T20 `CFD_Requirements::REQ_T20` (the run file's checkpoint) |
| 1041 to 1043 | rule_version: int \| None # read-only: 3, 5 with the turbulence | OBL-S01-3 `CFD_Requirements::OBL_S01_3` (case VC-S01-3)<br>`CFD_Interfaces::ConvergenceRecord` (ruleVersion)<br>docstring: `src/solver_staggered.py`, `StaggeredSolver.rule_version` |
| 1044 to 1062 | on_iteration: Callable[[IterationState], None] \| None | OBL-S05-1 `CFD_Requirements::OBL_S05_1` (case VC-S05-1)<br>OBL-S01-1 `CFD_Requirements::OBL_S01_1` (case VC-S01-1) (converged and stop_reason)<br>`CFD_Interfaces::ConvergenceRecord` (residuals)<br>docstring: `src/solver_staggered.py`, `StaggeredSolver` (Attributes), `StaggeredSolver.flux_scale` |
| 1063 to 1068 | face_velocities: FaceVelocities \| None # ADR-011 A (REQ-S13) | OBL-S13-2 `CFD_Requirements::OBL_S13_2` (case VC-S13-2)<br>`CFD_Interfaces::FaceVelocities::imbalanceBounded` |
| 1069 to 1093 | solve_transient(dt, t_end, *, initial, step_tol, step_cap, on_step=None, | OBL-N04-2 `CFD_Requirements::OBL_N04_2` (case VC-N04-2)<br>`CFD_Interfaces::FlowState` (regime, stopReason)<br>docstring: `src/solver_staggered.py`, `StaggeredSolver.solve_transient`, `TransientStepError`<br>the code: `src/solver_staggered.py`, `TRANSIENT_STOP` |
| 1094 to 1098 | solve_transient(..., initial=None, resume=None): exactly one | OBL-N04-2 `CFD_Requirements::OBL_N04_2` (case VC-N04-2)<br>docstring: `src/solver_staggered.py`, `TransientResume` |
| 1099 to 1106 | TransientStep(step, t, scheme, outer, residual_history, worst_imbalance, | OBL-N04-2 `CFD_Requirements::OBL_N04_2` (case VC-N04-2)<br>docstring: `src/solver_staggered.py`, `TransientStep`<br>the harness's work count: scripts/benchmark.py is not a part |
| 1107 to 1112 | Walls and inlets are written once by apply_normal_velocity and never | OBL-S12-5 `CFD_Requirements::OBL_S12_5` (case VC-S12-5), whose case names tests/test_solver_staggered.py::TestVents<br>OBL-S05-1 `CFD_Requirements::OBL_S05_1` (case VC-S05-1) (the residual over the reference velocity)<br>docstring: `src/solver_staggered.py`, the module's |
| 1113 to 1117 | Stop under velocity_step (default): residual < convergence_tol | OBL-S01-1 `CFD_Requirements::OBL_S01_1` (case VC-S01-1) |
| 1117 to 1127 | Under error_estimate: ErrorEstimateRule fed the largest change in m/s | OBL-S01-2 `CFD_Requirements::OBL_S01_2` (case VC-S01-2)<br>OBL-S14-4 `CFD_Requirements::OBL_S14_4` (case VC-S14-4) (the eddy viscosity's step and scale)<br>`CFD_Architecture::CleanRoomSimulation::flowSolverAsksTheStoppingRule`<br>`CFD_Interfaces::ConvergenceRecord` (readings) |

## 4 stopping.py

| Lines | Opens | Destination |
|---|---|---|
| 1130 | ### stopping.py --> solver_staggered; scripts/benchmark.py, scripts/self_convergence.py | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::flowSolverAsksTheStoppingRule`; the scripts are not parts<br>`CFD_Architecture::StoppingRule` |
| 1132 to 1138 | The error_estimate stopping rule, with no solver dependency | `CFD_Architecture::StoppingRule` (its documentation)<br>REQ-S01 `CFD_Requirements::REQ_S01`, REQ-S04 `CFD_Requirements::REQ_S04` (their clarifications are in their rationales)<br>docstring: `src/stopping.py`, the module's<br>archive only (where IterationState was before): the retired collocated solver's module |
| 1141 to 1150 | IterationState: # frozen, eq=False: identity only | OBL-S01-3 `CFD_Requirements::OBL_S01_3` (case VC-S01-3)<br>docstring: `src/stopping.py`, `IterationState` |
| 1151 to 1154 | ImbalanceSummary: # frozen, keyword-only, read by name | OBL-S01-2 `CFD_Requirements::OBL_S01_2` (case VC-S01-2)<br>`CFD_Interfaces::ConvergenceRecord` (readings: worst, absolute_sum, signed_sum)<br>docstring: `src/stopping.py`, `ImbalanceSummary` |
| 1155 to 1157 | viscosity_scale(nu: float, nu_t: ndarray, fluid: ndarray) -> float | OBL-S14-4 `CFD_Requirements::OBL_S14_4` (case VC-S14-4)<br>docstring: `src/stopping.py`, `viscosity_scale` |
| 1158 to 1166 | ErrorEstimateRule: __init__(velocity_scale, flux_scale, iteration_error_tol | OBL-S01-2 `CFD_Requirements::OBL_S01_2` (case VC-S01-2)<br>OBL-S01-3 `CFD_Requirements::OBL_S01_3` (case VC-S01-3) (the version)<br>docstring: `src/stopping.py`, `ErrorEstimateRule`, `ErrorEstimateRule.version` |
| 1167 to 1185 | update(step: float, imbalance: Callable[[], ImbalanceSummary], | OBL-S01-2 `CFD_Requirements::OBL_S01_2` (case VC-S01-2)<br>docstring: `src/stopping.py`, `ErrorEstimateRule.update` |
| 1186 to 1188 | estimate_history: list[float] # (a)'s left side per step | `CFD_Interfaces::ConvergenceRecord` (readings: the last estimate of each)<br>docstring: `src/stopping.py`, `ErrorEstimateRule` (Attributes) |
| 1189 to 1196 | window() -> (tuple[float, ...], tuple[float, ...]) | OBL-S01-3 `CFD_Requirements::OBL_S01_3` (case VC-S01-3)<br>`CFD_Interfaces::ConvergenceRecord` (velocitySteps, viscositySteps)<br>docstring: `src/stopping.py`, `ErrorEstimateRule.window`, `ErrorEstimateRule.restore` |
| 1197 to 1200 | RATE_WINDOW = 100 # module constant, not configuration | the code: `src/stopping.py`, `RATE_WINDOW`, `RULE_VERSION_WITHOUT_E`, `RULE_VERSION_WITH_E` with the comments above them<br>OBL-S01-3 `CFD_Requirements::OBL_S01_3` (case VC-S01-3) (read through the solver) |

## 4 turbulence.py

| Lines | Opens | Destination |
|---|---|---|
| 1343 | ### turbulence.py --> solver_staggered; tests/test_turbulence.py | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::turbulenceToFlowSolver`; the tests named are VC-S14's, VC-S15's and VC-S17's<br>`CFD_Architecture::TurbulenceModel`<br>`CFD_Interfaces::TurbulenceStatePort` |
| 1345 to 1354 | Built in ECR-002 step 1 (prompt 35) from ADR-012 A and C | `CFD_Architecture::TurbulenceModel` (its documentation)<br>`CFD_Architecture::CleanRoomSimulation::schemeToTurbulence`<br>OBL-S14-2 `CFD_Requirements::OBL_S14_2` (case VC-S14-2), whose case names tests/test_turbulence.py::TestTerms and TestAdvectionScheme<br>OBL-S15-2 `CFD_Requirements::OBL_S15_2` (case VC-S15-2) (nothing is clipped)<br>docstring: `src/turbulence.py`, the module's |
| 1354 to 1360 | Strain: du/dx and dv/dy face differences, du/dy and dv/dx at the four corners | OBL-S14-2 `CFD_Requirements::OBL_S14_2` (case VC-S14-2), whose case names tests/test_turbulence.py::TestStrain<br>docstring: `src/turbulence.py`, `KEpsilonModel.strain_squared`, `KEpsilonModel.terms` |
| 1360 to 1362 | Constants sourced in results/builder35/constants.md | OBL-S14-3 `CFD_Requirements::OBL_S14_3` (case VC-S14-3)<br>the code: `src/turbulence.py`, `VARIANTS` with the comment above it<br>Alex's decision on RNG's C_mu: ECR-002 (2026-10-05) |
| 1364 to 1367 | Departures from ADR-012 I's draft: 1. The shared scheme is `scalar_scheme.py` | `CFD_Architecture::CleanRoomSimulation::schemeToTurbulence` (the flow side reads the shared scheme, never the particle solver)<br>archive only (the departure from the draft): ADR-012 I |
| 1368 to 1374 | 2. The boundary values are a TurbulenceConditions the caller builds | OBL-S14-2 `CFD_Requirements::OBL_S14_2` (case VC-S14-2)<br>`CFD_Architecture::CleanRoomSimulation::conditionsToTurbulence` (the edges' tangential velocities from the velocity boundary)<br>docstring: `src/turbulence.py`, `TurbulenceConditions`, `KEpsilonModel.initial` |
| 1375 to 1377 | 4. The face diffusivity is ADR-012 F's harmonic mean | OBL-S17-2 `CFD_Requirements::OBL_S17_2` (case VC-S17-2) (the wall cell's eps held)<br>docstring: `src/turbulence.py`, `KEpsilonModel.step`<br>REQ-T13 `CFD_Requirements::REQ_T13` (ADR-012 F's one rule for the transport diffusivity) |
| 1378 to 1382 | 5. `wall_viscosity` is not a KEpsilonModel method. | OBL-S17-2 `CFD_Requirements::OBL_S17_2` (case VC-S17-2)<br>docstring: `src/turbulence.py`, `TurbulenceBoundary` |
| 1385 to 1388 | VariantConstants: # frozen: c_mu, c_1, c_2, sigma_k, sigma_e, eta_0, beta | OBL-S14-3 `CFD_Requirements::OBL_S14_3` (case VC-S14-3)<br>OBL-S15-2 `CFD_Requirements::OBL_S15_2` (case VC-S15-2) (PositivityError's least value)<br>docstring: `src/turbulence.py`, `VariantConstants`, `PositivityError` |
| 1389 to 1393 | TurbulenceState: # frozen, eq=False; [ny, nx] float64, read-only | `CFD_Interfaces::TurbulenceState`, `CFD_Interfaces::TurbulenceState::positiveInAir`<br>OBL-S14-2 `CFD_Requirements::OBL_S14_2` (case VC-S14-2)<br>docstring: `src/turbulence.py`, `TurbulenceState` |
| 1394 to 1403 | TurbulenceConditions: # frozen, eq=False; built by the caller for each step | OBL-S14-2 `CFD_Requirements::OBL_S14_2` (case VC-S14-2)<br>docstring: `src/turbulence.py`, `TurbulenceConditions`, `TurbulenceConditions.uniform`, `StepTerms` |
| 1404 to 1418 | KEpsilonModel: __init__(mesh, config) | OBL-S14-2 `CFD_Requirements::OBL_S14_2` (case VC-S14-2)<br>docstring: `src/turbulence.py`, `KEpsilonModel`, `KEpsilonModel.initial`, `KEpsilonModel.state`, `KEpsilonModel.eddy_viscosity`, `KEpsilonModel.pseudo_time_step` |
| 1419 to 1430 | step(state, faces: FaceVelocities, conditions: TurbulenceConditions, dt=None) | OBL-S15-2 `CFD_Requirements::OBL_S15_2` (case VC-S15-2)<br>OBL-S14-2 `CFD_Requirements::OBL_S14_2` (case VC-S14-2)<br>docstring: `src/turbulence.py`, `KEpsilonModel.step` |
| 1431 to 1439 | # ECR-002 step 6 (ADR-012 B and C): the wall functions | OBL-S17-2 `CFD_Requirements::OBL_S17_2` (case VC-S17-2)<br>`CFD_Interfaces::TurbulenceState::wallFloor`<br>docstring: `src/turbulence.py`, `log_law_floor`, `wall_viscosity`, `inflow_values` |
| 1440 to 1448 | TurbulenceBoundary: __init__(mesh, config, boundary: StaggeredBoundary) | OBL-S17-2 `CFD_Requirements::OBL_S17_2` (case VC-S17-2), whose case names tests/test_wall_functions.py::TestWallFaceSelection<br>OBL-S12.1-7 `CFD_Requirements::OBL_S12_1_7` (case VC-S12.1-7), which names tests/test_wall_functions.py::TestVents<br>`CFD_Architecture::CleanRoomSimulation::ventsToTurbulence` |
| 1449 to 1465 | wall_faces: dict["u" \| "v", ndarray] # bool [ny+1, nx+1], read-only | OBL-S17-2 `CFD_Requirements::OBL_S17_2` (case VC-S17-2)<br>docstring: `src/turbulence.py`, `TurbulenceBoundary.wall_viscosity`, `TurbulenceBoundary.conditions`, `TurbulenceBoundary.initial_values`<br>archive only (the inlet scale removed on 2026-10-16): ADR-014 I |

## 4 forces.py

| Lines | Opens | Destination |
|---|---|---|
| 2301 | ### forces.py --> tests/test_forces.py (time_integration's tier 2 | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::forcesToMarch`<br>`CFD_Architecture::ObstacleForces`<br>`CFD_Interfaces::ObstacleForcePort` |
| 2303 to 2311 | The force on a named obstacle and the Strouhal number of its lift | OBL-N04-3 `CFD_Requirements::OBL_N04_3` (case VC-N04-3)<br>`CFD_Interfaces::ObstacleForceSeries`<br>docstring: `src/forces.py`, the module's |
| 2314 to 2322 | ObstacleForces(fx_pressure, fx_viscous, fy_pressure, fy_viscous) | OBL-N04-3 `CFD_Requirements::OBL_N04_3` (case VC-N04-3)<br>`CFD_Interfaces::ObstacleForceSeries::coefficientsOverTheDynamicHead`<br>docstring: `src/forces.py`, `ObstacleForces`, `ForceGauge`, `ForceGauge.forces`, `ForceGauge.coefficients` |
| 2323 to 2332 | STROUHAL_PERIODS = 10 | OBL-N04-3 `CFD_Requirements::OBL_N04_3` (case VC-N04-3)<br>`CFD_Interfaces::ObstacleForceSeries` (strouhal), `CFD_Interfaces::ObstacleForceSeries::spectralCheck`<br>the code: `src/forces.py`, `STROUHAL_PERIODS`<br>docstring: `src/forces.py`, `strouhal`, `StrouhalReading` |

## The convergence record (REQ-V04)

REQ-V04 has no row in `docs/SYSTEM.md` (the model is its only copy). What this slice built for it
is `CFD_Interfaces::ConvergenceRecord`, carried by `CFD_Interfaces::FlowStatePort` through
`CFD_Architecture::CleanRoomSimulation::flowToRunFile`, and verified by VC-V04
`CFD_Verification::VC_V04_ConvergenceOnRecord` and VC-V04-M
`CFD_Verification::VC_V04_CoreAndDevice`. The code that writes and reads it, and the
docstrings that state it, are listed in `docs/reports/model_slice_flow.md`.
