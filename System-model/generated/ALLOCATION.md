<!-- GENERATED from System-model/*.sysml (model hash e679f07f6fe77cf3). Do not edit by hand. -->
# Allocation of the physical parts to the functions

- Model: `System-model/` (00_types.sysml, 01_context.sysml, 02_interfaces.sysml, 03_architecture.sysml, 03_logical.sysml, 04_behavior.sysml, 05_requirements.sysml, 06_verification.sysml, 07_views.sysml)
- Model hash: `e679f07f6fe77cf3`
- Regenerate: `scripts/sysml.ps1 all` (Windows) or `bash scripts/sysml_wsl.sh all` (WSL2)

The logical layer (`CFD_Logical::CleanRoomTool`, prompt 115): what the system does, independent of the code that does it. Each part of the system (`CFD_Architecture::CleanRoomSimulation`) is allocated to a function; a capability is satisfied by a function, a design constraint by a part (`docs/model_migration/logical_layer.md`).

## Functions by physical part

| Part | Module | carryTheParticles | defineTheRoom | recordAndPresent | representTheRoomOnAGrid | runAScenario | solveTheAirflow | supportDecisions | watchTheSensors |
|---|---|---|---|---|---|---|---|---|---|
| boundary_concentration | `src/boundary_concentration.py` | X |  |  |  |  |  |  |  |
| config | `src/config.py` |  | X |  |  |  |  |  |  |
| decision_page | `site/decision_tools/decision.js` |  |  |  |  |  |  | X |  |
| decision_reference | `src/decision_reference.py` |  |  |  |  |  |  | X |  |
| io_manager | `src/io_manager.py` |  |  | X |  |  |  |  |  |
| mesh | `src/mesh.py` |  |  |  | X |  |  |  |  |
| monitor | `src/monitor.py` |  |  |  |  |  |  |  | X |
| particles | `src/particles.py` | X |  |  |  |  |  |  |  |
| release_batch | `src/release_batch.py` |  |  |  |  |  |  | X |  |
| scalar_scheme | `src/scalar_scheme.py` | X |  |  |  |  |  |  |  |
| scenarios | `src/scenarios.py` |  | X |  |  |  |  |  |  |
| solver_staggered | `src/solver_staggered.py` |  |  |  |  |  | X |  |  |
| solver_transport | `src/solver_transport.py` | X |  |  |  |  |  |  |  |
| time_integration | `src/time_integration.py` |  |  |  |  | X |  |  |  |

## Each function

| Function | Parts allocated | Pending modules | Connected from | Satisfies |
|---|---|---|---|---|
| carryTheParticles | boundary_concentration, particles, scalar_scheme, solver_transport | - | defineTheRoom, representTheRoomOnAGrid, runAScenario, solveTheAirflow | REQ-T01, REQ-T02, REQ-T03, REQ-T04, REQ-T05, REQ-T07, REQ-T08, REQ-T09, REQ-T10, REQ-T11, REQ-T12, REQ-T13, REQ-T14, REQ-T15, OBL-S12.1-1, OBL-T01-1, OBL-T01-2, OBL-T01-3, OBL-T01-4, OBL-T01-5, OBL-T03-1, OBL-T03-2, OBL-T05-1, OBL-T05-2, OBL-T05-3, OBL-T05-4, OBL-T05-5, OBL-T05-6, OBL-T09-1, OBL-T09-2, OBL-T10-1, OBL-T12-1, OBL-T12-2, OBL-V01-1 |
| defineTheRoom | config, scenarios | - | - | - |
| recordAndPresent | io_manager | - | runAScenario | REQ-T18, REQ-T20, REQ-T22, REQ-V04, OBL-A03-2, OBL-T05-7, OBL-V01-1 |
| representTheRoomOnAGrid | mesh | - | defineTheRoom | - |
| runAScenario | time_integration | - | defineTheRoom | REQ-T16, REQ-T17, REQ-T19, REQ-T21, REQ-T23, OBL-A03-1, OBL-A04-3, OBL-A06-1, OBL-T05-3, OBL-T05-5 |
| solveTheAirflow | solver_staggered | - | defineTheRoom, representTheRoomOnAGrid, runAScenario | - |
| supportDecisions | decision_page, decision_reference, release_batch | - | recordAndPresent | REQ-D01, REQ-D02, REQ-D03, REQ-D04, REQ-D05, REQ-D06, REQ-D08, REQ-U01, REQ-U02, REQ-U03, REQ-U04 |
| watchTheSensors | monitor | - | carryTheParticles, defineTheRoom, runAScenario | REQ-A06, REQ-A08, OBL-A01-1, OBL-A01-2, OBL-A02-1, OBL-A03-1, OBL-A03-2, OBL-A04-1, OBL-A04-2, OBL-A04-3, OBL-A06-1 |

## What each function does

| Function | Definition | Doc |
|---|---|---|
| carryTheParticles | CarryTheParticles | Moves every particle size class through a given airflow: advection, turbulent and Brownian diffusion, settling, deposition on surfaces, and sources, conserving particles with a budget per class, never negative, at a stable step. |
| defineTheRoom | DefineTheRoom | Holds everything that describes a room and a run: the geometry, the supply, returns and openings, the obstacles, the cleanliness class, the particle sizes, the scenario's events and every numerical setting, from one source, validated when it is read. Gives every other function the parameters it needs and holds no state of a run. |
| recordAndPresent | RecordAndPresent | Keeps what a run produced, in files whose contents are checked, and turns records into what a reader sees: frames, budgets, readings, convergence histories, videos, plots and the decision page's data. Every number shown comes from a record. |
| representTheRoomOnAGrid | RepresentTheRoomOnAGrid | Turns the room into the cells and faces the solvers work on, and classifies each cell as air or solid. Holds no field values. |
| runAScenario | RunAScenario | Coordinates a run: the timeline of events, the airflow state each interval uses, the hand-over between intervals, checkpoints and restarts, and the order in which particles move, sensors read and records are written each step. |
| solveTheAirflow | SolveTheAirflow | Finds the room's airflow for each state the scenario needs: the face velocities, and with the turbulence model the eddy viscosity, that conserve mass at every cell. States the regime it solved (a steady mean, or time-resolved) and refuses to hand on a state that did not meet its stopping rule. |
| supportDecisions | SupportDecisions | Answers the questions a director acts on: where sensors should go, what share of likely releases a layout detects, where a detected release could have come from, and how long until the whole room is clean again, each answer with its assumptions and limits stated. |
| watchTheSensors | WatchTheSensors | Reads each sensor's channels from the concentration fields without changing them, raises and clears alerts against the class limits, and reports detection latency. |
