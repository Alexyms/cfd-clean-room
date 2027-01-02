<!-- GENERATED from System-model/*.sysml (model hash a540df1ba47fa766). Do not edit by hand. -->
# Allocation of the physical parts to the functions

- Model: `System-model/` (00_types.sysml, 01_context.sysml, 02_interfaces.sysml, 03_architecture.sysml, 03_logical.sysml, 04_behavior.sysml, 05_requirements.sysml, 06_verification.sysml, 07_views.sysml)
- Model hash: `a540df1ba47fa766`
- Regenerate: `scripts/sysml.ps1 all` (Windows) or `bash scripts/sysml_wsl.sh all` (WSL2)

The logical layer (`CFD_Logical::CleanRoomTool`, prompt 115): what the system does, independent of the code that does it. Each part of the system (`CFD_Architecture::CleanRoomSimulation`) is allocated to a function; a capability is satisfied by a function, a design constraint by a part (`docs/model_migration/logical_layer.md`).

## Functions by physical part

| Part | Module | carryTheParticles | defineTheRoom | recordAndPresent | representTheRoomOnAGrid | runAScenario | solveTheAirflow | supportDecisions | watchTheSensors |
|---|---|---|---|---|---|---|---|---|---|
| boundary_concentration | `src/boundary_concentration.py` | X |  |  |  |  |  |  |  |
| boundary_registry | `src/boundary_registry.py` |  | X |  |  |  |  |  |  |
| boundary_staggered | `src/boundary_staggered.py` |  |  |  |  |  | X |  |  |
| boundary_vents | `src/boundary_vents.py` |  |  |  |  |  | X |  |  |
| config | `src/config.py` |  | X |  |  |  |  |  |  |
| constants | `src/constants.py` |  | X |  |  |  |  |  |  |
| core_backend | `src/core_backend.py` | X |  |  |  | X | X |  |  |
| cpu_core | `core/` | X |  |  |  | X | X |  |  |
| decision_page | `site/decision_tools/decision.js` |  |  |  |  |  |  | X |  |
| decision_reference | `src/decision_reference.py` |  |  |  |  |  |  | X |  |
| device_core | `core/cuda/` | X |  |  |  | X | X |  |  |
| device_lock | `src/device_lock.py` |  |  |  |  | X |  |  |  |
| forces | `src/forces.py` |  |  |  |  |  | X |  |  |
| io_manager | `src/io_manager.py` |  |  | X |  |  |  |  |  |
| march_records | `src/march_records.py` |  |  | X |  |  |  |  |  |
| mesh | `src/mesh.py` |  |  |  | X |  |  |  |  |
| momentum | `src/momentum.py` |  |  |  |  |  | X |  |  |
| monitor | `src/monitor.py` |  |  |  |  |  |  |  | X |
| multigrid | `src/multigrid.py` |  |  |  |  |  | X |  |  |
| page_data | `scripts/page_data.py` |  |  |  |  |  |  | X |  |
| particles | `src/particles.py` | X |  |  |  |  |  |  |  |
| placement | `src/placement.py` |  |  |  |  |  |  | X |  |
| pressure | `src/pressure.py` |  |  |  |  |  | X |  |  |
| quick_estimate | `src/quick_estimate.py` |  |  |  |  |  |  | X |  |
| release_batch | `src/release_batch.py` |  |  |  |  |  |  | X |  |
| release_batch_runner | `scripts/run_release_batch.py` |  |  |  |  |  |  | X |  |
| room_states | `scripts/room_states.py` |  |  |  |  |  |  | X |  |
| run_scenario | `scripts/run_scenario.py` |  |  |  |  | X |  |  |  |
| scalar_scheme | `src/scalar_scheme.py` | X |  |  |  |  | X |  |  |
| scenarios | `src/scenarios.py` |  | X |  |  | X |  |  |  |
| site_data | `scripts/site_data.py` |  |  |  |  |  |  | X |  |
| site_figures | `scripts/site_figures.py` |  |  |  |  |  |  | X |  |
| solver_staggered | `src/solver_staggered.py` |  |  |  |  |  | X |  |  |
| solver_transport | `src/solver_transport.py` | X |  |  |  |  |  |  |  |
| staggered | `src/staggered.py` |  |  |  | X |  |  |  |  |
| stopping | `src/stopping.py` |  |  |  |  |  | X |  |  |
| time_integration | `src/time_integration.py` |  |  |  |  | X |  |  |  |
| turbulence | `src/turbulence.py` |  |  |  |  |  | X |  |  |
| visual_frames | `scripts/visual_frames.py` |  |  | X |  |  |  |  |  |
| visualize | `scripts/visualize.py` |  |  | X |  |  |  |  |  |

## Each function

| Function | Parts allocated | Pending modules | Receives from | Satisfies |
|---|---|---|---|---|
| carryTheParticles | boundary_concentration, core_backend, cpu_core, device_core, particles, scalar_scheme, solver_transport | - | defineTheRoom, representTheRoomOnAGrid, runAScenario, solveTheAirflow | REQ-N02, REQ-T01, REQ-T02, REQ-T03, REQ-T04, REQ-T05, REQ-T07, REQ-T08, REQ-T09, REQ-T10, REQ-T11, REQ-T12, REQ-T13, REQ-T14, REQ-T15, OBL-S12.1-1, OBL-T01-1, OBL-T01-2, OBL-T01-3, OBL-T01-4, OBL-T01-5, OBL-T03-1, OBL-T03-2, OBL-T05-1, OBL-T05-2, OBL-T05-3, OBL-T05-4, OBL-T05-5, OBL-T05-6, OBL-T09-1, OBL-T09-2, OBL-T10-1, OBL-T12-1, OBL-T12-2, OBL-V01-1 |
| defineTheRoom | boundary_registry, config, constants, scenarios | - | - | REQ-C01, REQ-C02, REQ-C03, REQ-C04, REQ-S12.1, OBL-C01-1, OBL-C01-2, OBL-C01-3, OBL-C01-4, OBL-C02-1, OBL-C02-2, OBL-C02-3, OBL-C02-4, OBL-C02-5, OBL-C02-6, OBL-C02-7, OBL-C02-8, OBL-C02-9, OBL-C02-10, OBL-C02-11, OBL-C02-12, OBL-C02-13, OBL-C02-14, OBL-C03-1, OBL-C03-2, OBL-C04-1, OBL-S12.1-2, OBL-S12.1-3, OBL-S12.1-5 |
| recordAndPresent | io_manager, march_records, visual_frames, visualize | - | carryTheParticles, solveTheAirflow, watchTheSensors | REQ-T18, REQ-T20, REQ-T22, REQ-V01, REQ-V02, REQ-V03, REQ-V04, OBL-A03-2, OBL-T05-7, OBL-V01-1, OBL-V01-2, OBL-V02-1, OBL-V03-1 |
| representTheRoomOnAGrid | mesh, staggered | - | defineTheRoom | OBL-S12.1-4, OBL-S12.1-6 |
| runAScenario | core_backend, cpu_core, device_core, device_lock, run_scenario, scenarios, time_integration | - | defineTheRoom | REQ-T16, REQ-T17, REQ-T19, REQ-T21, REQ-T23, OBL-A03-1, OBL-A04-3, OBL-A06-1, OBL-T05-3, OBL-T05-5, OBL-T16-1, OBL-T16-2, OBL-T16-3, OBL-T16-4, OBL-T17-1 |
| solveTheAirflow | boundary_staggered, boundary_vents, core_backend, cpu_core, device_core, forces, momentum, multigrid, pressure, scalar_scheme, solver_staggered, stopping, turbulence | - | defineTheRoom, representTheRoomOnAGrid, runAScenario | REQ-S01, REQ-S02, REQ-S03, REQ-S04, REQ-S18, OBL-S01-1, OBL-S01-2, OBL-S01-3, OBL-S04-1, OBL-S12.1-7, OBL-S18-1 |
| supportDecisions | decision_page, decision_reference, page_data, placement, quick_estimate, release_batch, release_batch_runner, room_states, site_data, site_figures | - | defineTheRoom, recordAndPresent | REQ-A05, REQ-A07, REQ-D01, REQ-D02, REQ-D03, REQ-D04, REQ-D05, REQ-D06, REQ-D08, REQ-D09, REQ-U01, REQ-U02, REQ-U03, REQ-U04, REQ-U05, OBL-A03-3, OBL-A05-1, OBL-A05-2, OBL-A05-3, OBL-A05-4, OBL-A05-5, OBL-A05-6, OBL-A07-1, OBL-A07-2, OBL-A07-3 |
| watchTheSensors | monitor | - | carryTheParticles, defineTheRoom | REQ-A01, REQ-A02, REQ-A03, REQ-A04, REQ-A06, REQ-A08, OBL-A01-1, OBL-A01-2, OBL-A02-1, OBL-A03-1, OBL-A03-2, OBL-A04-1, OBL-A04-2, OBL-A04-3, OBL-A06-1 |

## The links between the functions

Each link is a dependency from the function that receives to the function that provides (prompt 116); the functions' diagram draws them.

| Link | Receives | Provides | What flows |
|---|---|---|---|
| `particlesFromRoom` | carryTheParticles | defineTheRoom | sizes, particle and surface properties, inlet concentrations |
| `particlesFromGrid` | carryTheParticles | representTheRoomOnAGrid | cells, faces, layout |
| `particlesFromScenario` | carryTheParticles | runAScenario | sources and the intervals' timing |
| `particlesFromAirflow` | carryTheParticles | solveTheAirflow | face velocities and eddy viscosity |
| `recordsFromParticles` | recordAndPresent | carryTheParticles | frames and budgets |
| `recordsFromAirflow` | recordAndPresent | solveTheAirflow | flow states and their convergence |
| `recordsFromSensors` | recordAndPresent | watchTheSensors | readings and alerts |
| `gridFromRoom` | representTheRoomOnAGrid | defineTheRoom | the room's extent, obstacles and grid settings |
| `scenarioFromRoom` | runAScenario | defineTheRoom | events and the timeline |
| `airflowFromRoom` | solveTheAirflow | defineTheRoom | supply, returns, obstacles, fluid properties, solver settings |
| `airflowFromGrid` | solveTheAirflow | representTheRoomOnAGrid | cells, faces, layout, cell classification |
| `airflowFromScenario` | solveTheAirflow | runAScenario | the boundary state each interval needs |
| `decisionsFromRoom` | supportDecisions | defineTheRoom | mountable surfaces, class limits |
| `decisionsFromRecords` | supportDecisions | recordAndPresent | release records |
| `sensorsFromParticles` | watchTheSensors | carryTheParticles | the concentration fields, read only |
| `sensorsFromRoom` | watchTheSensors | defineTheRoom | sensor positions, channels, class limits |

## What each function does

| Function | Definition | Doc |
|---|---|---|
| carryTheParticles | CarryTheParticles | Moves every particle size class through a given airflow: advection, turbulent and Brownian diffusion, settling, deposition on surfaces, and sources, conserving particles with a budget per class, never negative, at a stable step. |
| defineTheRoom | DefineTheRoom | Holds everything that describes a room and a run: the geometry, the supply, returns and openings, the obstacles, the cleanliness class, the particle sizes, the scenario's events and every numerical setting, from one source, validated when it is read. Gives every other function the parameters it needs and holds no state of a run. |
| recordAndPresent | RecordAndPresent | Keeps what a run produced, in files whose contents are checked, and turns records into what a reader sees: frames, budgets, readings, convergence histories, videos, plots and the decision page's data. Every number shown comes from a record. |
| representTheRoomOnAGrid | RepresentTheRoomOnAGrid | Turns the room into the cells and faces the solvers work on, and classifies each cell as air or solid. Holds no field values. |
| runAScenario | RunAScenario | Coordinates a run: the timeline of events, the airflow state each interval uses, the hand-over between intervals, checkpoints and restarts, and the order in which particles move, sensors read and records are written each step. |
| solveTheAirflow | SolveTheAirflow | Finds the room's airflow for each state the scenario needs: the face velocities, and with the turbulence model the eddy viscosity, that conserve mass at every cell. States the regime it solved (a steady mean, or time-resolved) and refuses to hand on a state that did not meet its stopping rule. |
| supportDecisions | SupportDecisions | Answers the questions a director acts on: where sensors should go, what share of simulated releases a layout detects, where a detected release could have come from, and how long until the whole room is clean again, each answer with its assumptions and limits stated. |
| watchTheSensors | WatchTheSensors | Reads each sensor's channels from the concentration fields without changing them, raises and clears alerts against the class limits, and reports detection latency. |
