<!-- GENERATED from System-model/*.sysml (model hash 4ea5c688b9bf5c60). Do not edit by hand. -->
# Dependency matrix

- Model: `System-model/` (00_types.sysml, 01_context.sysml, 02_interfaces.sysml, 03_architecture.sysml, 04_behavior.sysml, 05_requirements.sysml, 06_verification.sysml, 07_views.sysml)
- Model hash: `4ea5c688b9bf5c60`
- Regenerate: `scripts/sysml.ps1 all` (Windows) or `bash scripts/sysml_wsl.sh all` (WSL2)

Rows provide, columns consume. From the interfaces and dependencies of `CFD_Architecture::CleanRoomSimulation`.

| Provider \ Consumer | boundary_concentration | config | io_manager | mesh | monitor | particles | scalar_scheme | scenarios | solver_staggered | solver_transport | time_integration |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **boundary_concentration** | -- |  |  |  |  |  |  | (dependency) |  | ConcentrationConditionsContract |  |
| **config** | ConfigurationContract | -- |  |  | ConfigurationContract | ConfigurationContract |  |  |  | ConfigurationContract | ConfigurationContract |
| **io_manager** |  |  | -- |  |  |  |  |  |  |  |  |
| **mesh** | GridContract |  |  | -- | GridContract |  | GridContract |  |  | GridContract | GridContract |
| **monitor** |  |  | ArrivalRecordContract |  | -- |  |  |  |  |  | SensorRecordContract |
| **particles** | ParticlePropertiesContract |  |  |  |  | -- |  | (dependency) |  | ParticlePropertiesContract | (dependency) |
| **scalar_scheme** |  |  |  |  |  |  | -- |  |  | ScalarSchemeContract |  |
| **scenarios** |  |  |  |  |  |  |  | -- |  |  | IntervalPlanContract |
| **solver_staggered** |  |  | (dependency) |  |  |  |  |  | -- |  | FlowStateContract |
| **solver_transport** |  |  | BudgetContract |  |  |  |  |  |  | -- | TransportStepContract |
| **time_integration** |  |  | TransportRecordsContract |  | ObservedFieldsContract |  |  |  |  |  | -- |

## Connections

| Connection | Kind | Provider | Consumer | Contract |
|---|---|---|---|---|
| `scenariosBuildConcentrationBoundary` | dependency | `boundary_concentration` | `scenarios` | The scenario manager builds the concentration boundary of each interval from the interval's boundary segments. Its contract is the scenarios slice's. |
| `conditionsToTransport` | interface | `boundary_concentration.conditionsOut` | `solver_transport.conditionsIn` | `ConcentrationConditionsContract` |
| `configToBoundary` | interface | `config.configOut` | `boundary_concentration.configIn` | `ConfigurationContract` |
| `configToMonitor` | interface | `config.configOut` | `monitor.configIn` | `ConfigurationContract` |
| `configToParticles` | interface | `config.configOut` | `particles.configIn` | `ConfigurationContract` |
| `configToTransport` | interface | `config.configOut` | `solver_transport.configIn` | `ConfigurationContract` |
| `configToMarch` | interface | `config.configOut` | `time_integration.configIn` | `ConfigurationContract` |
| `gridToBoundary` | interface | `mesh.gridOut` | `boundary_concentration.gridIn` | `GridContract` |
| `gridToMonitor` | interface | `mesh.gridOut` | `monitor.gridIn` | `GridContract` |
| `gridToScheme` | interface | `mesh.gridOut` | `scalar_scheme.gridIn` | `GridContract` |
| `gridToTransport` | interface | `mesh.gridOut` | `solver_transport.gridIn` | `GridContract` |
| `gridToMarch` | interface | `mesh.gridOut` | `time_integration.gridIn` | `GridContract` |
| `arrivalToRunFile` | interface | `monitor.arrivalOut` | `io_manager.arrivalIn` | `ArrivalRecordContract` |
| `monitorToMarch` | interface | `monitor.recordOut` | `time_integration.sensorIn` | `SensorRecordContract` |
| `propertiesToBoundary` | interface | `particles.propertiesOut` | `boundary_concentration.propertiesIn` | `ParticlePropertiesContract` |
| `scenariosReadParticlePhysics` | dependency | `particles` | `scenarios` | The scenario manager is handed the particle physics, which it passes to each interval's concentration boundary. Its contract is the scenarios slice's. |
| `propertiesToTransport` | interface | `particles.propertiesOut` | `solver_transport.propertiesIn` | `ParticlePropertiesContract` |
| `marchBuildsParticlePhysics` | dependency | `particles` | `time_integration` | The march builds the particle physics from the configuration and hands it to the concentration boundary and the transport solver. It reads nothing of it. |
| `schemeToTransport` | interface | `scalar_scheme.scheme` | `solver_transport.schemeClient` | `ScalarSchemeContract` |
| `planToMarch` | interface | `scenarios.planOut` | `time_integration.planIn` | `IntervalPlanContract` |
| `runFileStoresFlowStates` | dependency | `solver_staggered` | `io_manager` | The run file stores and reads back the flow states and the steady and transient checkpoints, whose records the flow solver defines. Their contract is the flow solver slice's. |
| `flowToMarch` | interface | `solver_staggered.flowOut` | `time_integration.flowIn` | `FlowStateContract` |
| `budgetToRunFile` | interface | `solver_transport.budgetOut` | `io_manager.budgetIn` | `BudgetContract` |
| `transportToMarch` | interface | `solver_transport.step` | `time_integration.stepClient` | `TransportStepContract` |
| `marchToRunFile` | interface | `time_integration.recordsOut` | `io_manager.recordsIn` | `TransportRecordsContract` |
| `fieldsToMonitor` | interface | `time_integration.fieldsOut` | `monitor.fieldsIn` | `ObservedFieldsContract` |

## Cascade: if you change a part, check what it hands to

Generated from the connections above, in place of SYSTEM.md 3.2's hand-kept rows: for each part, the parts that receive an item from it, whichever end of the interface provides. What to check is each item's constraints and the obligations on the part that hands it over (the interface view and the requirements register).

| Changed part | Check these parts | Through |
|---|---|---|
| `boundary_concentration` | `scenarios`, `solver_transport` | `(dependency)`, `ConcentrationFaces` |
| `config` | `boundary_concentration`, `monitor`, `particles`, `solver_transport`, `time_integration` | `Configuration` |
| `io_manager` | `time_integration` | `MarchCheckpoint` |
| `mesh` | `boundary_concentration`, `monitor`, `scalar_scheme`, `solver_transport`, `time_integration` | `Grid` |
| `monitor` | `io_manager`, `time_integration` | `AlertTable`, `ArrivalRecord`, `SensorReadings` |
| `particles` | `boundary_concentration`, `scenarios`, `solver_transport`, `time_integration` | `(dependency)`, `ParticleProperties` |
| `scalar_scheme` | `solver_transport` | `AdvectiveFlux`, `ImplicitResult` |
| `scenarios` | `time_integration` | `IntervalPlan` |
| `solver_staggered` | `io_manager`, `time_integration` | `(dependency)`, `EddyViscosity`, `FaceVelocities` |
| `solver_transport` | `io_manager`, `scalar_scheme`, `time_integration` | `ClassField`, `MassBudget`, `SchemeInputs`, `StableStep` |
| `time_integration` | `io_manager`, `monitor`, `solver_transport` | `AlertTable`, `ClassField`, `EddyViscosity`, `FaceDrift`, `FaceVelocities`, `MarchCheckpoint`, `SensorReadings`, `SourceRate`, `SweepCounts`, `TimeStep`, `TransportFrames` |

## The source's import graph beside the model

Derived from the import statements under `src/` by `scripts/gen_system_map.py`'s functions: the evidence the model is checked against (ADR-019 D.1). Each import between two modules that have parts, with what connects them in the model.

| Importer | Imported | Connected in the model by |
|---|---|---|
| `src/boundary_concentration.py` | `src/config.py` | `configToBoundary` (interface) |
| `src/boundary_concentration.py` | `src/mesh.py` | `gridToBoundary` (interface) |
| `src/boundary_concentration.py` | `src/particles.py` | `propertiesToBoundary` (interface) |
| `src/io_manager.py` | `src/solver_staggered.py` | `runFileStoresFlowStates` (dependency) |
| `src/io_manager.py` | `src/solver_transport.py` | `budgetToRunFile` (interface) |
| `src/mesh.py` | `src/config.py` | not checked: both parts are external to the slice |
| `src/monitor.py` | `src/config.py` | `configToMonitor` (interface) |
| `src/monitor.py` | `src/io_manager.py` | `arrivalToRunFile` (interface) |
| `src/monitor.py` | `src/mesh.py` | `gridToMonitor` (interface) |
| `src/particles.py` | `src/config.py` | `configToParticles` (interface) |
| `src/scalar_scheme.py` | `src/mesh.py` | `gridToScheme` (interface) |
| `src/scenarios.py` | `src/boundary_concentration.py` | `scenariosBuildConcentrationBoundary` (dependency) |
| `src/scenarios.py` | `src/config.py` | not checked: both parts are external to the slice |
| `src/scenarios.py` | `src/mesh.py` | not checked: both parts are external to the slice |
| `src/scenarios.py` | `src/particles.py` | `scenariosReadParticlePhysics` (dependency) |
| `src/solver_staggered.py` | `src/config.py` | not checked: both parts are external to the slice |
| `src/solver_staggered.py` | `src/mesh.py` | not checked: both parts are external to the slice |
| `src/solver_transport.py` | `src/boundary_concentration.py` | `conditionsToTransport` (interface) |
| `src/solver_transport.py` | `src/config.py` | `configToTransport` (interface) |
| `src/solver_transport.py` | `src/mesh.py` | `gridToTransport` (interface) |
| `src/solver_transport.py` | `src/particles.py` | `propertiesToTransport` (interface) |
| `src/solver_transport.py` | `src/scalar_scheme.py` | `schemeToTransport` (interface) |
| `src/time_integration.py` | `src/config.py` | `configToMarch` (interface) |
| `src/time_integration.py` | `src/io_manager.py` | `marchToRunFile` (interface) |
| `src/time_integration.py` | `src/mesh.py` | `gridToMarch` (interface) |
| `src/time_integration.py` | `src/monitor.py` | `fieldsToMonitor` (interface) |
| `src/time_integration.py` | `src/particles.py` | `marchBuildsParticlePhysics` (dependency) |
| `src/time_integration.py` | `src/scenarios.py` | `planToMarch` (interface) |
| `src/time_integration.py` | `src/solver_staggered.py` | `flowToMarch` (interface) |
| `src/time_integration.py` | `src/solver_transport.py` | `transportToMarch` (interface) |

## Imports that cross the edge of the model

A modelled part's module on one side, a module with no part yet on the other. Not a failure: the other module's slice has not landed (ADR-019 G).

| Importer | Imported |
|---|---|
| `src/boundary_concentration.py` | `src/boundary_registry.py` |
| `src/boundary_concentration.py` | `src/boundary_vents.py` |
| `src/boundary_concentration.py` | `src/staggered.py` |
| `src/core_backend.py` | `src/boundary_concentration.py` |
| `src/core_backend.py` | `src/io_manager.py` |
| `src/core_backend.py` | `src/monitor.py` |
| `src/core_backend.py` | `src/particles.py` |
| `src/core_backend.py` | `src/solver_transport.py` |
| `src/march_records.py` | `src/monitor.py` |
| `src/march_records.py` | `src/solver_transport.py` |
| `src/particles.py` | `src/constants.py` |
| `src/placement.py` | `src/io_manager.py` |
| `src/placement.py` | `src/monitor.py` |
| `src/release_batch.py` | `src/monitor.py` |
| `src/scalar_scheme.py` | `src/momentum.py` |
| `src/solver_transport.py` | `src/staggered.py` |
| `src/time_integration.py` | `src/boundary_staggered.py` |
| `src/time_integration.py` | `src/core_backend.py` |
| `src/time_integration.py` | `src/forces.py` |
| `src/time_integration.py` | `src/march_records.py` |
| `src/time_integration.py` | `src/staggered.py` |
| `src/turbulence.py` | `src/scalar_scheme.py` |

## Modules pending migration

- `src/boundary_registry.py`
- `src/boundary_staggered.py`
- `src/boundary_vents.py`
- `src/constants.py`
- `src/core_backend.py`
- `src/decision_reference.py`
- `src/device_lock.py`
- `src/forces.py`
- `src/march_records.py`
- `src/momentum.py`
- `src/multigrid.py`
- `src/placement.py`
- `src/pressure.py`
- `src/release_batch.py`
- `src/staggered.py`
- `src/stopping.py`
- `src/turbulence.py`
