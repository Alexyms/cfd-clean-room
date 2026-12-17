<!-- GENERATED from System-model/*.sysml (model hash 76344ffe56cd89e2). Do not edit by hand. -->
# Dependency matrix

- Model: `System-model/` (00_types.sysml, 01_context.sysml, 02_interfaces.sysml, 03_architecture.sysml, 03_logical.sysml, 04_behavior.sysml, 05_requirements.sysml, 06_verification.sysml, 07_views.sysml)
- Model hash: `76344ffe56cd89e2`
- Regenerate: `scripts/sysml.ps1 all` (Windows) or `bash scripts/sysml_wsl.sh all` (WSL2)

Rows provide, columns consume. From the interfaces and dependencies of `CFD_Architecture::CleanRoomSimulation`.

| Provider \ Consumer | boundary_concentration | boundary_registry | config | constants | decision_page | decision_reference | io_manager | mesh | monitor | particles | release_batch | scalar_scheme | scenarios | solver_staggered | solver_transport | staggered | time_integration |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **boundary_concentration** | -- |  |  |  |  |  |  |  |  |  |  |  | (dependency) |  | ConcentrationConditionsContract |  |  |
| **boundary_registry** | CoverageContract | -- |  |  |  |  |  |  |  |  |  |  | (dependency) |  |  |  |  |
| **config** | ConfigurationContract | ConfigurationContract | -- |  |  |  |  | ConfigurationContract | ConfigurationContract | ConfigurationContract | ConfigurationContract |  | ConfigurationContract | ConfigurationContract | ConfigurationContract | ConfigurationContract | ConfigurationContract |
| **constants** |  |  |  | -- |  |  |  |  |  | ConstantsContract |  |  |  |  |  |  |  |
| **decision_page** |  |  |  |  | -- |  |  |  |  |  |  |  |  |  |  |  |  |
| **decision_reference** |  |  |  |  | (dependency) | -- |  |  |  |  |  |  |  |  |  |  |  |
| **io_manager** |  |  |  |  |  |  | -- |  |  |  | (dependency) |  |  |  |  |  |  |
| **mesh** | GridContract |  |  |  |  |  |  | -- | GridContract |  | GridContract | GridContract | GridContract | GridContract | GridContract | GridContract | GridContract |
| **monitor** |  |  |  |  |  |  | ArrivalRecordContract |  | -- |  | (dependency) |  |  |  |  |  | SensorRecordContract |
| **particles** | ParticlePropertiesContract |  |  |  |  |  |  |  |  | -- |  |  | (dependency) |  | ParticlePropertiesContract |  | (dependency) |
| **release_batch** |  |  |  |  | ReleaseRecordContract | ReleaseRecordContract |  |  |  |  | -- |  |  |  |  |  |  |
| **scalar_scheme** |  |  |  |  |  |  |  |  |  |  |  | -- |  |  | ScalarSchemeContract |  |  |
| **scenarios** |  |  |  |  |  |  |  |  |  |  | (dependency) |  | -- |  |  |  | IntervalPlanContract |
| **solver_staggered** |  |  |  |  |  |  | (dependency) |  |  |  |  |  |  | -- |  |  | FlowStateContract |
| **solver_transport** |  |  |  |  |  |  | BudgetContract |  |  |  |  |  |  |  | -- |  | TransportStepContract |
| **staggered** | LayoutContract |  |  |  |  |  |  |  |  |  |  |  |  | LayoutContract | LayoutContract | -- | LayoutContract |
| **time_integration** |  |  |  |  |  |  | TransportRecordsContract |  | ObservedFieldsContract |  |  |  |  |  |  |  | -- |

## Connections

| Connection | Kind | Provider | Consumer | Contract |
|---|---|---|---|---|
| `scenariosBuildConcentrationBoundary` | dependency | `boundary_concentration` | `scenarios` | The scenario manager builds the concentration boundary of each interval from the interval's boundary segments. Its contract is the scenarios slice's. |
| `conditionsToTransport` | interface | `boundary_concentration.conditionsOut` | `solver_transport.conditionsIn` | `ConcentrationConditionsContract` |
| `coverageToBoundary` | interface | `boundary_registry.coverageOut` | `boundary_concentration.coverageIn` | `CoverageContract` |
| `scenariosBuildTheRegistry` | dependency | `boundary_registry` | `scenarios` | The scenario manager builds each interval's boundary registry from the interval's configuration and hands it to the vents' runs and to the concentration boundary. It reads no coverage itself. Its contract is the scenarios slice's. |
| `configToBoundary` | interface | `config.configOut` | `boundary_concentration.configIn` | `ConfigurationContract` |
| `configToRegistry` | interface | `config.configOut` | `boundary_registry.configIn` | `ConfigurationContract` |
| `configToMesh` | interface | `config.configOut` | `mesh.configIn` | `ConfigurationContract` |
| `configToMonitor` | interface | `config.configOut` | `monitor.configIn` | `ConfigurationContract` |
| `configToParticles` | interface | `config.configOut` | `particles.configIn` | `ConfigurationContract` |
| `configToBatch` | interface | `config.configOut` | `release_batch.configIn` | `ConfigurationContract` |
| `configToScenarios` | interface | `config.configOut` | `scenarios.configIn` | `ConfigurationContract` |
| `configToFlowSolver` | interface | `config.configOut` | `solver_staggered.configIn` | `ConfigurationContract` |
| `configToTransport` | interface | `config.configOut` | `solver_transport.configIn` | `ConfigurationContract` |
| `configToStaggered` | interface | `config.configOut` | `staggered.configIn` | `ConfigurationContract` |
| `configToMarch` | interface | `config.configOut` | `time_integration.configIn` | `ConfigurationContract` |
| `constantsToParticles` | interface | `constants.constantsOut` | `particles.constantsIn` | `ConstantsContract` |
| `pageFollowsReference` | dependency | `decision_reference` | `decision_page` | The page's answers equal the reference's on the same records, within a stated float tolerance (REQ-D07). |
| `batchReadsRunFiles` | dependency | `io_manager` | `release_batch` | The batch reads each run's /transport/ frames, TransportFrames as the run file writes them, after scripts/run_scenario.py has made the run. It does not import the run file's module. |
| `gridToBoundary` | interface | `mesh.gridOut` | `boundary_concentration.gridIn` | `GridContract` |
| `gridToMonitor` | interface | `mesh.gridOut` | `monitor.gridIn` | `GridContract` |
| `gridToBatch` | interface | `mesh.gridOut` | `release_batch.gridIn` | `GridContract` |
| `gridToScheme` | interface | `mesh.gridOut` | `scalar_scheme.gridIn` | `GridContract` |
| `gridToScenarios` | interface | `mesh.gridOut` | `scenarios.gridIn` | `GridContract` |
| `gridToFlowSolver` | interface | `mesh.gridOut` | `solver_staggered.gridIn` | `GridContract` |
| `gridToTransport` | interface | `mesh.gridOut` | `solver_transport.gridIn` | `GridContract` |
| `gridToStaggered` | interface | `mesh.gridOut` | `staggered.gridIn` | `GridContract` |
| `gridToMarch` | interface | `mesh.gridOut` | `time_integration.gridIn` | `GridContract` |
| `arrivalToRunFile` | interface | `monitor.arrivalOut` | `io_manager.arrivalIn` | `ArrivalRecordContract` |
| `batchReadsSensorCells` | dependency | `monitor` | `release_batch` | The batch reads the configured sensors' cells (sensor_cells) to add them to the record's points. It reads no reading of the monitor: the record is read from the run's frames. |
| `monitorToMarch` | interface | `monitor.recordOut` | `time_integration.sensorIn` | `SensorRecordContract` |
| `propertiesToBoundary` | interface | `particles.propertiesOut` | `boundary_concentration.propertiesIn` | `ParticlePropertiesContract` |
| `scenariosReadParticlePhysics` | dependency | `particles` | `scenarios` | The scenario manager is handed the particle physics, which it passes to each interval's concentration boundary. Its contract is the scenarios slice's. |
| `propertiesToTransport` | interface | `particles.propertiesOut` | `solver_transport.propertiesIn` | `ParticlePropertiesContract` |
| `marchBuildsParticlePhysics` | dependency | `particles` | `time_integration` | The march builds the particle physics from the configuration and hands it to the concentration boundary and the transport solver. It reads nothing of it. |
| `recordToPage` | interface | `release_batch.recordOut` | `decision_page.recordIn` | `ReleaseRecordContract` |
| `recordToReference` | interface | `release_batch.recordOut` | `decision_reference.recordIn` | `ReleaseRecordContract` |
| `schemeToTransport` | interface | `scalar_scheme.scheme` | `solver_transport.schemeClient` | `ScalarSchemeContract` |
| `batchReadsFlowFingerprint` | dependency | `scenarios` | `release_batch` | The batch records the flow state's fingerprint (flow_fingerprint) in the record's provenance. |
| `planToMarch` | interface | `scenarios.planOut` | `time_integration.planIn` | `IntervalPlanContract` |
| `runFileStoresFlowStates` | dependency | `solver_staggered` | `io_manager` | The run file stores and reads back the flow states and the steady and transient checkpoints, whose records the flow solver defines. Their contract is the flow solver slice's. |
| `flowToMarch` | interface | `solver_staggered.flowOut` | `time_integration.flowIn` | `FlowStateContract` |
| `budgetToRunFile` | interface | `solver_transport.budgetOut` | `io_manager.budgetIn` | `BudgetContract` |
| `transportToMarch` | interface | `solver_transport.step` | `time_integration.stepClient` | `TransportStepContract` |
| `layoutToBoundary` | interface | `staggered.layoutOut` | `boundary_concentration.layoutIn` | `LayoutContract` |
| `layoutToFlowSolver` | interface | `staggered.layoutOut` | `solver_staggered.layoutIn` | `LayoutContract` |
| `layoutToTransport` | interface | `staggered.layoutOut` | `solver_transport.layoutIn` | `LayoutContract` |
| `layoutToMarch` | interface | `staggered.layoutOut` | `time_integration.layoutIn` | `LayoutContract` |
| `marchToRunFile` | interface | `time_integration.recordsOut` | `io_manager.recordsIn` | `TransportRecordsContract` |
| `fieldsToMonitor` | interface | `time_integration.fieldsOut` | `monitor.fieldsIn` | `ObservedFieldsContract` |

## Cascade: if you change a part, check what it hands to

Generated from the connections above, in place of SYSTEM.md 3.2's hand-kept rows: for each part, the parts that receive an item from it, whichever end of the interface provides. What to check is each item's constraints and the obligations on the part that hands it over (the interface view and the requirements register).

| Changed part | Check these parts | Through |
|---|---|---|
| `boundary_concentration` | `scenarios`, `solver_transport` | `(dependency)`, `ConcentrationFaces` |
| `boundary_registry` | `boundary_concentration`, `scenarios` | `(dependency)`, `EdgeCoverage` |
| `config` | `boundary_concentration`, `boundary_registry`, `mesh`, `monitor`, `particles`, `release_batch`, `scenarios`, `solver_staggered`, `solver_transport`, `staggered`, `time_integration` | `Configuration` |
| `constants` | `particles` | `PhysicalConstants` |
| `decision_reference` | `decision_page` | `(dependency)` |
| `io_manager` | `release_batch`, `time_integration` | `(dependency)`, `MarchCheckpoint` |
| `mesh` | `boundary_concentration`, `monitor`, `release_batch`, `scalar_scheme`, `scenarios`, `solver_staggered`, `solver_transport`, `staggered`, `time_integration` | `Grid` |
| `monitor` | `io_manager`, `release_batch`, `time_integration` | `(dependency)`, `AlertTable`, `ArrivalRecord`, `SensorReadings` |
| `particles` | `boundary_concentration`, `scenarios`, `solver_transport`, `time_integration` | `(dependency)`, `ParticleProperties` |
| `release_batch` | `decision_page`, `decision_reference` | `ReleaseRecord` |
| `scalar_scheme` | `solver_transport` | `AdvectiveFlux`, `ImplicitResult` |
| `scenarios` | `release_batch`, `time_integration` | `(dependency)`, `IntervalPlan` |
| `solver_staggered` | `io_manager`, `time_integration` | `(dependency)`, `EddyViscosity`, `FaceVelocities` |
| `solver_transport` | `io_manager`, `scalar_scheme`, `time_integration` | `ClassField`, `MassBudget`, `SchemeInputs`, `StableStep` |
| `staggered` | `boundary_concentration`, `solver_staggered`, `solver_transport`, `time_integration` | `EdgeCellInputs`, `StaggeredLayout` |
| `time_integration` | `io_manager`, `monitor`, `solver_transport` | `AlertTable`, `ClassField`, `EddyViscosity`, `FaceDrift`, `FaceVelocities`, `MarchCheckpoint`, `SensorReadings`, `SourceRate`, `SweepCounts`, `TimeStep`, `TransportFrames` |

## The source's import graph beside the model

Derived from the import statements under `src/` by `scripts/gen_system_map.py`'s functions: the evidence the model is checked against (ADR-019 D.1). Each import between two modules that have parts, with what connects them in the model.

| Importer | Imported | Connected in the model by |
|---|---|---|
| `src/boundary_concentration.py` | `src/boundary_registry.py` | `coverageToBoundary` (interface) |
| `src/boundary_concentration.py` | `src/config.py` | `configToBoundary` (interface) |
| `src/boundary_concentration.py` | `src/mesh.py` | `gridToBoundary` (interface) |
| `src/boundary_concentration.py` | `src/particles.py` | `propertiesToBoundary` (interface) |
| `src/boundary_concentration.py` | `src/staggered.py` | `layoutToBoundary` (interface) |
| `src/boundary_registry.py` | `src/config.py` | `configToRegistry` (interface) |
| `src/io_manager.py` | `src/solver_staggered.py` | `runFileStoresFlowStates` (dependency) |
| `src/io_manager.py` | `src/solver_transport.py` | `budgetToRunFile` (interface) |
| `src/mesh.py` | `src/config.py` | `configToMesh` (interface) |
| `src/monitor.py` | `src/config.py` | `configToMonitor` (interface) |
| `src/monitor.py` | `src/io_manager.py` | `arrivalToRunFile` (interface) |
| `src/monitor.py` | `src/mesh.py` | `gridToMonitor` (interface) |
| `src/particles.py` | `src/config.py` | `configToParticles` (interface) |
| `src/particles.py` | `src/constants.py` | `constantsToParticles` (interface) |
| `src/release_batch.py` | `src/config.py` | `configToBatch` (interface) |
| `src/release_batch.py` | `src/mesh.py` | `gridToBatch` (interface) |
| `src/release_batch.py` | `src/monitor.py` | `batchReadsSensorCells` (dependency) |
| `src/release_batch.py` | `src/scenarios.py` | `batchReadsFlowFingerprint` (dependency) |
| `src/scalar_scheme.py` | `src/mesh.py` | `gridToScheme` (interface) |
| `src/scenarios.py` | `src/boundary_concentration.py` | `scenariosBuildConcentrationBoundary` (dependency) |
| `src/scenarios.py` | `src/boundary_registry.py` | `scenariosBuildTheRegistry` (dependency) |
| `src/scenarios.py` | `src/config.py` | `configToScenarios` (interface) |
| `src/scenarios.py` | `src/mesh.py` | `gridToScenarios` (interface) |
| `src/scenarios.py` | `src/particles.py` | `scenariosReadParticlePhysics` (dependency) |
| `src/solver_staggered.py` | `src/config.py` | `configToFlowSolver` (interface) |
| `src/solver_staggered.py` | `src/mesh.py` | `gridToFlowSolver` (interface) |
| `src/solver_staggered.py` | `src/staggered.py` | `layoutToFlowSolver` (interface) |
| `src/solver_transport.py` | `src/boundary_concentration.py` | `conditionsToTransport` (interface) |
| `src/solver_transport.py` | `src/config.py` | `configToTransport` (interface) |
| `src/solver_transport.py` | `src/mesh.py` | `gridToTransport` (interface) |
| `src/solver_transport.py` | `src/particles.py` | `propertiesToTransport` (interface) |
| `src/solver_transport.py` | `src/scalar_scheme.py` | `schemeToTransport` (interface) |
| `src/solver_transport.py` | `src/staggered.py` | `layoutToTransport` (interface) |
| `src/staggered.py` | `src/config.py` | `configToStaggered` (interface) |
| `src/staggered.py` | `src/mesh.py` | `gridToStaggered` (interface) |
| `src/time_integration.py` | `src/config.py` | `configToMarch` (interface) |
| `src/time_integration.py` | `src/io_manager.py` | `marchToRunFile` (interface) |
| `src/time_integration.py` | `src/mesh.py` | `gridToMarch` (interface) |
| `src/time_integration.py` | `src/monitor.py` | `fieldsToMonitor` (interface) |
| `src/time_integration.py` | `src/particles.py` | `marchBuildsParticlePhysics` (dependency) |
| `src/time_integration.py` | `src/scenarios.py` | `planToMarch` (interface) |
| `src/time_integration.py` | `src/solver_staggered.py` | `flowToMarch` (interface) |
| `src/time_integration.py` | `src/solver_transport.py` | `transportToMarch` (interface) |
| `src/time_integration.py` | `src/staggered.py` | `layoutToMarch` (interface) |

## Imports that cross the edge of the model

A modelled part's module on one side, a module with no part yet on the other. Not a failure: the other module's slice has not landed (ADR-019 G).

| Importer | Imported |
|---|---|
| `src/boundary_concentration.py` | `src/boundary_vents.py` |
| `src/boundary_staggered.py` | `src/boundary_registry.py` |
| `src/boundary_staggered.py` | `src/config.py` |
| `src/boundary_staggered.py` | `src/mesh.py` |
| `src/boundary_staggered.py` | `src/staggered.py` |
| `src/boundary_vents.py` | `src/boundary_registry.py` |
| `src/boundary_vents.py` | `src/config.py` |
| `src/boundary_vents.py` | `src/mesh.py` |
| `src/boundary_vents.py` | `src/staggered.py` |
| `src/core_backend.py` | `src/boundary_concentration.py` |
| `src/core_backend.py` | `src/boundary_registry.py` |
| `src/core_backend.py` | `src/config.py` |
| `src/core_backend.py` | `src/io_manager.py` |
| `src/core_backend.py` | `src/mesh.py` |
| `src/core_backend.py` | `src/monitor.py` |
| `src/core_backend.py` | `src/particles.py` |
| `src/core_backend.py` | `src/solver_transport.py` |
| `src/core_backend.py` | `src/staggered.py` |
| `src/forces.py` | `src/config.py` |
| `src/forces.py` | `src/mesh.py` |
| `src/march_records.py` | `src/monitor.py` |
| `src/march_records.py` | `src/solver_transport.py` |
| `src/momentum.py` | `src/config.py` |
| `src/momentum.py` | `src/mesh.py` |
| `src/momentum.py` | `src/staggered.py` |
| `src/placement.py` | `src/boundary_registry.py` |
| `src/placement.py` | `src/config.py` |
| `src/placement.py` | `src/io_manager.py` |
| `src/placement.py` | `src/mesh.py` |
| `src/placement.py` | `src/monitor.py` |
| `src/placement.py` | `src/staggered.py` |
| `src/pressure.py` | `src/config.py` |
| `src/pressure.py` | `src/mesh.py` |
| `src/pressure.py` | `src/staggered.py` |
| `src/release_batch.py` | `src/placement.py` |
| `src/scalar_scheme.py` | `src/momentum.py` |
| `src/time_integration.py` | `src/boundary_staggered.py` |
| `src/time_integration.py` | `src/core_backend.py` |
| `src/time_integration.py` | `src/forces.py` |
| `src/time_integration.py` | `src/march_records.py` |
| `src/turbulence.py` | `src/boundary_registry.py` |
| `src/turbulence.py` | `src/config.py` |
| `src/turbulence.py` | `src/mesh.py` |
| `src/turbulence.py` | `src/scalar_scheme.py` |
| `src/turbulence.py` | `src/staggered.py` |

## Modules pending migration

- `src/boundary_staggered.py`
- `src/boundary_vents.py`
- `src/core_backend.py`
- `src/device_lock.py`
- `src/forces.py`
- `src/march_records.py`
- `src/momentum.py`
- `src/multigrid.py`
- `src/placement.py`
- `src/pressure.py`
- `src/stopping.py`
- `src/turbulence.py`
