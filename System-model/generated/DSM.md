<!-- GENERATED from System-model/*.sysml (model hash eb04ad0be3fda585). Do not edit by hand. -->
# Dependency matrix

- Model: `System-model/` (00_types.sysml, 01_context.sysml, 02_interfaces.sysml, 03_architecture.sysml, 03_logical.sysml, 04_behavior.sysml, 05_requirements.sysml, 06_verification.sysml, 07_views.sysml)
- Model hash: `eb04ad0be3fda585`
- Regenerate: `scripts/sysml.ps1 all` (Windows) or `bash scripts/sysml_wsl.sh all` (WSL2)

Rows provide, columns consume. From the interfaces and dependencies of `CFD_Architecture::CleanRoomSimulation`.

| Provider \ Consumer | boundary_concentration | boundary_registry | boundary_staggered | boundary_vents | config | constants | decision_page | decision_reference | device_lock | forces | io_manager | march_records | mesh | momentum | monitor | multigrid | particles | placement | pressure | release_batch | scalar_scheme | scenarios | solver_staggered | solver_transport | staggered | stopping | time_integration | turbulence |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **boundary_concentration** | -- |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | (dependency) |  | ConcentrationConditionsContract |  |  |  |  |
| **boundary_registry** | CoverageContract | -- | CoverageContract | CoverageContract |  |  |  |  |  |  |  |  |  |  |  |  |  | CoverageContract |  |  |  | (dependency) |  |  |  |  |  | CoverageContract |
| **boundary_staggered** |  |  | -- |  |  |  |  |  |  |  |  |  |  | VelocityConditionsContract |  |  |  |  | VelocityConditionsContract |  |  |  | VelocityConditionsContract |  |  |  | (dependency) | VelocityConditionsContract |
| **boundary_vents** | VelocityConditionsContract |  | VelocityConditionsContract | -- |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | (dependency) |  |  |  |  |  | VelocityConditionsContract |
| **config** | ConfigurationContract | ConfigurationContract | ConfigurationContract | ConfigurationContract | -- |  |  |  |  | ConfigurationContract |  |  | ConfigurationContract | ConfigurationContract | ConfigurationContract |  | ConfigurationContract | ConfigurationContract | ConfigurationContract | ConfigurationContract |  | ConfigurationContract | ConfigurationContract | ConfigurationContract | ConfigurationContract |  | ConfigurationContract | ConfigurationContract |
| **constants** |  |  |  |  |  | -- |  |  |  |  |  |  |  |  |  |  | ConstantsContract |  |  |  |  |  |  |  |  |  |  |  |
| **decision_page** |  |  |  |  |  |  | -- |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| **decision_reference** |  |  |  |  |  |  | (dependency) | -- |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| **device_lock** |  |  |  |  |  |  |  |  | -- |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| **forces** |  |  |  |  |  |  |  |  |  | -- |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | ObstacleForceContract |  |
| **io_manager** |  |  |  |  |  |  |  |  |  |  | -- |  |  |  |  |  |  | (dependency) |  | (dependency) |  |  |  |  |  |  |  |  |
| **march_records** |  |  |  |  |  |  |  |  |  |  |  | -- |  |  |  |  |  |  |  |  |  |  |  |  |  |  | (dependency) |  |
| **mesh** | GridContract |  | GridContract | GridContract |  |  |  |  |  | GridContract |  |  | -- | GridContract | GridContract |  |  | GridContract | GridContract | GridContract | GridContract | GridContract | GridContract | GridContract | GridContract |  | GridContract | GridContract |
| **momentum** |  |  |  |  |  |  |  |  |  |  |  |  |  | -- |  |  |  |  | (dependency) |  | (dependency) |  | (dependency) |  |  |  |  |  |
| **monitor** |  |  |  |  |  |  |  |  |  |  | ArrivalRecordContract | (dependency) |  |  | -- |  |  | (dependency) |  | (dependency) |  |  |  |  |  |  | SensorRecordContract |  |
| **multigrid** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -- |  |  | (dependency) |  |  |  |  |  |  |  |  |  |
| **particles** | ParticlePropertiesContract |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -- |  |  |  |  | (dependency) |  | ParticlePropertiesContract |  |  | (dependency) |  |
| **placement** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -- |  | (dependency) |  |  |  |  |  |  |  |  |
| **pressure** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -- |  |  |  | (dependency) |  |  |  |  |  |
| **release_batch** |  |  |  |  |  |  | ReleaseRecordContract | ReleaseRecordContract |  |  |  |  |  |  |  |  |  |  |  | -- |  |  |  |  |  |  |  |  |
| **scalar_scheme** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -- |  |  | ScalarSchemeContract |  |  |  | ScalarSchemeContract |
| **scenarios** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | (dependency) |  | (dependency) |  | -- |  |  |  |  | IntervalPlanContract |  |
| **solver_staggered** |  |  |  |  |  |  |  |  |  |  | FlowStateContract |  |  |  |  |  |  |  |  |  |  |  | -- |  |  |  | FlowStateContract |  |
| **solver_transport** |  |  |  |  |  |  |  |  |  |  | BudgetContract | (dependency) |  |  |  |  |  |  |  |  |  |  |  | -- |  |  | TransportStepContract |  |
| **staggered** | LayoutContract |  | LayoutContract | LayoutContract |  |  |  |  |  |  |  |  |  | LayoutContract |  |  |  | LayoutContract | LayoutContract |  |  |  | LayoutContract | LayoutContract | -- |  | LayoutContract | LayoutContract |
| **stopping** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | (dependency) |  |  | -- |  |  |
| **time_integration** |  |  |  |  |  |  |  |  |  |  | TransportRecordsContract |  |  |  | ObservedFieldsContract |  |  |  |  |  |  |  |  |  |  |  | -- |  |
| **turbulence** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | TurbulenceStateContract |  |  |  |  | -- |

## Connections

| Connection | Kind | Provider | Consumer | Contract |
|---|---|---|---|---|
| `scenariosBuildConcentrationBoundary` | dependency | `boundary_concentration` | `scenarios` | The scenario manager builds the concentration boundary of each interval from the interval's boundary segments and hands it to the march, which hands its conditions to the transport solver. It reads none of them (prompt 118). |
| `conditionsToTransport` | interface | `boundary_concentration.conditionsOut` | `solver_transport.conditionsIn` | `ConcentrationConditionsContract` |
| `coverageToBoundary` | interface | `boundary_registry.coverageOut` | `boundary_concentration.coverageIn` | `CoverageContract` |
| `coverageToVelocityBoundary` | interface | `boundary_registry.coverageOut` | `boundary_staggered.coverageIn` | `CoverageContract` |
| `coverageToVents` | interface | `boundary_registry.coverageOut` | `boundary_vents.coverageIn` | `CoverageContract` |
| `coverageToPlacement` | interface | `boundary_registry.coverageOut` | `placement.coverageIn` | `CoverageContract` |
| `scenariosBuildTheRegistry` | dependency | `boundary_registry` | `scenarios` | The scenario manager builds each interval's boundary registry from the interval's configuration and hands it to the vents' runs and to the concentration boundary. It reads no coverage itself, so no item flows to it (prompt 118). |
| `coverageToTurbulence` | interface | `boundary_registry.coverageOut` | `turbulence.coverageIn` | `CoverageContract` |
| `conditionsToMomentum` | interface | `boundary_staggered.conditionsOut` | `momentum.conditionsIn` | `VelocityConditionsContract` |
| `conditionsToPressure` | interface | `boundary_staggered.conditionsOut` | `pressure.conditionsIn` | `VelocityConditionsContract` |
| `conditionsToFlowSolver` | interface | `boundary_staggered.conditionsOut` | `solver_staggered.conditionsIn` | `VelocityConditionsContract` |
| `marchBuildsTheVelocityBoundary` | dependency | `boundary_staggered` | `time_integration` | The march builds each interval's velocity boundary from the interval's configuration and hands it to the flow solver it builds. It reads no condition itself. |
| `conditionsToTurbulence` | interface | `boundary_staggered.conditionsOut` | `turbulence.conditionsIn` | `VelocityConditionsContract` |
| `ventsToConcentrationBoundary` | interface | `boundary_vents.conditionsOut` | `boundary_concentration.ventsIn` | `VelocityConditionsContract` |
| `ventsToVelocityBoundary` | interface | `boundary_vents.conditionsOut` | `boundary_staggered.ventsIn` | `VelocityConditionsContract` |
| `scenariosCheckTheVents` | dependency | `boundary_vents` | `scenarios` | The scenario manager derives each interval's vent faces once, to refuse a replacement vent that covers no face of the mesh before a run. It keeps nothing of them, so no item flows to it (prompt 118). |
| `ventsToTurbulence` | interface | `boundary_vents.conditionsOut` | `turbulence.ventsIn` | `VelocityConditionsContract` |
| `configToBoundary` | interface | `config.configOut` | `boundary_concentration.configIn` | `ConfigurationContract` |
| `configToRegistry` | interface | `config.configOut` | `boundary_registry.configIn` | `ConfigurationContract` |
| `configToVelocityBoundary` | interface | `config.configOut` | `boundary_staggered.configIn` | `ConfigurationContract` |
| `configToVents` | interface | `config.configOut` | `boundary_vents.configIn` | `ConfigurationContract` |
| `configToForces` | interface | `config.configOut` | `forces.configIn` | `ConfigurationContract` |
| `configToMesh` | interface | `config.configOut` | `mesh.configIn` | `ConfigurationContract` |
| `configToMomentum` | interface | `config.configOut` | `momentum.configIn` | `ConfigurationContract` |
| `configToMonitor` | interface | `config.configOut` | `monitor.configIn` | `ConfigurationContract` |
| `configToParticles` | interface | `config.configOut` | `particles.configIn` | `ConfigurationContract` |
| `configToPlacement` | interface | `config.configOut` | `placement.configIn` | `ConfigurationContract` |
| `configToPressure` | interface | `config.configOut` | `pressure.configIn` | `ConfigurationContract` |
| `configToBatch` | interface | `config.configOut` | `release_batch.configIn` | `ConfigurationContract` |
| `configToScenarios` | interface | `config.configOut` | `scenarios.configIn` | `ConfigurationContract` |
| `configToFlowSolver` | interface | `config.configOut` | `solver_staggered.configIn` | `ConfigurationContract` |
| `configToTransport` | interface | `config.configOut` | `solver_transport.configIn` | `ConfigurationContract` |
| `configToStaggered` | interface | `config.configOut` | `staggered.configIn` | `ConfigurationContract` |
| `configToMarch` | interface | `config.configOut` | `time_integration.configIn` | `ConfigurationContract` |
| `configToTurbulence` | interface | `config.configOut` | `turbulence.configIn` | `ConfigurationContract` |
| `constantsToParticles` | interface | `constants.constantsOut` | `particles.constantsIn` | `ConstantsContract` |
| `pageFollowsReference` | dependency | `decision_reference` | `decision_page` | The page's answers equal the reference's on the same records, within a stated float tolerance (REQ-D07). |
| `forcesToMarch` | interface | `forces.forcesOut` | `time_integration.forcesIn` | `ObstacleForceContract` |
| `placementReadsRunFiles` | dependency | `io_manager` | `placement` | Placement reads each scored run's file: its arrival maps, or its stored frames when the maps are absent or refused, the configuration it records, and its frames again for the all-clear units. It writes nothing to it, and the checks of the thresholds, the onsets and the real numbers it applies are the run file's own. |
| `batchReadsRunFiles` | dependency | `io_manager` | `release_batch` | The batch reads each run's /transport/ frames, TransportFrames as the run file writes them, after scripts/run_scenario.py has made the run. It does not import the run file's module. |
| `marchKeepsItsRecords` | dependency | `march_records` | `time_integration` | The march steps each interval by the march's records' IntervalPlan, hands on_step a MarchStep after each step's writes, copies the budgets with copies_of and reads the recovery challenge's 100:1 constants. The records are types and constants: no data flows. |
| `gridToBoundary` | interface | `mesh.gridOut` | `boundary_concentration.gridIn` | `GridContract` |
| `gridToVelocityBoundary` | interface | `mesh.gridOut` | `boundary_staggered.gridIn` | `GridContract` |
| `gridToVents` | interface | `mesh.gridOut` | `boundary_vents.gridIn` | `GridContract` |
| `gridToForces` | interface | `mesh.gridOut` | `forces.gridIn` | `GridContract` |
| `gridToMomentum` | interface | `mesh.gridOut` | `momentum.gridIn` | `GridContract` |
| `gridToMonitor` | interface | `mesh.gridOut` | `monitor.gridIn` | `GridContract` |
| `gridToPlacement` | interface | `mesh.gridOut` | `placement.gridIn` | `GridContract` |
| `gridToPressure` | interface | `mesh.gridOut` | `pressure.gridIn` | `GridContract` |
| `gridToBatch` | interface | `mesh.gridOut` | `release_batch.gridIn` | `GridContract` |
| `gridToScheme` | interface | `mesh.gridOut` | `scalar_scheme.gridIn` | `GridContract` |
| `gridToScenarios` | interface | `mesh.gridOut` | `scenarios.gridIn` | `GridContract` |
| `gridToFlowSolver` | interface | `mesh.gridOut` | `solver_staggered.gridIn` | `GridContract` |
| `gridToTransport` | interface | `mesh.gridOut` | `solver_transport.gridIn` | `GridContract` |
| `gridToStaggered` | interface | `mesh.gridOut` | `staggered.gridIn` | `GridContract` |
| `gridToMarch` | interface | `mesh.gridOut` | `time_integration.gridIn` | `GridContract` |
| `gridToTurbulence` | interface | `mesh.gridOut` | `turbulence.gridIn` | `GridContract` |
| `pressureReadsThePrediction` | dependency | `momentum` | `pressure` | The pressure correction takes the momentum prediction of the same outer iteration (MomentumPrediction: the predicted faces and the un-relaxed diagonals, positive exactly at the unknown faces), which forms d = A / a_p. A hand-off inside the outer loop: no part outside the flow solve reads it. |
| `schemeBorrowsQuickFaceValues` | dependency | `momentum` | `scalar_scheme` | The scalar scheme computes the transport's unlimited QUICK face value with the momentum predictor's quick_face_values, so the flow and the particles use one quadratic. A function, no item. |
| `flowSolverPredictsMomentum` | dependency | `momentum` | `solver_staggered` | The outer loop builds the momentum predictor and calls it once per outer iteration, with the effective and the wall viscosity of the coupled solve and, for a time step, the time derivative. Inside the outer loop. |
| `arrivalToRunFile` | interface | `monitor.arrivalOut` | `io_manager.arrivalIn` | `ArrivalRecordContract` |
| `marchRecordsHoldAlerts` | dependency | `monitor` | `march_records` | A MarchStep holds the alerts the step opened or closed, as the monitor's Alert records. A type, no item. |
| `placementReadsTheChannels` | dependency | `monitor` | `placement` | Placement reads the counter's channels by the monitor's rule (each class and every larger one, channel_sum and checked_channels) and which events carry contamination and when they start (contaminating_events), so that its maps and the monitor's read the same channels from the same onsets. Functions, no item. |
| `batchReadsSensorCells` | dependency | `monitor` | `release_batch` | The batch reads the configured sensors' cells (sensor_cells) to add them to the record's points. It reads no reading of the monitor: the record is read from the run's frames. |
| `monitorToMarch` | interface | `monitor.recordOut` | `time_integration.sensorIn` | `SensorRecordContract` |
| `pressurePreconditionedByMultigrid` | dependency | `multigrid` | `pressure` | The pressure correction builds the multigrid hierarchy from its five-point coefficients once per correction and preconditions each conjugate gradient iteration with one V-cycle; under the jacobi key it does not call it. Inside the outer loop. |
| `propertiesToBoundary` | interface | `particles.propertiesOut` | `boundary_concentration.propertiesIn` | `ParticlePropertiesContract` |
| `scenariosReadParticlePhysics` | dependency | `particles` | `scenarios` | The scenario manager is handed the particle physics, which it passes to each interval's concentration boundary. It reads none of the properties (prompt 118). |
| `propertiesToTransport` | interface | `particles.propertiesOut` | `solver_transport.propertiesIn` | `ParticlePropertiesContract` |
| `marchBuildsParticlePhysics` | dependency | `particles` | `time_integration` | The march builds the particle physics from the configuration and hands it to the concentration boundary and the transport solver. It reads nothing of it. |
| `batchReadsTheCandidates` | dependency | `placement` | `release_batch` | The release batch takes placement's candidate cells (candidates) over the mountable set and the free air as the record's points, before the configured sensors are added. It reads no layout or score: the decision reference and the page answer from the record. |
| `flowSolverCorrectsPressure` | dependency | `pressure` | `solver_staggered` | The outer loop builds the pressure corrector and calls it after each prediction, keeping its corrected faces and pressure, and reads its flux scale, its mass imbalance and its counts. Inside the outer loop. |
| `recordToPage` | interface | `release_batch.recordOut` | `decision_page.recordIn` | `ReleaseRecordContract` |
| `recordToReference` | interface | `release_batch.recordOut` | `decision_reference.recordIn` | `ReleaseRecordContract` |
| `schemeToTransport` | interface | `scalar_scheme.scheme` | `solver_transport.schemeClient` | `ScalarSchemeContract` |
| `schemeToTurbulence` | interface | `scalar_scheme.scheme` | `turbulence.schemeClient` | `ScalarSchemeContract` |
| `placementReadsFlowFingerprint` | dependency | `scenarios` | `placement` | Placement reads each interval's flow fingerprint (flow_fingerprint) to find the times an event's end changes the scenario's flow state, and marks a latency that falls after such a switch. A function, no item. |
| `batchReadsFlowFingerprint` | dependency | `scenarios` | `release_batch` | The batch records the flow state's fingerprint (flow_fingerprint) in the record's provenance. |
| `planToMarch` | interface | `scenarios.planOut` | `time_integration.planIn` | `IntervalPlanContract` |
| `flowToRunFile` | interface | `solver_staggered.flowOut` | `io_manager.flowIn` | `FlowStateContract` |
| `flowToMarch` | interface | `solver_staggered.flowOut` | `time_integration.flowIn` | `FlowStateContract` |
| `budgetToRunFile` | interface | `solver_transport.budgetOut` | `io_manager.budgetIn` | `BudgetContract` |
| `marchRecordsCopyBudgets` | dependency | `solver_transport` | `march_records` | A MarchStep holds copies of the transport solver's budgets after the step, MassBudget records copied by copies_of. A type, no item. |
| `transportToMarch` | interface | `solver_transport.step` | `time_integration.stepClient` | `TransportStepContract` |
| `layoutToBoundary` | interface | `staggered.layoutOut` | `boundary_concentration.layoutIn` | `LayoutContract` |
| `layoutToVelocityBoundary` | interface | `staggered.layoutOut` | `boundary_staggered.layoutIn` | `LayoutContract` |
| `layoutToVents` | interface | `staggered.layoutOut` | `boundary_vents.layoutIn` | `LayoutContract` |
| `layoutToMomentum` | interface | `staggered.layoutOut` | `momentum.layoutIn` | `LayoutContract` |
| `layoutToPlacement` | interface | `staggered.layoutOut` | `placement.layoutIn` | `LayoutContract` |
| `layoutToPressure` | interface | `staggered.layoutOut` | `pressure.layoutIn` | `LayoutContract` |
| `layoutToFlowSolver` | interface | `staggered.layoutOut` | `solver_staggered.layoutIn` | `LayoutContract` |
| `layoutToTransport` | interface | `staggered.layoutOut` | `solver_transport.layoutIn` | `LayoutContract` |
| `layoutToMarch` | interface | `staggered.layoutOut` | `time_integration.layoutIn` | `LayoutContract` |
| `layoutToTurbulence` | interface | `staggered.layoutOut` | `turbulence.layoutIn` | `LayoutContract` |
| `flowSolverAsksTheStoppingRule` | dependency | `stopping` | `solver_staggered` | The outer loop builds the error_estimate rule and hands it each outer iteration's velocity step, the continuity readings and, with the turbulence model, the eddy viscosity's step and scale; the rule answers whether the solve has stopped. Its window, version and readings go into the state's convergence record, which the flow solver hands on. |
| `marchToRunFile` | interface | `time_integration.recordsOut` | `io_manager.recordsIn` | `TransportRecordsContract` |
| `fieldsToMonitor` | interface | `time_integration.fieldsOut` | `monitor.fieldsIn` | `ObservedFieldsContract` |
| `turbulenceToFlowSolver` | interface | `turbulence.turbulenceOut` | `solver_staggered.turbulenceIn` | `TurbulenceStateContract` |

## Cascade: if you change a part, check what it hands to

Generated from the connections above, in place of SYSTEM.md 3.2's hand-kept rows: for each part, the parts that receive an item from it, whichever end of the interface provides. What to check is each item's constraints and the obligations on the part that hands it over (the interface view and the requirements register).

| Changed part | Check these parts | Through |
|---|---|---|
| `boundary_concentration` | `scenarios`, `solver_transport` | `(dependency)`, `ConcentrationFaces` |
| `boundary_registry` | `boundary_concentration`, `boundary_staggered`, `boundary_vents`, `placement`, `scenarios`, `turbulence` | `(dependency)`, `EdgeCoverage` |
| `boundary_staggered` | `momentum`, `pressure`, `solver_staggered`, `time_integration`, `turbulence` | `(dependency)`, `VelocityConditions` |
| `boundary_vents` | `boundary_concentration`, `boundary_staggered`, `scenarios`, `turbulence` | `(dependency)`, `VelocityConditions` |
| `config` | `boundary_concentration`, `boundary_registry`, `boundary_staggered`, `boundary_vents`, `forces`, `mesh`, `momentum`, `monitor`, `particles`, `placement`, `pressure`, `release_batch`, `scenarios`, `solver_staggered`, `solver_transport`, `staggered`, `time_integration`, `turbulence` | `Configuration` |
| `constants` | `particles` | `PhysicalConstants` |
| `decision_reference` | `decision_page` | `(dependency)` |
| `forces` | `time_integration` | `ObstacleForceSeries` |
| `io_manager` | `placement`, `release_batch`, `time_integration` | `(dependency)`, `MarchCheckpoint` |
| `march_records` | `time_integration` | `(dependency)` |
| `mesh` | `boundary_concentration`, `boundary_staggered`, `boundary_vents`, `forces`, `momentum`, `monitor`, `placement`, `pressure`, `release_batch`, `scalar_scheme`, `scenarios`, `solver_staggered`, `solver_transport`, `staggered`, `time_integration`, `turbulence` | `Grid` |
| `momentum` | `pressure`, `scalar_scheme`, `solver_staggered` | `(dependency)` |
| `monitor` | `io_manager`, `march_records`, `placement`, `release_batch`, `time_integration` | `(dependency)`, `AlertTable`, `ArrivalRecord`, `SensorReadings` |
| `multigrid` | `pressure` | `(dependency)` |
| `particles` | `boundary_concentration`, `scenarios`, `solver_transport`, `time_integration` | `(dependency)`, `ParticleProperties` |
| `placement` | `release_batch` | `(dependency)` |
| `pressure` | `solver_staggered` | `(dependency)` |
| `release_batch` | `decision_page`, `decision_reference` | `ReleaseRecord` |
| `scalar_scheme` | `solver_transport`, `turbulence` | `AdvectiveFlux`, `ImplicitResult` |
| `scenarios` | `placement`, `release_batch`, `time_integration` | `(dependency)`, `IntervalPlan`, `ScenarioTimeline` |
| `solver_staggered` | `io_manager`, `time_integration` | `ConvergenceRecord`, `FlowState` |
| `solver_transport` | `io_manager`, `march_records`, `scalar_scheme`, `time_integration` | `(dependency)`, `ClassField`, `MassBudget`, `SchemeInputs`, `StableStep` |
| `staggered` | `boundary_concentration`, `boundary_staggered`, `boundary_vents`, `momentum`, `placement`, `pressure`, `solver_staggered`, `solver_transport`, `time_integration`, `turbulence` | `EdgeCellInputs`, `StaggeredLayout` |
| `stopping` | `solver_staggered` | `(dependency)` |
| `time_integration` | `io_manager`, `monitor`, `solver_transport` | `AlertTable`, `ClassField`, `EddyViscosity`, `FaceDrift`, `FaceVelocities`, `MarchCheckpoint`, `SensorReadings`, `SourceRate`, `SweepCounts`, `TimeStep`, `TransportFrames` |
| `turbulence` | `scalar_scheme`, `solver_staggered` | `ClassField`, `SchemeInputs`, `TurbulenceState` |

## The source's import graph beside the model

Derived from the import statements under `src/` by `scripts/gen_system_map.py`'s functions: the evidence the model is checked against (ADR-019 D.1). Each import between two modules that have parts, with what connects them in the model.

| Importer | Imported | Connected in the model by |
|---|---|---|
| `src/boundary_concentration.py` | `src/boundary_registry.py` | `coverageToBoundary` (interface) |
| `src/boundary_concentration.py` | `src/boundary_vents.py` | `ventsToConcentrationBoundary` (interface) |
| `src/boundary_concentration.py` | `src/config.py` | `configToBoundary` (interface) |
| `src/boundary_concentration.py` | `src/mesh.py` | `gridToBoundary` (interface) |
| `src/boundary_concentration.py` | `src/particles.py` | `propertiesToBoundary` (interface) |
| `src/boundary_concentration.py` | `src/staggered.py` | `layoutToBoundary` (interface) |
| `src/boundary_registry.py` | `src/config.py` | `configToRegistry` (interface) |
| `src/boundary_staggered.py` | `src/boundary_registry.py` | `coverageToVelocityBoundary` (interface) |
| `src/boundary_staggered.py` | `src/boundary_vents.py` | `ventsToVelocityBoundary` (interface) |
| `src/boundary_staggered.py` | `src/config.py` | `configToVelocityBoundary` (interface) |
| `src/boundary_staggered.py` | `src/mesh.py` | `gridToVelocityBoundary` (interface) |
| `src/boundary_staggered.py` | `src/staggered.py` | `layoutToVelocityBoundary` (interface) |
| `src/boundary_vents.py` | `src/boundary_registry.py` | `coverageToVents` (interface) |
| `src/boundary_vents.py` | `src/config.py` | `configToVents` (interface) |
| `src/boundary_vents.py` | `src/mesh.py` | `gridToVents` (interface) |
| `src/boundary_vents.py` | `src/staggered.py` | `layoutToVents` (interface) |
| `src/forces.py` | `src/config.py` | `configToForces` (interface) |
| `src/forces.py` | `src/mesh.py` | `gridToForces` (interface) |
| `src/io_manager.py` | `src/solver_staggered.py` | `flowToRunFile` (interface) |
| `src/io_manager.py` | `src/solver_transport.py` | `budgetToRunFile` (interface) |
| `src/march_records.py` | `src/monitor.py` | `marchRecordsHoldAlerts` (dependency) |
| `src/march_records.py` | `src/solver_transport.py` | `marchRecordsCopyBudgets` (dependency) |
| `src/mesh.py` | `src/config.py` | `configToMesh` (interface) |
| `src/momentum.py` | `src/boundary_staggered.py` | `conditionsToMomentum` (interface) |
| `src/momentum.py` | `src/config.py` | `configToMomentum` (interface) |
| `src/momentum.py` | `src/mesh.py` | `gridToMomentum` (interface) |
| `src/momentum.py` | `src/staggered.py` | `layoutToMomentum` (interface) |
| `src/monitor.py` | `src/config.py` | `configToMonitor` (interface) |
| `src/monitor.py` | `src/io_manager.py` | `arrivalToRunFile` (interface) |
| `src/monitor.py` | `src/mesh.py` | `gridToMonitor` (interface) |
| `src/particles.py` | `src/config.py` | `configToParticles` (interface) |
| `src/particles.py` | `src/constants.py` | `constantsToParticles` (interface) |
| `src/placement.py` | `src/boundary_registry.py` | `coverageToPlacement` (interface) |
| `src/placement.py` | `src/config.py` | `configToPlacement` (interface) |
| `src/placement.py` | `src/io_manager.py` | `placementReadsRunFiles` (dependency) |
| `src/placement.py` | `src/mesh.py` | `gridToPlacement` (interface) |
| `src/placement.py` | `src/monitor.py` | `placementReadsTheChannels` (dependency) |
| `src/placement.py` | `src/scenarios.py` | `placementReadsFlowFingerprint` (dependency) |
| `src/placement.py` | `src/staggered.py` | `layoutToPlacement` (interface) |
| `src/pressure.py` | `src/boundary_staggered.py` | `conditionsToPressure` (interface) |
| `src/pressure.py` | `src/config.py` | `configToPressure` (interface) |
| `src/pressure.py` | `src/mesh.py` | `gridToPressure` (interface) |
| `src/pressure.py` | `src/momentum.py` | `pressureReadsThePrediction` (dependency) |
| `src/pressure.py` | `src/multigrid.py` | `pressurePreconditionedByMultigrid` (dependency) |
| `src/pressure.py` | `src/staggered.py` | `layoutToPressure` (interface) |
| `src/release_batch.py` | `src/config.py` | `configToBatch` (interface) |
| `src/release_batch.py` | `src/mesh.py` | `gridToBatch` (interface) |
| `src/release_batch.py` | `src/monitor.py` | `batchReadsSensorCells` (dependency) |
| `src/release_batch.py` | `src/placement.py` | `batchReadsTheCandidates` (dependency) |
| `src/release_batch.py` | `src/scenarios.py` | `batchReadsFlowFingerprint` (dependency) |
| `src/scalar_scheme.py` | `src/mesh.py` | `gridToScheme` (interface) |
| `src/scalar_scheme.py` | `src/momentum.py` | `schemeBorrowsQuickFaceValues` (dependency) |
| `src/scenarios.py` | `src/boundary_concentration.py` | `scenariosBuildConcentrationBoundary` (dependency) |
| `src/scenarios.py` | `src/boundary_registry.py` | `scenariosBuildTheRegistry` (dependency) |
| `src/scenarios.py` | `src/boundary_vents.py` | `scenariosCheckTheVents` (dependency) |
| `src/scenarios.py` | `src/config.py` | `configToScenarios` (interface) |
| `src/scenarios.py` | `src/mesh.py` | `gridToScenarios` (interface) |
| `src/scenarios.py` | `src/particles.py` | `scenariosReadParticlePhysics` (dependency) |
| `src/solver_staggered.py` | `src/boundary_staggered.py` | `conditionsToFlowSolver` (interface) |
| `src/solver_staggered.py` | `src/config.py` | `configToFlowSolver` (interface) |
| `src/solver_staggered.py` | `src/mesh.py` | `gridToFlowSolver` (interface) |
| `src/solver_staggered.py` | `src/momentum.py` | `flowSolverPredictsMomentum` (dependency) |
| `src/solver_staggered.py` | `src/pressure.py` | `flowSolverCorrectsPressure` (dependency) |
| `src/solver_staggered.py` | `src/staggered.py` | `layoutToFlowSolver` (interface) |
| `src/solver_staggered.py` | `src/stopping.py` | `flowSolverAsksTheStoppingRule` (dependency) |
| `src/solver_staggered.py` | `src/turbulence.py` | `turbulenceToFlowSolver` (interface) |
| `src/solver_transport.py` | `src/boundary_concentration.py` | `conditionsToTransport` (interface) |
| `src/solver_transport.py` | `src/config.py` | `configToTransport` (interface) |
| `src/solver_transport.py` | `src/mesh.py` | `gridToTransport` (interface) |
| `src/solver_transport.py` | `src/particles.py` | `propertiesToTransport` (interface) |
| `src/solver_transport.py` | `src/scalar_scheme.py` | `schemeToTransport` (interface) |
| `src/solver_transport.py` | `src/staggered.py` | `layoutToTransport` (interface) |
| `src/staggered.py` | `src/config.py` | `configToStaggered` (interface) |
| `src/staggered.py` | `src/mesh.py` | `gridToStaggered` (interface) |
| `src/time_integration.py` | `src/boundary_staggered.py` | `marchBuildsTheVelocityBoundary` (dependency) |
| `src/time_integration.py` | `src/config.py` | `configToMarch` (interface) |
| `src/time_integration.py` | `src/forces.py` | `forcesToMarch` (interface) |
| `src/time_integration.py` | `src/io_manager.py` | `marchToRunFile` (interface) |
| `src/time_integration.py` | `src/march_records.py` | `marchKeepsItsRecords` (dependency) |
| `src/time_integration.py` | `src/mesh.py` | `gridToMarch` (interface) |
| `src/time_integration.py` | `src/monitor.py` | `fieldsToMonitor` (interface) |
| `src/time_integration.py` | `src/particles.py` | `marchBuildsParticlePhysics` (dependency) |
| `src/time_integration.py` | `src/scenarios.py` | `planToMarch` (interface) |
| `src/time_integration.py` | `src/solver_staggered.py` | `flowToMarch` (interface) |
| `src/time_integration.py` | `src/solver_transport.py` | `transportToMarch` (interface) |
| `src/time_integration.py` | `src/staggered.py` | `layoutToMarch` (interface) |
| `src/turbulence.py` | `src/boundary_registry.py` | `coverageToTurbulence` (interface) |
| `src/turbulence.py` | `src/boundary_staggered.py` | `conditionsToTurbulence` (interface) |
| `src/turbulence.py` | `src/boundary_vents.py` | `ventsToTurbulence` (interface) |
| `src/turbulence.py` | `src/config.py` | `configToTurbulence` (interface) |
| `src/turbulence.py` | `src/mesh.py` | `gridToTurbulence` (interface) |
| `src/turbulence.py` | `src/scalar_scheme.py` | `schemeToTurbulence` (interface) |
| `src/turbulence.py` | `src/staggered.py` | `layoutToTurbulence` (interface) |

## Imports that cross the edge of the model

A modelled part's module on one side, a module with no part yet on the other. Not a failure: the other module's slice has not landed (ADR-019 G).

| Importer | Imported |
|---|---|
| `src/core_backend.py` | `src/boundary_concentration.py` |
| `src/core_backend.py` | `src/boundary_registry.py` |
| `src/core_backend.py` | `src/boundary_staggered.py` |
| `src/core_backend.py` | `src/config.py` |
| `src/core_backend.py` | `src/io_manager.py` |
| `src/core_backend.py` | `src/march_records.py` |
| `src/core_backend.py` | `src/mesh.py` |
| `src/core_backend.py` | `src/monitor.py` |
| `src/core_backend.py` | `src/multigrid.py` |
| `src/core_backend.py` | `src/particles.py` |
| `src/core_backend.py` | `src/pressure.py` |
| `src/core_backend.py` | `src/scenarios.py` |
| `src/core_backend.py` | `src/solver_staggered.py` |
| `src/core_backend.py` | `src/solver_transport.py` |
| `src/core_backend.py` | `src/staggered.py` |
| `src/core_backend.py` | `src/stopping.py` |
| `src/core_backend.py` | `src/turbulence.py` |
| `src/time_integration.py` | `src/core_backend.py` |

## Modules pending migration

- `src/core_backend.py`
